# 06 - Batching for agentic coding: vLLM vs llama.cpp

Question asked: which engine batches well for a coding agent on this box. Read from
`vllm@5ebc2038` and `llama.cpp@db5c8a0`, both cloned 2026-12-14. No numbers were invented; where
arithmetic is mine it says so.

## The verdict in one line

vLLM is a better scheduler and llama.cpp is the only one that runs, and for this model the two
mechanisms that make prefix reuse survive prompt churn are **hard-disabled** in llama.cpp.

## What vLLM does that llama.cpp does not

| Axis | vLLM | llama.cpp |
|---|---|---|
| Shared prefix across concurrent sessions | paged blocks with `ref_cnt`, computed once | prefilled **per slot** |
| Admission | `num_computed_tokens` catches up, so turn N costs the delta | slot affinity, else full replay |
| Preemption | preempt and recompute, or offload blocks with `--kv-transfer-config` | queue for a slot, no priority |
| Spec decode for code | suffix decoding, aimed explicitly at "code-editing, agentic loops" | ngram-mod, DSpark, EAGLE-3, DFlash |
| Grammar | xgrammar or guidance, `structural_tag`, `deepseek_v41` parser | GBNF, JSON schema native, LLGuidance behind a build flag |

Key source facts:

- `vllm/config/cache.py:188` block size 64 tokens, `:274` `enable_prefix_caching: bool = True`.
  APC is on by default and shares blocks by refcount across requests.
- `vllm/v1/core/sched/scheduler.py:802-815`: "There's no decoding phase nor prefill phase ... the
  scheduler tries to assign tokens to the requests so that each request's num_computed_tokens can
  catch up its num_tokens_with_spec." That is why a growing conversation costs only the delta.
- vLLM APC's own limitation, quoted from its docs: it reuses "only the longest run of full blocks
  at the start", so a mid-prompt change recomputes the tail. It also "does not reduce the time of
  generating new tokens", so it is a prefill win only.

## What llama.cpp actually has

- Continuous batching: `cont_batching = true`, decode batched across slots, prompt chunks ride
  along (`server-context.cpp:3993`). `can_batch_with()` only refuses mixed task types, LoRA or
  embedding shapes, all of which an agent does not use.
- Prompt cache in **host RAM**: `--cache-ram` default 8192 MiB (`common/common.h:670`), whole
  serialized slot states, LRU evicted, token-LCP matched, restored by `state_seq_set_data_ext`
  and **moved out of the cache** (`server-slot-sched.cpp:255-275`). One entry serves one slot.
- `--cache-idle-slots` spills idle unified-KV slots to that shelf; there is a test that asserts
  the restore happens (`test_kv_keep_only_active.py`).
- `--slot-prompt-similarity 0.1` steers a new task to an idle slot whose stored prompt overlaps.

So reuse is **slot affinity plus a RAM shelf of frozen slots**, not a block index. No hash map
from token block to KV cells, no refcount, no two concurrent requests reading the same cells.

## The finding that decides the design

For DeepSeek V4.1, compressed KV cannot shift:

```cpp
// src/llama-kv-cache-dsv4.cpp:1573-1577
bool llama_kv_cache_dsv4::get_can_shift() const {
    // Compressed row metadata uses block-derived positions. Keep shifting
    // disabled until DSV4 compressed-cache shift semantics are wired.
    return false;
}
```

and `server-context.cpp:1463-1475` turns the features off at startup with a warning. Consequences:

1. `--cache-reuse` is a no-op for this model. Reuse is **exact prefix only**.
2. **Context shift is disabled**, so a full slot errors instead of discarding the middle.

## The cost, in agent terms

A coding agent sends a long shared system prompt plus tool schemas on every turn. With three
sessions on three slots, llama.cpp prefills that shared prefix **three times**, and on this model
each prefilled token also re-reads its expert set from SSD. So the duplication is 3x the expert
bytes, not just 3x the FLOPs.

Arithmetic from the Strata 5070 anchor (121 tok/s prefill at 4K, 231 at 8K): a 24K-token
three-slot prefill costs 104-198 s against 35-66 s for one 8K prefill on vLLM. That is minutes of
first-token latency per session start, and it is the single biggest agentic cost on this box.

## What to build in the fork, in value order

1. **Cross-request block sharing in the unified KV cache.** The primitive is already legal:
   `llama_kv_cache::seq_cp` adds the destination seq id to existing cells, and the comment at
   `llama-kv-cache.cpp:1079` says "the cell is shared by several sequences (e.g. after
   llama_memory_seq_cp in a unified cache)". Missing: a block-to-cell map with refcounts, an
   admission lookup that `seq_cp`s the shared prefix into whichever slot a task lands on, and
   `--cache-idle-slots` no longer clearing shared cells. Weeks of work, and it converts "prefill
   per slot" into "prefill once".
2. **Working `--cache-reuse` for DSV4 compressed KV.** `get_can_shift` is an explicit TODO. This is
   where llama.cpp is designed to beat vLLM (chained block hashes cannot do mid-prompt reuse
   either) and right now neither engine can.
3. **Preemption to the RAM shelf instead of queueing.** Pieces exist (`state_write`/`state_read`,
   `cache_ram`); it is policy work, days.
4. **Spec decode tuned for MoE.** `--spec-type ngram-mod --spec-ngram-mod-n-match 24
   --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64`, because the docs say "MoEs require long
   drafts", and the ngram hash pool is already shared across slots. DSpark is also wired upstream
   (`--spec-type draft-dspark`), which is the drafter this model ships with.

## Grammar and tool calls

Both are capable. llama.cpp has GBNF and native JSON-schema-to-grammar, `--jinja` tool templates
with DeepSeek V4.1 handling (`common/chat.cpp:1589-1599`, `render_message_to_json_deepseek_v4_1`),
and grammar-safe speculation: `common/sampler_sample_and_accept_n` samples through the grammar at
each draft position and breaks on mismatch. LLGuidance (50 us average per token mask) needs
`-DLLAMA_LLGUIDANCE` and a Rust toolchain.

## What this means for the recommendation

llama.cpp is still the fork, because vLLM cannot start this model on SM86 at all. But "llama.cpp
has continuous batching" must not be mistaken for vLLM's scheduler: it is batching without
sharing, and for a 3-session agent, sharing is the whole point. Cross-request prefix sharing is
therefore the first implementation target after the baseline, ahead of any expert-cache tuning.
