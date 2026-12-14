# 07 - Forks and PRs: is there a better base than upstream?

Question: is there an existing llama.cpp fork or PR that already does the concurrency and
cross-request KV sharing, so this project can spend its effort on SSD expert streaming instead of
rebuilding a scheduler.

## Answer

No fork is a better base than upstream master. But the original plan is in better shape than
expected, because **most of the SSD streaming half already ships upstream**, and the pieces that
do not are three portable PRs rather than a fork.

## What upstream master already has (db5c8a0, 2026-12-14)

| Capability | Where |
|---|---|
| Per-expert GPU cache over host-resident experts | `src/llama-moe-cache.cpp` (2225 lines), `--moe-cache-mib`, `--moe-cache-cpu-share`, `-cmoe`/`-ncmoe` |
| Replacement policy | SLRU (#30637), then LRFU/ClassLRU (#31233) |
| In-graph lookup and refill, no host round trip per layer | #33963, merged 2026-12-09 |
| **O_DIRECT expert streaming from the NVMe** | `docs/moe-cache.md`: engages when unpinned mmap'd experts exceed 1.2x available RAM, Linux `O_DIRECT`, 64 MiB pinned staging per GPU, 8 reader threads, ring of 4 slots each, read and upload overlapped, `LLAMA_MOE_CACHE_DIRECT_IO=0|1` |
| **A plugin seam for an app-owned SSD tier** | #34635, merged **2026-12-14**: experts may live in a CPU buffer that is not host memory, read on demand via `ggml_backend_tensor_get`, with `-ub <= 32` and `-np <= 32` |
| Tuner | `scripts/moe-cache-tune.py` |
| Multi-seq unified KV no longer penalised | #29510 `flash_attn_ext_rows`, merged 2026-11-02: "approximately on par with the non-unified kv cache", 8625 vs 2982 tok/s prefill in its own bench |

So the streaming mechanism the project planned to build is upstream, and the remaining gap is the
policy work: prefetch, layer-major prefill, and read concurrency.

## PRs worth cherry-picking, in order

| PR | What it adds | State | Why it matters here |
|---|---|---|---|
| #33248 | `llama_moe_cache: add disk-backed host cache`, `--moe-cache-host-mib`, GGUF to host cache to device cache | open, **9 behind**, actively rebased, `mergeable_state: blocked` | The closest thing to a real SSD tier, and a direct extension of merged code |
| thecodacus #22 | Long-prompt prefill for MoE larger than RAM: each layer's weights read once per prompt whatever the ubatch size, `GGML_SCHED_READAHEAD=N` pread into two pinned buffers, `--weights-in-ram GIB`, `memory replay()/rewind()` for DSV4 | open, 26 commits, +2111/-103, 42 files | This is the prefill half nobody upstream has, and it is written for our exact model |
| thecodacus #20 | `--moe-cache-dyn N`, `--moe-cache-decay`, `--moe-cache-mask`, justified by "an expert used now was used in the last 64 tokens 89% of the time" | open | Turns the cache into a re-elected one, the single most promising policy change |
| thecodacus #21 | Expert cache on DeepSeek-V4.1-Flash with ISTA layout (separate Engram GGUF, lazily read per-layer tables) | open | The model-specific glue |
| #34318 | `--moe-cache-fit` auto-tuner, because "a plain `-cmoe --moe-cache-mib N` decodes 1.8 to 3.1 times slower than the tuned arguments" | open draft, clean | Cheap insurance against leaving 3x on the table |

Stack order is #19 to #20 to #21 to #22, which means porting them onto master is a project, not an
afternoon. Worth it: #22 alone addresses the prefill cost that dominates a 500 GB model on 24 GB of
RAM.

## Cross-request prefix sharing: exists, and excludes our model

Two competing open PRs:

| PR | Design | Measured | DeepSeek V4 |
|---|---|---|---|
| #30970 `--slot-attach` | new request attaches to another slot's cells, idle or busy donors, divergence checkpoints for hybrid, purge-order change, metrics, 9 test cases | A40, 14K agent prefix, 4 slots, q8_0 KV: **TTFT for a third concurrent session 12.82 s to 0.53 s** on Qwen3.8-27B, 3.80 to 0.27 s on Qwen3.6-35B-A3B; KV -65 to -66% at 32K each; decode +17 to +106% | **excluded by architecture name**: "its attach gives wrong outputs" |
| #32358 | maintainer's branch, includes the library-side fix that lets a cell be owned by several sequences | no benchmark, no idle donors, no checkpoints | excluded via "this model's memory has no partial `seq_rm`" |

Maintainer objection on #30970, verbatim: "honestly cell-sharing is quite a headache so I would
avoid it at this stage ... one cell shared by 2 seq but one seq decide to shift it". That is
exactly the DSV4 problem, and it is why the exclusion is not a formality.

## Why DSV4 sharing is genuinely hard

1. `get_can_shift()` is hard-coded false for DSV4 (`src/llama-kv-cache-dsv4.cpp:1573-1577`),
   because "Compressed row metadata uses block-derived positions". The server then refuses
   `--cache-reuse` and `--context-shift` outright (`server-context.cpp:4150-4156`).
2. A shared cell must be shiftable by neither owner, so sharing and shifting are mutually
   exclusive until the cache supports it.
3. DSV4 `seq_cp` fans out to four sub-caches (`kv_raw`, `kv_csa`, `kv_hca`, `kv_lid`) plus three
   mirrors (`csa_state`, `hca_state`, `lid_state`) (`llama-kv-cache-dsv4.cpp:1633-1643`), and the
   compressed rows are position-derived, so two sequences diverging at different positions want
   different rows out of the same block.
4. Ten `TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]` markers sit in `src/llama-kv-cache.cpp`.

## Forks that look attractive and are not

- **ik_llama.cpp**: best MoE flag set, but its DeepSeek V4 multi-stream decode has been **broken
  since 2026-08-02** (issue #2229): "crashes or fails decode as soon as more than one sequence is
  processed in a batch". A 2026-12-04 tester on the proposed fix: "it fixes the mask crash, but
  with `--parallel 2` the generated text gets corrupted". Its server predates unified KV and it
  last synced upstream in August 2024.
- **Paged-KV prototype** (#22569, discussion #21961): 4309 commits behind, `seq_cp` is a
  documented no-op, CoW deferred to a "Phase 2" that never came. Three attempts, zero landings.
- **Oceanus** (`llama.cpp-adaptive-kv-streaming`): the only fork doing multi-request plus a host
  tier, but scoped to Qwen3.8-27B and Gemma 4 31B, one CUDA GPU, RTX 5070 Ti qualified, no MoE.
- **TierKV**: exactly our three-tier design, four stars, commits on two days in September, dead.
- **CachyLLama**: had `--cache-ssd` plus divergent-prefix matching; original repo deleted.
- **Paddler / llama-swap**: process-level fan-out, no KV sharing.

## What this means for the plan

The original plan stands, with less invention than assumed:

1. Base on upstream master. Do not fork a fork.
2. Take the SSD tier as #33248 plus the #34635 buffer-type seam.
3. Port thecodacus #22 (layer-major prefill, readahead, `--weights-in-ram`) and #20 (dynamic
   expert re-election). These are the streaming half upstream does not have.
4. Accept per-slot prefix copies on DSV4 for now: `-np N -kvu --cache-ram -1 -ctxcp <small>`
   gives slot affinity plus restore-on-revisit, no sharing. Measure the checkpoint cost first,
   because DSV4 checkpoint state is large (about 830 MiB each at 25k ctx per slot, measured in the
   ik thread) and it multiplies by slots.
5. If sharing on DSV4 is ever wanted, it is a research problem on the cache itself, not a port.
   Nobody in the ecosystem is working on it.
