# Prefix-keyed expert caching: feasibility, tooling, hooks, and the two-week call

Scope: five questions about adding two features no engine has (F8 multi-drive striping, F9
prefix/radix-keyed expert pinning) to a box with RTX 3090 24 GB + RTX 4060 Ti 16 GB + 128 GB RAM
+ Gen5 NVMe, running DeepSeek V4.1 Flash (763B total, 16B active, 384 experts/layer, 6 routed per
token) by streaming experts from SSD. Read 2026-12-09. Nothing built or run.

Method: arXiv abstracts and HTML, project docs, and repo source where reachable. Companion to
`E-engine-audit.md`, which audited the engines against features F1-F9; this report does not repeat
that matrix, it answers the five questions. Cells marked **flag** are inferences I could not
confirm from source.

---

## 1. Expert-set locality across a fixed prefix

**No paper keys the cache on the prefix.** Every measurement below either pools the whole workload
or splits it by *domain*, not by *prompt*. That is the honest headline, and it matters, because the
two papers that measured static pinning directly both found it loses to LRU.

### The negative results first

[Who Should Own the Expert Cache?](https://arxiv.org/abs/2608.12103) (Si et al., 2026-08-12) is the
strongest evidence, and it is against us:

- Decode-time routing locality rises steeply with window: 32-36% of selections repeat the previous
  token's experts at W1, **57-59% at W8**, 80-82% at W64. "Most of that reuse is already present at
  W8, so a modest cache captures much of the available recency."
- Static hot sets do not transfer across domains. Top-expert-set Jaccard is as low as **0.066** on
  Qwen3-30B-A3B and at most **0.188** on the trillion-parameter production model. "A pin set learned
  on one workload therefore has limited overlap with the hot set of another."
- At a budget equivalent to C=256 GB (B=159 experts per layer), an **oracle-frequency static table
  reaches 57% on its own domain against LRU's 74%, and falls to 21-45% off domain while table-free
  LRU holds 70-71%**. The oracle had access to the trace being replayed, which is the most generous
  possible setup for pinning, and it still lost.
- The one place pinning won: the oracle-pinned arena is 1.09-1.11x faster than the page-cache path
  in the `pread`-based replay, which the authors read as "the cost of the page-cache hit and reclaim
  path", not as a policy win.

[Cacheable by Design?](https://arxiv.org/abs/2608.18261) (Suram, 2026-08-18, v2 2026-12-07) agrees
on the mechanism and adds a scale check. On Qwen3-30B-A3B, layer 24, code domain, at a 13.4%
fast-memory budget: **LRU 65.9%, static pinning 59.2%, Belady oracle 79.1%**. Their words: "LRU
already achieves 66% and beats static pinning; the signal is temporal, favouring a dynamic resident
set." Their trained-domain arm reaches a 99.1% static-pin hit rate but pays +3.1% perplexity, over
the pre-registered gate. And: "domain-primed prefetching does not help."

So: temporal signal beats frequency signal, and frequency signal does not survive a workload change.

### The positive side, and where the prefix would live

Three numbers separate repeated context from one-shot, none of them measured on a prefix:

1. **The prompt-warmed cache.** [1bit's `moe_trace.cpp`](https://1bit.gg/moe-streaming.html) warms
   the cache on the prompt and counts hit rate on decode tokens only. That is prefix-conditioned by
   construction. Greedy decode, 300 tokens (Qwen3.6: 400), Vulkan:

   | experts cached per layer | Flash-Next, prose | Flash-Next, code | Qwen3.6-35B-A3B, code (of 256) |
   |---|---|---|---|
   | 64 | 68.1% | 69.6% | 82.5% |
   | 128 | 85.7% | 84.5% | 93.8% |
   | 192 | 92.2% | 91.4% | 97.4% |

   The gap between the 64-slot and 192-slot columns is the whole story: hit rate is a capacity
   curve, and the marginal slot is worth more than the average one. A pinned prefix is a capacity
   curve shifted left.
2. **Domain shift as the proxy for prefix shift.** The 2608.12103 Jaccard numbers say two different
   prompts have near-disjoint expert sets. The same argument run backwards says two turns of *one*
   prompt should have near-identical expert sets. That inference is mine, not the paper's, and it is
   the strongest argument for F9 available.
3. **Combining signals beats either alone.** Cacheable by Design's best result is not a policy, it is
   a stack: "training-free cache-aware rerouting stacks with trained locality (together reaching
   ~80% cache-miss reduction at <=3.4% perplexity at both sizes, far cheaper than either alone)."
   A pinned prefix set is exactly such a second signal, and the paper's own result says the stack is
   where the gain is.

### What the other candidates say

- [PagedMoE](https://arxiv.org/abs/2611.03173) (Lin et al., 2026-11-02) is about *precision*
  prefixes, not context prefixes: a prefix-compatible tree codebook and bitplane layout so a cached
  low-precision expert can be extended by fetching only missing bitplanes. At a 24 GiB expert cache
  cross-precision reuse raises byte hit rates from 40.81% to 59.98% (Dynamic Avg4) and 47.94% to
  68.50% (Dynamic Avg2.5), giving 8.89 tok/s on Qwen3.5-397B-A17B, 1.33x the independent-precision
  baseline. Useful for us as a byte-reduction lever, not as a locality result.
- [FlashMoE](https://arxiv.org/abs/2601.17063) (Kim et al., 2026-01-22, v2 2026-10-05) is a
  lightweight ML policy combining recency and frequency: up to 51% better hit rate than LRU/LFU and
  up to 2.6x speedup on a real desktop. Their motivating measurement is the sharpest one on this
  page: **when LRU evicts an expert, that expert is re-fetched within the next 5 decode steps 34.2%
  of the time, against Belady's 0.1%.** LRU is not just suboptimal, it is wrong about three times in
  five.
- [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) ships an offline cache simulator
  (`benchmarks/cache_simulator/`) that replays recorded activation traces through Belady, LRU, LFU,
  LFU-K and streaming prefetch with no model and no GPU, plus a default policy (LCNU with decode-only
  routing statistics, kNN one-layer-ahead prefetch, probation admission) that is "within 0.5% on
  average" across 24 held-out cells. This is the harness F9 should be measured in.
- **Nunspark** ([sharma-open-source/Nunspark](https://github.com/sharma-open-source/Nunspark),
  v0.13.0) packs per-layer and per-expert pieces on disk and streams only the routed ones through a
  small resident budget. **Flag:** I found no published hit-rate number for it, only the design.
  Same for its cache policy.

### Verdict on Q1

Say it plainly: **nobody has measured prefix-keyed pinning.** The closest measured proxies are
(1) 1bit's prompt-warmed cache, which is prefix-conditioned but never compared against an unwarmed
one, and (2) the domain-Jaccard results, which imply that a fixed context is the favourable case for
pinning even though the measured average is not. Expect F9 to be worth single-digit percentage
points of hit rate on repeated-context requests and nothing on one-shot, and expect that to be
enough only if it stacks with LRU rather than replacing it.

---

## 2. Trace generation, cheaply

Everything below records "which experts fired per layer per token". The cheapest one is the one that
needs no build.

| Tool | Dumps per-layer per-token? | Cost to run DeepSeek V4.1 Flash here | Source |
|---|---|---|---|
| **SGLang `return_routed_experts`** | yes, in `meta_info.routed_experts` | one HTTP request, no build, no trace tool | [sgl-router REFERENCE.md](https://github.com/sgl-project/sglang/blob/main/sgl-router/REFERENCE.md) |
| **SGLang expert-distribution endpoints** | aggregate only | `/start_expert_distribution_record`, `/stop_...`, `/dump_...` | [http_server.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py) |
| **`llama-moe-trace`** | yes, every layer and token | ~120-line eval-callback addition, runs on one 8 GB card in the authors' setup | [Shriniwas410/cacheable-by-design](https://github.com/Shriniwas410/cacheable-by-design) |
| **1bit `tools/moe_trace.cpp`** | yes, and marks prompt vs decoded tokens separately | Vulkan, Strix Halo, `--chat` mode | [1bit.gg/moe-streaming.html](https://1bit.gg/moe-streaming.html) |
| **llama.cpp `--moe-router-export`** | yes, streams top-k picks to a SHM ring for a sidecar | PR, not merged as of the search | [PR #32212](https://github.com/ggml-org/llama.cpp/pull/32212) |
| **`examples/route-trace`** | yes, `ROUTE_TRACE` format `<call> <pos> <layer> <expert>:<gate>` | a fork's example, reuses `graph_get_cb`, no core change | [ddvnguyen/llama.cpp PR #122](https://github.com/ddvnguyen/llama.cpp/pull/122) |
| **Strata `--dump-routing` / `tools/routing_trace`** | yes: `int32 layer, int32 k, k x int32 expert id, k x float32 weight` | needs a model that still runs; DeepSeek V4.1 was dropped at 0.2.13 | [extended-strata-moe docs/reference.md](https://github.com/voidstackloop/extended-strata-moe/blob/master/docs/reference.md) |
| **InferSSD** | not found | flag: no public dump tool located | [docs/architecture.md](https://github.com/wici-ai/inferssd/blob/main/docs/architecture.md) |
| **Magnitude** | not found; internal only | `directory/mod.rs` holds the upcoming burst keyed by (layer, expert) -> (step, p), but no dump | E-engine-audit |
| **KTransformers** | not found | flag | E-engine-audit |
| **vLLM** | not found; expert-distribution stats only | flag | E-engine-audit |

The mechanism everyone uses is the same: `llama_context::graph_get_cb` / `cb_eval` reads the
`ffn_moe_topk-<N>` tensor. One trap is documented and worth repeating, because it produced a false
start: that tensor is a **non-contiguous view** (the top-k slice of a 128-wide argsort), so a flat
copy reads whole argsort rows and yields perfectly uniform garbage. Honor the stride.

### Cheapest way to get a trace on this box

A trace needs the full forward pass, not just the router: the hidden state that feeds the router
comes out of the previous layer's MoE output, so the expert weights are touched. What you can cut is
everything else.

1. Put the experts on CPU or mmap them, `-ngl 99 -ot exps=CPU`, and let the GPU hold attention and
   the dense layers. This is exactly the configuration 1bit and the cacheable-by-design authors ran.
2. Short context, greedy decode, 300-400 tokens. That is what produced every number above, and it is
   enough to separate a prompt-warmed cache from a cold one.
3. One prompt per run, and record prompt and decode rows separately. The `--chat` mode of
   `moe_trace.cpp` does this and is the only tool I found that does.
4. Do not chase the full model on day one. Run Qwen3.8-Flash-Next (111 GB on disk, 71.7 GiB of
   routed experts, fits resident) for the harness, and DeepSeek V4.1 Flash only for the number that
   matters.

### Public trace datasets

Six exist, none of them DeepSeek V4.1 Flash:

- [core12345/MoE_expert_selection_trace](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace): DeepSeek-R1, Kimi-K2-Thinking, Llama4-Marverick, Qwen3-235B, 235B to 1T, across multiple benchmarks, activated expert ID per query.
- [satsder/qwen3.8-flash-next-routing-traces](https://huggingface.co/datasets/satsder/qwen3.8-flash-next-routing-traces): five batches, from a heavily modified llama.cpp branch, explicitly not reproducible upstream.
- [CMU-FLAME/FLAME-MoE-Traces](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces): pretraining traces, top-k IDs plus gating probabilities.
- [m38ecaaed/marcap-routing](https://huggingface.co/datasets/m38ecaaed/marcap-routing): DeepSeek-V2-Lite and Qwen, WildChat-1M requests, prefill and decode positions retained.
- [carlosfelipe/moe-anywhere-routing-traces](https://huggingface.co/datasets/carlosfelipe/moe-anywhere-routing-traces): Qwen3.6-35B-A3B fine-tune, 40 layers, 256 routed experts, top-8, RTX 5050.
- [IvanPanzera/fnmr-qwen3.8-flash-next](https://github.com/IvanPanzera/fnmr-qwen3.8-flash-next): token-level traces over 1,800 questions across 12 domains.

Use these to build and test the simulator before touching an engine. The DeepSeek-V2-Lite and
Qwen3-235B traces are the closest in shape to what we run.

---

## 3. Implementation hooks

### InferSSD (wici-ai/inferssd), Apache-2.0 with an MIT llama.cpp core

**Where the cache decides what to keep.** `engine/ggml/src/ggml-ssd/host/expert-cache.h` line 159:
`enum policy_type { window, lru, lfu, decay, count_decay2 } policy = window;`, with per-layer slot
ranges and size classes. The VRAM tier is a separate module, `engine/ggml/src/ggml-ssd/stream`,
documented as "retained elastic global residency, count decay and measured admission" in
`docs/ssd-reader-configuration.md`. `docs/configuration.md` describes one pool of host slots shared
between residency and prefetch landing, and the rule that protects predictions: "A read takes the
slot of a less likely entry, never one of another predicted expert."

**The learned-policy seam.** `engine/ggml/src/ggml-ssd/place/runtime-policy.h` holds
`prefetch_use_probability(selected, novel)` (rule of succession), `prefetch_read_value(p, issue_us,
start_us, read_us, windows, ...)` which scores a speculative read against the drive's measured idle
windows, `best_read_run()` to keep only the prefix of reads worth issuing, and EMA cost filters with
spike rejection and per-layer cost fits. Replacement itself is still count-decay.

**Where prefix pinning attaches.** Two places, and the second is the right one:

- `expert-cache.h`'s policy enum: add a pinned mask alongside it. Small, but it fights the shared
  slot pool.
- `place/runtime-policy.h`: it already computes a per-expert value score and already distinguishes
  predicted from novel entries. A prefix-keyed pin is a third entry class with a floor on its value
  score. This is where the code already expresses "this expert is worth more than the one you are
  about to evict".

**Layer split across two unequal GPUs.** `--split-mode layer` and `--tensor-split 1,3`
(`docs/quickstart.md`). "Each participating GPU owns the expert cache for its layers and applies the
configured VRAM tier budget locally." The launcher sizes layers by each card's free memory, so
different cards are the normal case, not the exception. This is the best two-GPU story of the three
candidates.

**How hard is striping.** One ring per source: `ssd::io::pool_ring`, io_uring on Linux, IoRing on
Windows, persistent reader threads on macOS. "Every expert read goes through one ring per OS." The
ring is already threaded and already scaled: PR
[#556](https://github.com/wici-ai/inferssd/pull/556) raised the reader cap from 8 to 32 and split the
work and completion locks, and PR
[#644](https://github.com/wici-ai/inferssd/pull/644) added a parallel direct-I/O reader and async
prefetch specifically to kill a "serialized QD=1 mmap cold-tail per-layer embedding (PLE) hard
fault". So the concurrency is there; what is missing is the *addressing*.

Striping needs three changes, in this order: a per-expert drive index in the source index (the
source index already maps expert byte ranges in the GGUF files, and an optional "expert pack"
regroups slices by layer and expert at 4 KiB alignment for cleaner reads, costing another 269 GiB
for DeepSeek); one ring per drive; and a placement rule that spreads hot experts across drives.
`moe_placement.py` from the 1bit tree already computes per-device shares from a trace (34.8% /
34.8% / 24.7% one-device share on their traces, using Kernighan-Lin, not a greedy chain). That tool
is the placement half, done.

**Effort estimate: two to three weeks.** A week for the drive index and the second ring, a week for
the placement rule, and the rest for the measurement, because the cold tail is the thing that will
move and it needs a real drive to show up.

### Magnitude (magnitudedev/magnitude), Apache-2.0

**Where the cache decides what to keep.** `inference/engine/executor/src/experts/reuse.rs`: "the one
ranking of what the bank holds ... It decides every residency choice (the store's demand victims,
its reserve's and a shrink's ...)." Expected uses within a turnover window are computed from the
latest step's front rows and a calibrated history rate, ties broken toward sooner uses. Not LRU, and
the single best-designed residency module of the three.

Supporting modules, all in the same directory: `interest.rs` (per-expert probability from measured
rates), `landing.rs` (separates a file miss's landing from residency), `horizon.rs`
(`RegimeEpoch`, invalidates learned prices when the physical regime changes), `shadows.rs` (true-route
shadows at every depth of foresight, `BEHIND = DEPTHS - 1` steps of lag to keep the estimate
honest), `conveyor.rs` (asserts "records are touched, without ever evicting active-tier or landing
entries").

**Where prefix pinning attaches.** `directory/mod.rs` already keeps "upcoming drafted/active burst,
keyed by (layer, expert) -> (step, p): protects residents needed by the upcoming drafted tokens from
eviction." A prefix pin is the same mechanism with a different key: instead of protecting the
experts the *next tokens* need, protect the experts the *fixed prefix* needed. The eviction path is
already written to respect a protection set. This is the smallest diff of the three engines.

**Effort estimate: under a week**, if the two-GPU story holds. **Flag:** every published Magnitude
benchmark is single-GPU (RTX 3090, 5090); the executor model spans devices but nothing is measured on
two unequal cards.

### SGLang Paged Experts, Apache-2.0

**Where the cache decides what to keep.** `python/sglang/srt/layers/moe/paged_experts` is the layer
module; `python/sglang/kernels/ops/moe/paged_experts.py` is the JIT residency kernel: "the per-step
decision and the expert page-in on the GPU. Used by `sglang.srt.layers.moe.paged_experts` so a decode
step pages experts without a host sync and can be captured in a CUDA graph. All index tensors are
int32 on the GPU." The disk tier is `expert_cache.py` (`ExpertReader`, O_DIRECT, several reads in
flight, buffered fallback where the filesystem refuses O_DIRECT), added by PR
[#49195](https://github.com/sgl-project/sglang/pull/49195).

**Where prefix pinning attaches.** The eviction decision runs on the GPU inside a JIT kernel, which
is why it can stay in the CUDA graph. A pinned mask would have to be another int32 index tensor
consumed by that kernel. Doable, but it puts a policy change inside a shader, and the two hard limits
remain: paged experts rejects speculative decoding at startup, and rejects TP, EP, DP, EPLB and
fused shared experts, so it is one GPU by construction.

**Effort estimate: two weeks** for pinning alone, and it does not solve the two things this box
needs.

---

## 4. Expected gain and effort

### F9, prefix-keyed pinning

**Best-estimate gain.** The two direct measurements both say static pinning loses to LRU on its own:
59.2% vs 65.9% at a 13.4% budget (Cacheable by Design, layer 24, code domain), and 57% vs 74%
on-domain for an oracle table (2608.12103). The favourable case is the one neither paper measured: a
fixed prefix, where the domain does not change and the Jaccard argument says the expert set is
stable. Read the on-domain numbers as the ceiling and the off-domain numbers as the floor.

My estimate, and it is an estimate: **+3 to +8 points of hit rate on repeated-context requests,
near zero on one-shot**, provided the pin set is *added to* LRU rather than replacing it. The
supporting evidence is Cacheable by Design's stacking result (~80% miss reduction when a cache-aware
reroute and a trained locality loss are combined, "far cheaper than either alone") and FlashMoE's
51% hit-rate gain from combining recency and frequency. Pinning is a third signal in the same stack.

**Effort: 3 to 5 days.** A pinned mask in the eviction policy plus a way to derive it from a trace.
The plumbing exists everywhere already (Strata's `--expert-profile-save`, SGLang's radix cache,
InferSSD's per-layer slot ranges), and the simulator in MoE-Infinity's `benchmarks/cache_simulator/`
means most of the work is offline.

**Main failure mode: the pin set eats the budget.** 384 experts per layer. A long prefix can route
to a large fraction of them, and a pin set covering half the budget leaves the working set nothing,
which is exactly the 21-45% collapse in 2608.12103. Second failure mode: with N concurrent sessions
you get N pin sets fighting for one budget and the hit rate decays back to LRU. Third: it does
nothing for the first request, which is the one a user waits on.

### F8, multi-drive striping

**Best-estimate gain.** No engine has it, so there is no direct number. The indirect evidence is
strong and points the same way. 1bit's oracle measurement: with one layer's 1-2 misses in flight,
each read pays the drive's latency under load; with all of a token's reads in flight together, it is
**1.4-4.8x faster from the same bytes**. And the drive under load gave 1.2-4.2 GB/s for random 1-3
MiB reads with 8 in flight, against a 3.7 GB/s single-stream ceiling. Two independent drives double
the in-flight parallelism, which is precisely the lever the oracle result identifies.

**My estimate: +20 to 60% decode tok/s**, if the workload is latency-bound (it is, at 25-50%
residency) and the drives are independent. If it is bandwidth-bound at high residency, much less.

**Effort: two to three weeks**, per the InferSSD breakdown in section 3.

**Main failure mode: a hot expert on the slow drive is a tail-latency problem.** One expert's slices
land on one drive, so the placement rule has to be co-activation aware, not round-robin. And the
cold tail is already the thing that hurts: PR #644 exists because a serialized QD=1 read per layer
was the bottleneck before it was fixed. Striping a slow drive does not fix a cold tail, it doubles
the number of cold tails.

---

## 5. Recommendation

**Engine: InferSSD.** It is the only candidate where DeepSeek V4.1 Flash and the SSD expert path are
both live in the current release, which is the whole reason this PoC exists. It already handles the
two unequal GPUs (`--split-mode layer`, `--tensor-split 1,3`, launcher sizes layers by free memory).
Its `place/runtime-policy.h` is the right hook for a calibrated policy, and its io ring already runs
32 readers with split locks, which is the headroom striping needs.

SGLang is the stronger paper: measured 14 tok/s decode on DeepSeek-V4-Flash, 137 GiB of experts,
RTX 5070 Ti 16 GB, 62 GB of RAM, PCIe 5.0 NVMe. But it rejects speculative decoding at startup and
is single-GPU by construction, and this box needs both. Magnitude has the best residency design and
the smallest diff for pinning, but it is a product with thin docs, its two-GPU support is unproven,
and the design notes its code cites are not in the tree.

**Feature first: F9, prefix-keyed pinning.** Three reasons, in order of weight.

1. **It fits the two weeks.** F8 needs a second drive and two to three weeks of engine work. F9
   needs a mask and a trace, and most of it can be done in the simulator before an engine is touched.
2. **It produces the harness F8 needs.** The trace tooling in section 2 and the cache simulator in
   MoE-Infinity are prerequisites for measuring striping anyway. Build F9, and the measurement rig
   for F8 comes with it.
3. **The evidence for F9 is weak and that is a reason to do it, not a reason to skip it.** Both
   direct measurements say static pinning loses to LRU on its own. Neither measured the case we care
   about: one fixed prefix, one domain, repeated. If the Jaccard argument is right, that case is
   where pinning wins, and nobody has looked. Five days is a cheap way to find out.

**The one thing to watch.** Do not build F9 as a replacement for LRU. Both papers that measured it
say the static set loses on its own, and the stacking result says the gain is in combining. Pin the
prefix, let LRU manage the rest, and measure the delta against LRU alone. If the delta is under two
points, F9 is a dead end and the two weeks should have gone to F8.

---

## 6. Confidence

Verified in source or docs: every InferSSD, Magnitude, SGLang and Strata file and symbol named
above; the 1bit measurement tables; the three arXiv abstracts and the two HTML papers.

Flagged, not confirmed: Magnitude's two-GPU support and its lack of a public trace dump;
InferSSD and KTransformers and vLLM lacking a trace tool (absence of evidence, not evidence of
absence); Nunspark's cache policy; the +3 to +8 point and +20 to 60% estimates in section 4, which
are mine and not the papers'.

Not checked: whether any of the six public trace datasets contains a shape close enough to DeepSeek
V4.1 Flash's 384-expert, top-6 routing to be used directly. That is a download and a look, not a
research question.