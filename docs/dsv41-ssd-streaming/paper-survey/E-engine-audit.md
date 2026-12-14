# Engine feature audit: who already has the streaming/caching pieces

Scope: real, inspectable 2026 inference engines, checked for the nine features this PoC needs to
run DeepSeek V4.1 Flash (250-350 GB of experts) from a Gen5 NVMe into 24 GB + 16 GB of VRAM and
128 GB of RAM. Second candidate, Qwen3.8-Flash-Next (111 GB on disk, 71.7 GiB of routed experts,
26.8 GiB of per-layer token embeddings, so it fits resident), is noted where an engine supports it.

Method: docs and source of each project, read 2026-12-09. Nothing was built or run. Cells marked
"flag" are inferences I could not confirm from source. Where a repo was available I read the code
rather than the marketing page, and the file path is given so the claim can be re-checked.

Feature keys:

- **F1** expert cache in VRAM and/or host RAM, and which replacement policy
- **F2** a second tier that is a predicted-prefetch buffer, separate from the live working set
- **F3** learned or calibrated replacement, better than LRU/LFU
- **F4** draft-driven prefetch: the MTP or spec-decode draft union fetched before verification
- **F5** cost-aware draft length: cap the draft when transfer outruns accepted tokens
- **F6** cross-layer router lookahead prefetch, k >= 1 layer ahead
- **F7** heterogeneous two-GPU support (different models, bandwidths), layer split or EP
- **F8** multi-drive striping of one token's experts across two NVMe
- **F9** prefix/radix-keyed expert set pinning (which experts a fixed long context routes to)

---

## 1. Matrix

### F1-F4

| Engine | License | DeepSeek V4.1 | F1 cache + policy | F2 predicted buffer | F3 learned replacement | F4 draft-union prefetch |
|---|---|---|---|---|---|---|
| [Strata](https://github.com/Niko1221/Strata) | MIT | **dropped after 0.2.13** | **yes**, decayed-LFU pairs, pinned top 25% | **part**, `foresight_swap` slots | no | **part**, `pf_verify` in strata-ling32 |
| [InferSSD](https://github.com/wici-ai/inferssd) | Apache-2.0 (llama.cpp MIT) | **yes**, `deepseek41` | **yes**, window/LRU/LFU/decay/count-decay2 | **part**, predicted entries protected | **part**, learned rank rates + cost fits | no |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | yes (GGUF) | **yes**, ClassLRU (CRF, half-life) | no | no | no |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | MIT | yes (GGUF) | **yes**, `lru` or `classlru` | no | no | no |
| [SGLang](https://github.com/sgl-project/sglang) | Apache-2.0 | **yes**, measured 14 tok/s | **yes**, per-layer K slots, LRU on device | **part**, pre-copy into LRU slots | no | no (spec decode refused) |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | yes | no, only whole-layer `cpu_offload_gb` | no | no | no |
| [Magnitude](https://github.com/magnitudedev/magnitude) | Apache-2.0 | **yes**, `deepseek41` | **yes**, expected-use ranking | **yes**, landing + reserve tiers | **yes**, calibrated per-source rates | **yes**, DEPTHS = verify rows |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | Apache-2.0 | yes (V4-Flash) | **part**, fixed K experts/layer on GPU | no | no | no |
| [1bit](https://1bit.gg/moe-streaming.html) | Apache-2.0 | no (Qwen/GLM/Coder) | **yes**, LRU shared or per layer, size classes | **part**, prefetch queue | no | no (measured, not built) |
| [exo](https://github.com/exo-explore/exo) | Apache-2.0 | no | no | no | no | no |
| [Ollama](https://github.com/ollama/ollama) | MIT | yes (GGUF) | no | no | no | no |

### F5-F9

| Engine | F5 cost-aware draft | F6 lookahead prefetch | F7 two unequal GPUs | F8 multi-drive stripe | F9 prefix-keyed pinning |
|---|---|---|---|---|---|
| Strata | **yes**, adaptive K vs measured verify cost | **yes**, k=1 (`STRATA_LOOKAHEAD_K`) and k=2 code | **yes**, Main/Helper roles, 4090+3090 measured | no | no |
| InferSSD | no | **yes**, k=1, applied in prefill and decode | **yes**, `--split-mode layer` + `--tensor-split` | no | no |
| llama.cpp | no | no | **part**, `-ts` split, unweighted | no | no |
| ik_llama.cpp | no | **part**, `--prefetch-experts` page-cache read-ahead | **yes**, `-ts`, split-mode graph, "combine with -ts when unequal" | no | no |
| SGLang | no | **yes**, k=1, up to 3 predicted experts | **no**, paged experts rejects TP/EP/DP/EPLB | no | no |
| vLLM | no | no | **part**, EP/TP/PP, homogeneous assumed | no | no |
| Magnitude | **part**, flag: depth tied to verify rows | **yes**, multi-layer, per-depth shadows | **part**, flag: executor model spans devices | no | no |
| KTransformers | no | no | **part**, CPU+GPU split, not two GPUs | no | no |
| 1bit | no | **yes**, k=1 gate-ahead, k=2 two-ahead, plus a block predictor | **part**, three-way GPU/NPU/CPU on one box | no | no |
| exo | no | no | **yes**, topology-aware split, TP, RDMA | no | no |
| Ollama | no | no | no | no | no |

Headline: **F8 and F9 exist nowhere.** F5 exists in exactly one engine. F4 exists in two, one of
them in a model path that no longer ships.

---

## 2. Engine by engine

### Strata (Niko1221), MIT, 57.6k stars, release 0.2.29

The most complete engine on this list, and the one whose premise just changed.

**DeepSeek V4.1 Flash support was removed.** `docs/DEEPSEEK41.md` says, verbatim: "Strata no longer
runs DeepSeek V4.1-Flash. Version 0.2.13 was the last one that set it up and started it." The
DeepSeek engine packages stay pinned at 0.1.59 in `docs/CAPABILITIES.md`, and the model table lists
only Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. The current flagship models are Qwen3.8-Flash-Next
(the second candidate here) and Hy4-flash (`docs/hy4-flash/README.md`: 83.4 GiB of trunk experts in
RAM, 128 GiB host recommended). HANDOVER.md section 10 was written against 0.2.4 and is stale on
this point.

**F1 yes.** `engine/include/strata/core/ink_expert_policy.hpp` is the policy in plain form: every
routed expert gains 1.0, a round swaps the hottest non-resident expert in for the coldest
non-pinned resident one while `usage(in) > usage(out) + min_gain`, at most `swaps_cap` swaps (16
below 12.5% residency, 32 below 25%), the top `pin_frac` 25% never move, then all usage is
multiplied by `decay` (0.7). That is decayed LFU with a pinned head, per layer slot ranges
(`set_per_layer_admission`, `engine/src/core/...` comments explain the measured failure of global
arrival-order admission: 2.97% hit rate global versus 21.4% at 8 slots per layer).
`engine/include/strata/core/expert_cache.hpp` states the design stance: the cache never evicts on
its own because "eviction policy is a measured question (R4.1's LFU-decay vs LRU sweep)". Offline
policy experiments exist: `terminal/tools/replay_cache_policy.py`, and `--dump-routing`.

**F2 part.** `engine/include/strata/core/foresight_swap.hpp`: opt-in `STRATA_FS_SLOTS`, "a few VRAM
slots per layer on each card, apart from the expert cache, refilled on their own copy stream with
experts that just missed", and with `STRATA_FS_AHEAD=1` the router look-ahead feeds them too. The
verify pool takes an expert from a slot if its copy has landed, so a foresight hit behaves exactly
like a cache hit. It is a genuine second pool that admission never consults, but it is a landing
zone that keeps being overwritten, not a pinned predicted set. The older tiering (`--pcie-frac`, the
peer tier, the stage lend regions) is capacity sharing, not prediction.

**F3 no.** Counts and decay only. The replay tool is the closest thing to a learned replacement.

**F4 part.** Only in the newest engine. `engine/src/ling32/ling32_tier_store.cu` line 439:
"pf_verify: experts per layer prefetched for a speculative verify batch (2..16 tokens, from the
union of the rows)", default 4 on CUDA, measured "RTX 5090, MTP K=1 / adaptive: 116.8 -> 121.4
tok/s; 8 and 12 give the same". In the Qwen engine, `engine/include/strata/core/verify.hpp`
computes the same union cost on the CPU ("1.75x one token's misses for T=2, 2.4x for 3, 3.05x for
4") but I found no union prefetch there.

**F5 yes.** `engine/src/ling32/ling32_spec.hpp`: `SpecParams::adaptive` picks K per cycle from "the
measured cycle time of every verify length and the per-slot acceptance", with a fallback cost model
`mtp_verify_cost[9] = {1.00, 1.21, 1.46, 1.58, 1.95, 2.20, 2.45, 2.70}` (verify rows T=1..8) and
`mtp_step_cost = 0.07`. `--spec-block` caps K. It is time-cost aware, not byte-cost aware, and the
tier is an input: tier C (NVMe) never auto-loads the MTP head (`docs/SETTINGS.md`), which is the
crudest possible version of "drafting does not pay when streaming".

**F6 yes.** `RouterLookahead` in `engine/include/strata/core/expert_source.hpp` ("warms the next
layer's predicted file-tier experts"), with `STRATA_LOOKAHEAD_K` (default 10 experts per token),
`STRATA_LOOKAHEAD_STATS=1` to score it, and `docs/UNSLOTH_Q4.md`: "a thread applies the next layer's
router to this layer's input and asks the OS to read the predicted experts' pages. Pages only".
`engine/include/strata/core/router_lookahead_v2.hpp` implements two-layer (L+1, L+2) prediction with
the shared-expert residual input and a folded-norm router matrix, but it is only included by
`engine/src/inkling2/ink_cpu_backend.cpp`.

**F7 yes.** `docs/MULTI_GPU.md`: roles Main/Helper/Off, "the faster card is Main", "Strata puts the
faster card last", layer split auto or explicit, cards under 8 GB start Off beside a bigger card.
`docs/SECOND_GPU.md`: helper expert caches with `--expert-cache-remote-placement stripe|layer`, "no
peer-to-peer access is needed", each helper returns a weighted partial sum. Measured splits include
RTX 4090 + 3090 on NVMe. Mixing NVIDIA and AMD is refused, one engine per vendor.

**F8 no.** Only the OS: the sequential-readahead measurement runs on "two NVMe SSDs in RAID0".
`STRATA_L32_SPLIT` splits one slab read into parallel pieces on the same device.

**F9 no.** The conversation cache parks KV state (`docs/DETAILS.md`, `--conversation-cache-slots`),
and `--expert-profile-save` writes a routing histogram profile, but nothing keys an expert set to a
prefix.

Delta to build: DeepSeek V4.1 is the blocker and it is not a small one (the model path was deleted,
not disabled; supporting it again means resurrecting 0.2.13's engine against a 0.2.29 codebase,
weeks to months, or pinning the old build). Ignoring that: multi-drive striping (about a week,
`FileExpertSource` already owns blob reads), prefix-keyed pinning (days, the profile machinery is
there), wire the k=2 lookahead into the Qwen engine (days to weeks), learned replacement (weeks,
the replay harness makes it measurable). Everything else is present.

### InferSSD (wici-ai), Apache-2.0 with an MIT llama.cpp core at b8961

A llama.cpp fork with a real SSD expert tier, shipping DeepSeek V4.1 Flash right now.

**F1 yes.** `engine/ggml/src/ggml-ssd/host/expert-cache.h` line 159:
`enum policy_type { window, lru, lfu, decay, count_decay2 } policy = window;` with per-layer slot
ranges, size classes, and a documented reason for each. The VRAM tier is separate
(`engine/ggml/src/ggml-ssd/stream`), with "retained elastic global residency, count decay and
measured admission" per `docs/ssd-reader-configuration.md`. `docs/configuration.md` describes one
pool of host slots shared for residency and prefetch landing.

**F2 part.** Same file, `docs/configuration.md`: "A read takes the slot of a less likely entry,
never one of another predicted expert", and a prefill read-ahead that "borrows slots of the other
layers" and returns them empty. Predicted experts are protected from eviction, but they live in the
same slots as the working set.

**F3 part.** The prefetch policy is a learned estimator, not a learned cache:
`engine/ggml/src/ggml-ssd/place/runtime-policy.h` has `prefetch_use_probability(selected, novel)`
(the rule of succession), `prefetch_read_value(p, issue_us, start_us, read_us, windows, ...)` that
scores a speculative read against the drive's measured idle windows, `best_read_run()` to keep the
prefix of reads worth issuing, plus EMA cost filters with spike rejection and per-layer cost fits.
Replacement itself is still count-decay.

**F4 no.** The `qwen4exp` path has an MTP head (`docs/prefix-cache.md` fingerprints `mtp=`), but
prefetch is driven by the next layer's router only. No draft union anywhere in
`engine/ggml/src/ggml-ssd/place`.

**F5 no.**

**F6 yes, k=1.** `plan_prefetch(next_layer, hint_layer, hint_n, topk, demand_reads)` fires only when
`hint_layer == next_layer`. `docs/configuration.md`: "each layer's graph also predicts the next
layer's experts, best first ... reads them likeliest first, each while its read pays", and for
prefill "each layer's graph also applies the next layer's router to its input".

**F7 yes.** `docs/quickstart.md`: `--split-mode layer`, `--tensor-split 1,3`, "Each participating
GPU owns the expert cache for its layers and applies the configured VRAM tier budget locally", and
the launcher sizes layers by each card's free memory (different cards are the normal case).

**F8 no.** One read ring per source (`ggml/src/ggml-ssd/io`), io_uring on Linux.

**F9 no.** `docs/prefix-cache.md` is KV state, fingerprinted and read-only-able, not an expert set.

Delta to build: draft-union prefetch (weeks: the place policy is the right hook, the verify shape
is not exposed), k>=2 lookahead (days, `hint_layer` becomes a ring), learned replacement (weeks,
`count_decay2` is the seam), striping (weeks, one ring per drive and a per-expert drive index),
prefix pinning (days). Also the only engine besides Magnitude where DeepSeek V4.1 and the SSD path
are both live in the current release.

### llama.cpp upstream, MIT

**F1 yes**, and the policy is now the most explicit of any engine.
`src/llama-moe-cache.h`: "keeps recently and repeatedly used experts of host-resident MoE layers in
a device buffer", per-GPU cache sized by `--moe-cache-mib`, `--moe-cache-cpu-share F` to compute a
fraction of misses on the CPU. `src/llama-moe-cache.cpp` line 49: "ClassLRU: one LRU list per
frequency class ... CRF (combined recency and frequency) = uses of an expert, decayed with a
half-life of N tokens, retained across evictions; class = floor(log2(CRF))". `docs/moe-cache.md`
adds the part that matters for us: when unpinned mmap'd experts exceed 1.2x available memory the
cache reads them with `O_DIRECT` into a pinned 64 MiB staging ring per GPU, 8 threads, upload
overlapping the read. `scripts/moe-cache-tune.py` fits upload and CPU speeds and recommends cache
size and share.

**F2 no. F3 no. F4 no. F5 no. F6 no.** No prediction of any kind; misses are handled in-graph.

**F7 part.** `-ts/--tensor-split`, layer split, works on unequal cards but weights nothing by
bandwidth. **F8 no. F9 no.**

Delta to build: this is the least-work-per-feature base (ggml is small and the MoE cache is a
contained module) but every predictive feature is missing: lookahead (weeks), draft union (weeks),
cost-aware drafting (weeks), striping (weeks), prefix pinning (days).

### ik_llama.cpp, MIT

**F1 yes.** `docs/parameters.md`: `--moe-cache-mib` "experts are transferred between CPU and GPU so
that the most frequently used experts stay in VRAM", `--moe-cache-policy lru|classlru` ("classlru
tracks class usage", PR 2861), `--moe-cache-cpu-share N` (PR 2883). Note PR 2838: the cache is "not
applied to the draft model, whose MoE weights stay on the GPU", which is the opposite of using the
draft to drive expert placement.

**F2 no. F3 no. F4 no.** **F5 no.**

**F6 part.** `-prexp, --prefetch-experts`: "Stream mmap'd MoE expert weights into the page cache on
Linux", with `--prefetch-experts-threads`. It is a prefetch of expert file regions with a worker
pool; the docs do not say it is router-predicted, and the flag predates the dynamic cache. Treat as
read-ahead, flag if you need it verified in source.

**F7 yes.** `-sm graph|layer`, `-ts`, and the `--moe-cache-mib` doc line says "combine with `-ts`
when the GPUs are unequal". **F8 no. F9 no.**

Delta: same shape as llama.cpp, and the two forks are converging on the same ClassLRU idea, so a
patch written once should port.

### SGLang, Apache-2.0

Paged Experts is the closest shipping design to what this PoC wants, with two hard limits.

**F1 yes.** `docs/advanced_features/paged_experts`: each MoE layer keeps K of E experts in a K-slot
VRAM table, all E in pinned host memory, optional disk tier (`--paged-experts-enable-disk`) with
O_DIRECT reads bypassing page cache and "several in flight". Eviction is LRU, decided on the GPU by
a JIT kernel so decode stays inside the CUDA graph; host rows are also LRU; "an expert only on disk
is first read into the least recently used host row".

**F2 part.** "after a layer's copy, a side stream applies the next MoE layer's router to this
layer's input and copies up to 3 of its predicted experts that are in none of its slots into its
least recently used slots (never one holding a predicted expert)". Same pool, predicted entries
protected.

**F3 no.** LRU, and DeepSeek-V4's hash-routed layers are special-cased by keeping all their experts
resident.

**F4 no**, and explicitly blocked: paged experts rejects speculative decoding at startup. **F5 no.**

**F6 yes, k=1**, 3 experts per layer, only for softmax-topk routers ("others are skipped, logged at
startup"), which is why DeepSeek's hash layers do not get it.

**F7 no.** Paged experts is single-GPU: "tensor, expert, pipeline and data parallelism, EPLB, fused
shared experts ... are rejected at startup". **F8 no. F9 no.** A radix cache exists but is KV and
the DeepSeek-V4 example passes `--disable-radix-cache`.

Measured, and directly useful: DeepSeek-V4-Flash (137 GiB of experts) on an RTX 5070 Ti 16 GB with
62 GB of RAM, 45 GB host budget, about 14 tok/s decode, about 8.5 s TTFT for a 1.5k-token prompt on
PCIe 5.0 NVMe.

Delta to build: two-GPU support for the paged path (weeks to months: it is one GPU by construction,
the K slots and the host store assume a single rank), draft-union prefetch (weeks, currently
blocked by the spec-decode refusal, which exists because the step is replayed on timeout), learned
replacement (weeks), striping (weeks), prefix pinning of expert sets (days to weeks, next to the
radix cache). For Qwen3.8-Flash-Next it is nearly turnkey: Qwen3-30B-A3B is the documented example.

### vLLM, Apache-2.0

**F1 no.** `--cpu-offload-gb` is `UVAOffloadConfig` (`vllm/config/offload.py`): it offloads a byte
budget of **whole modules** in module order to pinned host memory, with `cpu_offload_params` to pick
parameter-name segments, plus `uva` and `prefetch` modes. Issue
[#66368](https://github.com/vllm-project/vllm/issues/66368) states the problem exactly: "`--cpu-offload-gb`
offloads MoE experts whole layers at a time in module order, although routing is skewed and the
experts a layer keeps in VRAM should be its most-used ones". That issue is the feature request for
F1 and it is open.

**F2 no. F3 no.** EPLB (`--enable-eplb`, `--eplb-config`) is load balancing: it moves expert
*mappings* between ranks and adds redundant replicas; it is not a memory hierarchy. **F4 no. F5
no. F6 no.** Prefix caching exists and is KV only.

**F7 part.** TP, PP, EP and wide EP work and are the reason vLLM wins on a cluster, but the sizing
assumes equal cards; there is no per-card bandwidth model.

Delta: the whole expert tier is unwritten, months. As HANDOVER.md concluded, vLLM is only worth it
if continuous batching dominates, and then it is a from-scratch build.

### Magnitude (magnitudedev/magnitude), Apache-2.0

Reading the Rust clears up what the marketing page leaves vague. `inference/engine/executor/src/experts/`
contains `interest.rs`, `landing.rs`, `horizon.rs`, `reuse.rs`, `shadows.rs`, `conveyor.rs`.

**F1 yes.** `reuse.rs`: "the one ranking of what the bank holds ... It decides every residency
choice (the store's demand victims, its reserve's and a shrink's ...)". An expert's expected uses
within a turnover window are computed from the latest step's front rows and a calibrated history
rate, with ties broken toward sooner uses. Not LRU.

**F2 yes.** `landing.rs` separates a file miss's landing from residency, and the conveyor test
asserts "records are touched, without ever evicting active-tier or landing entries".

**F3 yes** (calibrated, not an ML model). `interest.rs`: "The probability a step uses an expert is
the one rate the ledger has: measured for the key of every name live for the step when a read's
admission is decided", and every predicted source is calibrated. `shadows.rs` runs "true-route
shadows at every depth of foresight" with `BEHIND = DEPTHS - 1` steps of lag to keep the estimate
honest, and `horizon.rs` invalidates learned prices whenever the physical regime changes
(`RegimeEpoch`).

**F4 yes.** `watcher/passes.rs`: `DEPTHS: usize = magnitude_kernels::constants::VERIFY_ROWS as usize`,
so the foresight depth is the speculative verify window. `directory/mod.rs` keeps "upcoming
drafted/active burst, keyed by (layer, expert) -> (step, p): protects residents needed by the
upcoming drafted tokens from eviction".

**F5 part** (flag). Depth is the verify window rather than a per-step cost decision; I found no
controller that shortens the draft when transfer outruns accepted tokens.

**F6 yes, k = number of verify rows**, with per-depth shadows. **F7 part** (flag):
`docs/device-topology.md` models transfer paths "one GPU to another" and "loads spanning executors",
but every published benchmark is single-GPU on this list (RTX 3090, 5090), so unequal two-card
support is unproven. **F8 no. F9 no.**

Delta: least to build of any engine on the predictive features, most to build on trust: two unequal
cards (weeks, if it is not already there), striping (weeks), prefix pinning (days). Caveat: it is a
product with a desktop app; the repo is real and Apache-2.0, but the docs are thin and the design
notes the code cites (`designs/streamed-decode-ranking.md`) are not in the tree.

### KTransformers, Apache-2.0

**F1 part.** In 2026 it is SGLang plus KT-Kernel: `--kt-num-gpu-experts K` keeps K experts per layer
on the GPU, `--kt-enable-dynamic-expert-update` updates placement "during prefill based on actual
routing statistics", `--kt-max-deferred-experts-per-token` pipelines expert compute. All experts
must fit in DRAM; there is no SSD tier and no per-expert cache replacement during decode.
`doc/en/DeepSeek-V4-Flash.md` reports 20+ tok/s on one RTX 5090 with `--kt-num-gpu-experts 10`.

**F2 no. F3 no** (routing statistics, but a global re-placement on prefill boundaries). **F4 no**
(EAGLE MTP is available, not used to drive expert reads). **F5 no. F6 no. F7 part**: CPU+GPU
heterogeneity is the whole design, but not two GPUs with different bandwidths. **F8 no. F9 no.**

Delta: the SSD tier is absent, months, and its CPU expert compute is AMX-tuned, which our 8-core
Zen 4 partly matches.

### 1bit (1bit.gg), Apache-2.0

Not a shipped engine for this: the page states `1bit serve --moe-slots` "is kept ... the streamer
itself lives in the llama.cpp Vulkan pin (`1bit/moe-stream`), which the engine no longer builds, so
a build without it refuses `--moe-slots`". But its measurement page is the best public evidence for
the design questions in this audit.

**F1 yes** in `moe/`: pinned slots, size classes (Flash-Next's 9,216 slots pin 34.4 GiB with one
slot size, 27.0 GiB with classes), O_DIRECT into bounce buffers, reader pool, "eviction is LRU, over
one budget shared by all layers (the replays favour it) or per layer".

**F2 part**: `prefetch(layer, experts)` "only queues reads", demand reads ahead of prefetches.

**F3 no**, with data: `moe_policy.cpp` replays lru, lfu, slru, g-lru, g-lfu, W-TinyLFU and Belady
over 12 traces, and "none is more than 2.4 points above the shared LRU, and W-TinyLFU is up to 13
points below it ... the missing 7-22 points are in the future routes, which only a predictor can
see."

**F4 no** (measured instead, see below). **F5 no.**

**F6 yes**, the strongest evidence here. Gate-ahead (apply layer l's router to layer l-1's output,
k=1) predicts 82-90% of the top-k for Coder-30B, Qwen3.6-35B and GLM-4.7-Flash, covering 70-85% of
misses; two-ahead drops to 57-71% coverage. In the cache simulation, two layers ahead is the best or
tied mode on 8 of 9 traces, 5-50% over no prefetch, but "it reads 10-50% more bytes, so it only pays
when the drive has slack", and at 25-50% residency prefetch hurts. For Qwen3.8-Flash-Next the
gate-ahead form does not fit (hyper-connections): the same page's `--moe-predict block` runs layer
l+1's whole block on the current residual instead, and is "untested on device".

**F7 part**: three-way GPU/NPU/CPU split of one Strix Halo box, not two GPUs.
**F8 no. F9 no.**

Two measurements worth carrying into the PoC:

1. **MTP does not increase SSD bytes per token.** "Replayed through the shared LRU, the reads per
   generated token are the same with and without MTP, within 0.5%, at every cache size, because each
   token's experts are read once either way. MTP groups them into steps of 2.2 times as many reads,
   which keeps more reads in flight." So F4 is a latency-hiding feature, not a bandwidth cost.
2. **Demand reads are latency-bound, not bandwidth-bound.** With one layer's 1-2 misses in flight,
   "each read pays the drive's latency under load. With the oracle, all of a token's reads are in
   flight together: 1.4-4.8 times faster, from the same bytes." The design point is to queue many
   layers' reads at once.

### exo, Apache-2.0

Cluster engine: device discovery, topology-aware auto parallel, tensor parallel over RDMA/Thunderbolt
5, MLX backend, plus Linux CUDA/Vulkan/DGX Spark. **F7 yes** in the sense that matters (a
heterogeneous multi-device graph with latency/bandwidth-aware placement). Every other cell is no:
there is no expert cache, no host or SSD tier, no router prediction. Models must fit the aggregate
memory (an 8-bit 671B DeepSeek on 4 x 512 GB Mac Studios).

Delta: everything but the topology scheduler, months. Its scheduler is worth reading if we ever put
the SDD tier behind a network.

### Ollama, MIT

No MoE expert tier. The FAQ documents no setting that keeps only expert weights in RAM; issue
[#11772](https://github.com/ollama/ollama/issues/11772) has been open since 2025-08 and the fix is a
pass-through, PR [#16688](https://github.com/ollama/ollama/pull/16688) adding `num_cpu_moe` to
forward `--n-cpu-moe` to the embedded llama.cpp. No cache, no prefetch. Not a base.

### MLC-LLM, Apache-2.0 (flag: not audited in source)

Not audited. Its TVM-based stack targets whole-model compilation and TP; I found no SSD expert
streaming and no cache-tier story, and I did not read the repo, so treat the row as absent rather
than negative. Nothing in the 2026 streaming literature points at MLC for this problem.

---

## 3. What the audit changes

1. **Strata is no longer the answer for the DeepSeek path.** The feature fit is still the best on
   this list, and its remaining gaps (F8, F9, learned replacement, k=2 wiring) are exactly the kind
   of work a small team can do in a quarter. But DeepSeek V4.1 was removed at 0.2.13, and 0.2.4's
   "one 12 GB card and 46-64 GB of RAM" claim no longer applies to current releases. If the project
   stays on DeepSeek, the current build cannot run it.
2. **SGLang Paged Experts is the strongest shipping counter-example**, with a measured DeepSeek-V4-Flash
   number on a 16 GB card and 62 GB of RAM (~14 tok/s decode). Its two limits are single-GPU and no
   speculative decoding, which are precisely the two things this PoC needs.
3. **The delta a small team would actually write**, in order of leverage: two unequal GPUs behind an
   expert tier (nobody has it: Strata's helper caches are the closest, and they are for extra
   capacity, not bandwidth-aware placement); multi-drive striping (nobody has it); prefix-keyed
   expert pinning (nobody has it, though every engine has the KV analogue, so the plumbing is
   familiar); learned replacement (only Magnitude, and it is calibrated statistics rather than a
   model); draft-driven union prefetch (Strata ling32 and Magnitude only).
4. **Two assumptions worth dropping before writing code.** Learned replacement may not be where the
   win is: 1bit's policy sweep found recency within 2.4 points of the best classical policy and
   W-TinyLFU 13 points worse, with the missing 7-22 points sitting in future routes. And drafting does
   not cost extra SSD bytes, so F5's "cap the draft when transfer outruns acceptance" is the wrong
   frame for a streamed cache; the frame is read concurrency, as 1bit's oracle measurement shows.

## 4. Confidence

- Verified in source or docs: every Strata, InferSSD, Magnitude, llama.cpp, ik_llama.cpp,
  KTransformers cell; SGLang and vLLM from their own documentation pages.
- Flagged, not confirmed: Magnitude's two-GPU support (executor model suggests it, no published
  run), Magnitude F5, ik_llama.cpp's prefetch being router-predicted, MLC as a whole.
- Not checked: whether Strata 0.2.13's DeepSeek engine still runs on a current driver, or whether
  its `--parallel` works on that path (HANDOVER.md records a 0.2.5 report of no parallel requests).
  That is a Phase 0 measurement, not a reading task.
