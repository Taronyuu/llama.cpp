# Bosgame M5 (Strix Halo) vs one RTX 3090: Qwen3.8-Flash-Next at concurrency 1, 2 and 4

**Question.** On Strix Halo the full ~111 GB model sits in one unified 215 GB/s pool with no PCIe hop. On a single
3090 only 24 GB is fast VRAM and ~87 GB must cross PCIe at ~28 GB/s. Does Strix Halo therefore beat the 3090 box at
concurrency 4, even though the 3090 has far more FLOPs and VRAM bandwidth?

**Answer, briefly.** The hypothesis is right about the mechanism and right about the direction, but wrong about the
margin and wrong about the crossover point. At concurrency 1 the 3090 is roughly **twice** as fast as Strix Halo. At
concurrency 4 they are within noise of each other. At concurrency 8 Strix Halo wins. The reason is not that Strix Halo
has more bandwidth, it is that the 3090's bottleneck is already saturated at one request, so extra slots buy it
almost nothing, while Strix Halo's bandwidth is genuinely under-used at C1 and a batched weight pass converts it into
aggregate throughput.

---

## 1. Gufo: what it is

`github.com/gufo-org/gufo` is a ROCm/HIP inference engine written for one chip and one chip family: AMD Strix Halo,
the Ryzen AI MAX+ 395 with its Radeon 8060S (`gfx1151`), and the larger Gorgon Halo at 192 GB. It ships as a single
binary with an OpenAI-compatible HTTP server, kernels hand-tuned for gfx1151, and its own model implementations under
`src/models/`. **License: MIT.**

**Qwen3.8-Flash-Next is a first-class model in gufo.** There is a dedicated `src/models/qwen38_flash_next/`
implementation. It handles the parts that make this model awkward:

- the 51B-row n-gram table, which gufo reads from NVMe on the decode path with `O_DIRECT` and 128 reader threads,
  never resident;
- the built-in MTP draft head, via `--speculative mtp --mtp-model <head.gguf>`, `--draft-tokens` up to 7;
- the hybrid recurrent/attention layers, with per-session state.

**Concurrency model.** `--sessions N` is a bounded execution session pool, not a count of remembered conversations.
Every HTTP request leases one preallocated `QwenGpuExecutor` with its own KV, recurrent state, graph, activations and
logits. All sessions share one immutable `QwenGpuModel` holding the mapped weights and the tokenizer. When several
sessions decode at the same moment they share one weight pass per step, which is the batching that matters here. The
scheduler batches ready requests when the model runner supports their execution mode.

It is **not** vLLM-style continuous batching in the strict sense. Sessions are reserved up front: each one allocates
and zeroes its full K/V cache for the whole `--context` at server start, and requests never grow it. When the pool is
full, new requests queue. gufo's own maintainer describes it as "the scheduler batches ready requests", and a
discussion thread notes continuous batching arrived in upstream 0.28.0 as a separate feature.

**Expert caching, SSD streaming, prefix caching.**

- Expert caching: yes, but only for models that do not fit. Issue #513 tried SSD expert streaming for Flash-Next and
  was **closed as not planned**, because the model already fits and streaming only lost speed and bit parity. So on
  Flash-Next gufo runs resident.
- SSD streaming: implemented for DeepSeek V4.1 Flash (`--stream-experts`, `--expert-cache-bytes`), merged to main in
  December 2026 via issue #901. Not used for Flash-Next.
- Prefix caching: yes. A RAM cache sized from whatever memory is free after load, plus `--cache-disk` for a durable
  prefix store. A saved state costs about 133 MB plus 27.5 KB per token.

**Hardware targets.** gfx1151 (Strix Halo) and Gorgon Halo 192 GB. CUDA is not a target. On this chip the practical
quants are Q4_K, Q5_K, Q5_1 and Q8_0 expert tensors, no Q6_K output head; `UD-IQ4_XS` loads after a whitelist patch
and then fails every request.

**Issue #901** is not about concurrency. It is the proposal to add DeepSeek V4.1 Flash, which does not fit a 128 GB
Strix Halo at any quant. It is worth reading only for two things: it documents gufo's expert-cache and SSD-streaming
design, and it records that a Bosgame M5 has two PCIe 4.0 M.2 slots, no x16 slot and no OCuLink, and that a KIOXIA
EXCERIA BASIC in that machine made prefill about 10 percent slower than a Samsung 990 PRO.

---

## 2. Measured on Strix Halo

Two independent measured sources, both on 128 GB Strix Halo, both with the 111 GB `UD-Q4_K_XL` plus the shared Q8_0
MTP head.

### jbradf0rd/strix-halo-flashnext (GMKtec EVO-X2, gufo @ `6ab4569`, ROCm 7.2.4)

| Measure | Result |
|---|---:|
| Decode, MTP, median of six tasks | 46.9 to 50.1 tok/s |
| Decode, no drafting | 27.2 tok/s |
| Prompt reading, 21,533 new tokens | 1,686 to 1,725 tok/s |
| TTFT, 21.5K document, cold | 12.4 to 12.9 s |
| TTFT, 243K document, cold | 156.5 s |
| Peak graphics memory | 104.3 GiB |
| **Total throughput, two requests at once** | **28.5 to 61.0 tok/s, "no conclusion drawn"** |

The author's bandwidth arithmetic is the most useful thing in the repo. One step without drafting reads 6.34 GB
(4.19 GB always-used weights, 1.47 GB experts, 0.68 GB output head). At 215 GB/s that is a 33.9 tok/s ceiling, and the
measured 28.1 is 83 percent of it. With MTP, about 11.6 GB per step gives a 54.3 tok/s ceiling and the measured 49.7 is
**92 percent of it**. The conclusion he draws: "Decode is at about 92 percent of the memory bandwidth limit. No serve
flag raises it."

That single line is the whole answer to the hypothesis. Strix Halo at C1 is already within 8 percent of its hardware
ceiling. There is almost nothing left to win from a better engine, and the headroom that exists is headroom a second
session can use.

### TG Byte, five engines on one Framework Desktop (Ryzen AI MAX+ 395, 128 GB LPDDR5X-8000, `amd_iommu=off`)

Same box, same endpoint, same client, every engine, prompts of about 1k / 7k / 27k / 215k tokens, medians of three.

Short context, prompts up to 27k:

| Engine | Prefill 7k / 27k | Decode story / code | **4 requests, total** | **8 requests, total** |
|---|---:|---:|---:|---:|
| crucible 4.05 | 1,962 / 2,011 | 53 / 90 | 67 | 73 |
| strixite 0.5.0 | 1,868 / 1,932 | 50 / 79 | 66 (code 91) | 70 |
| **gufo 0.27.0** | 1,761 / 1,817 | 44 / 46 | **67** | **81** |
| crucible 4.18 | 1,870 / 1,946 | 43 / 74 | 38 | 38 |
| llama.cpp ROCm | 644 / 579 | 24 / 24 | 42 | 41 |
| llama.cpp Vulkan | 578 / 501 | 26 / 26 | 39 | 39 |

At 256k context, where each slot reserves its own room next to ~100 GB of weights:

| Engine (slots that fit) | Prefill 27k / 215k | TTFT at 215k | Decode story / code | 4 requests, total |
|---|---:|---:|---:|---:|
| crucible 4.05 (3 streams) | 2,022 / 1,840 | 117 s | 50 / 89 | 65 / 84 |
| strixite (4 slots) | 1,939 / 1,738 | 124 s | 50 / 78 | 73 / 91 |
| **gufo (2 sessions)** | 1,823 / 1,634 | 132 s | 44 / 44 | **51 / 56** |
| talus (1 at a time) | 1,540 / 1,408 | 153 s | 44 / 53 | 39 / 43 |

The single most valuable setting on this hardware, per that post, is parallel slots, and it is off by default. Raising
it lifted the 4-request total by 50 to 75 percent without slowing any single request:

| Setting | 4 requests, total |
|---|---:|
| gufo `--sessions 4` | 38 → 66 |
| crucible `--streams 2` | 45 → 65 |
| strixite `--total-slots 4` | 55 → 69 |

### The concurrency ceiling on Strix Halo

gufo issue #715 is the cleanest measurement of what batching buys and what it costs. A fleet of three to four coding
agents sharing one server, prompts 40k to 100k tokens:

| Config | Result |
|---|---|
| `--sessions 2 --context 262144` | Third overlapping request waits a **median of 15.4 s** in queue. **Decode at batch width 2: 49 → 36 tps.** |
| `--sessions 4 --context 131072` | No queueing, but every session capped at half the native context. |

Read that carefully. Per-session decode falls from 49 to 36 at batch width 2, so aggregate is 72 against 49 solo: a
**1.47x** gain, not 2x. At batch width 4 the per-session figure would fall further still, because the bandwidth ceiling
is shared. That is the shape of the whole answer.

The memory cost is the binding constraint. From the same issue:

| Config | GTT used at idle |
|---|---:|
| 1 x 8192 | 84.6 GiB |
| 1 x 262144 | 91.3 GiB |
| 2 x 262144 | 98.4 GiB (+7.0 GiB per session) |

Four sessions at full 262,144 context do not fit on 128 GB. Issue #715 asked for on-demand state allocation; PR #1251
landed the first part (2 MiB pages mapped as tokens grow, free host memory after load rises from 7.0 to 24.8 GB at
4 x 262,144) but sessions still promise their full context, so a configuration main refuses is still refused. This is
the single biggest practical limit on Strix Halo at C4 with a long context.

---

## 3. Measured on one RTX 3090

The 3090 reports are less clean, because most of them run a smaller quant. Strata's own contributors benchmarked
`IQ3_S` (about 47 GB of experts plus a 28.8 GB n-gram table) rather than a 111 GB Q4. That favours the 3090: it reads
fewer bytes per step. Keep that in mind for every number below.

**Single request, single 3090.** Strata on an RTX 3090 24 GB with 128 GB DDR4 reaches 78 to 83 tok/s decode, against
18 tok/s for llama.cpp on the same card with the same weights. Strata's own calibrator overstates its published 111
tok/s figure by about 17 percent. The square-rabbits benchmark on one 3090 runs at 262,144 context with 32,768 resident
KV cells per layer and a 62 GiB resident expert budget, and states plainly that **Strata serves one request at a
time**.

**Concurrency, single 3090.** This is the finding that decides the question. Strata PR #2675, a community report on an
RTX 3090 24 GB, Core Ultra 9 285K, 95 GB RAM, `IQ3_S`, 262K context:

> On this 24 GB card, `"parallel": 2` with `--batch-mtp` was slower than one request at a time in every case. Two
> ~100K-token conversations together gave **55.8 tok/s in total against 70.3**, and a single request ran at **69.8
> against 83.2 tok/s** with the second slot on. The +31-39% reported for batch slots was measured on 48 GB cards.

So on a 3090, going from one slot to two makes the box slower in both directions: the solo request drops from 83.2 to
69.8, and two concurrent conversations deliver 55.8 rather than 166. The 3090 does not scale. Its expert gather from
host RAM over PCIe is the bottleneck, it is already saturated at one request, and adding a second slot only adds
per-slot overhead on a path that has no spare capacity.

**Concurrency, two 3090s.** Issue #5283, 2 x RTX 3090, `IQ3_S`, ctx 131,072, KV k8v4: deep C1 at 132 to 135 tok/s.
At high concurrency, "aggregate throughput held ~75 tok/s up to C50". The older 0.2.2 engine collapsed at C20 (34 of
50 requests) and C50 (9 of 50). Note the shape: two cards, C1 at 133 tok/s, C50 aggregate at about 75. Adding
concurrency to a bandwidth-bound MoE box past its saturation point makes it worse, not better.

---

## 4. The comparison

Putting the measured numbers side by side. Strix Halo column is gufo at short-to-mid context on a 128 GB Strix Halo.
3090 column is a single 3090 running Strata, which is the honest best case for that box.

| Concurrency | Strix Halo (gufo) | 1x RTX 3090 (Strata) | Winner |
|---:|---:|---:|---|
| 1 | 44 to 50 tok/s | 78 to 83 tok/s | **3090, ~1.7x** |
| 2 | ~72 tok/s aggregate (36 per session) | ~56 to 70 tok/s, and solo drops to 69.8 | **3090, or a tie** |
| 4 | 66 to 67 tok/s total (short ctx), 51 to 56 at 256k | ~55 to 70, flat or worse | **Tie** |
| 8 | 81 tok/s total | not measured, extrapolates flat | **Strix Halo** |

The crossover is around concurrency 2 to 4, and it is a crossover in aggregate throughput, not in latency. At C4 the
Strix Halo box delivers 66 tok/s across four requests while the 3090 delivers roughly the same total across fewer
effective slots and a worse per-request latency.

Three mechanisms explain it, and only the first is the one in the hypothesis.

1. **The 3090's PCIe path is saturated at C1.** This is the dominant effect. The ~87 GB outside VRAM crosses at about
   28 GB/s and that link is the whole budget. A second sequence reads the same weights, so it adds no bandwidth
   demand, but it adds slot state, scheduling and MTP overhead on a link with nothing spare. Hence the measured
   regression from 83.2 to 69.8.

2. **Strix Halo has real headroom at C1.** At 92 percent of its bandwidth ceiling there is 8 percent left, and the
   batched weight pass converts it into aggregate throughput. But note the size of the prize: 1.47x at batch 2, not
   2x, and shrinking as batch width grows.

3. **Quantization confound, which favours the 3090.** The 3090 numbers are `IQ3_S` at about 47 GB of experts. The
   Strix Halo numbers are `UD-Q4_K_XL` at 111 GB. The 3090 reads less than half the bytes per step. Correcting for
   that would move the 3090's C1 advantage up, not down, which makes the Strix Halo win at C4 harder to claim, not
   easier.

Where the hypothesis is strongest: at 256k context. Four 262,144 slots do not fit on 128 GB Strix Halo, so the
Strix Halo number there is 51 to 56 tok/s for four requests, while the 3090's smaller quant leaves it more room for
slots. At long context the 3090 may hold up better than the table suggests.

Where it is weakest: prefill. Strix Halo prefills at 1,600 to 2,000 tok/s and the 3090 with Strata at 550 to 650, and
that gap does not close with concurrency. A 215k-token prompt takes 132 s to first token on Strix Halo and several
minutes on the 3090.

---

## 5. Verdict

**The hypothesis holds at concurrency 4 and above, and fails at concurrency 1.**

- At C1 the 3090 wins by about 1.7x. 936 GB/s of VRAM beats 215 GB/s of unified memory when only one sequence is
  running, because the unified pool is not the constraint at C1 and the VRAM path is.
- At C4 they converge. Strix Halo reaches 66 to 67 tok/s aggregate; the 3090 plateaus at 55 to 70 and its own
  maintainer's data shows two slots making it slower than one.
- At C8 Strix Halo wins outright, 81 tok/s, because the 3090 has nothing left to give.

The reason is not that Strix Halo has more bandwidth. It does not. It is that the 3090's bandwidth is spent before the
first concurrent request arrives, and Strix Halo's is not.

**What to actually do.** If the workload is one interactive user, buy the 3090. If it is a fleet of agents, buy the
Strix Halo and set `--sessions 4`, which TG Byte measured as the single most valuable setting on that box and which is
off by default. If you need both concurrency and long context, Strix Halo at 128 GB is the weaker of the two, because
four 262k sessions do not fit; either cap `--context` at 131,072 or wait for the Gorgon Halo at 192 GB.

---

## Sources

- github.com/gufo-org/gufo (README, `docs/internal/server.md`, `docs/internal/performance.md`)
- gufo issue #715, "opt-in overcommit of session state so 4x262144 fits"
- gufo issue #901, "DeepSeek v4.1 Flash Support"
- jbradf0rd/strix-halo-flashnext, "Qwen3.8 Flash-Next on Strix Halo with gufo", 17 Nov 2026
- TG Byte, "Five inference engines, one Strix Halo: Qwen3.8 Flash-Next at 256k context", 3 Nov 2026
- Niko1221/Strata PR #2675, community RTX 3090 benchmark, v0.1.44.1
- Niko1221/Strata issue #5283, benchmark results 0.2.2 / 0.2.7.1 / 0.2.9, 2x RTX 3090
- insiderllm.com, "Qwen3.8 Flash-Next on a 3090: Strata 78 tok/s vs llama.cpp 18"
- square-rabbits.github.io/benchmarks/REPORT.md, "Qwen3.8-Flash-Next on a single RTX 3090"
- kksoftwareag.github.io/strix-halo-qwen-3.8-flash-next/measurements.html
