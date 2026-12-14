# DeepSeek V4.1 Flash 1017 PoC: handover

Status: scoped, not built. This document captures the full reasoning, every number we
computed, the hardware reality, the purchase decision, the engine choice, and the open
questions. Pick up from here.

Last updated: 2026-12-09.

> **Superseded in part, 2026-12-14.** Two statements below no longer hold. The engine is
> upstream llama.cpp, not vLLM and not Strata: vLLM cannot start this model on SM86 and Strata
> removed its support after 0.2.13 while ignoring `--parallel` on the DeepSeek path. The
> model has 40 layers, not ~60. The hardware is also a different box now: one 3090 with 24.5 GB
> of RAM, not ~96 GB. Read `journal/02-research-inventory.md` for what of this still stands,
> `journal/04-vllm-recheck.md` and `journal/07-forks-and-prs.md` for the engine, and
> `doc/specs/2026-12-14-deepseek-q4-ssd-streaming.md` for the plan that supersedes the rest.
> Sections 4 through 6 (bytes per token, bandwidth ceilings) survive and were re-derived
> independently.
>
> **Start at `PLAN.md`**, not here. It holds the goal, the verified hardware, the engine decision,
> all five phases with their exit gates, the measured numbers, and the list of questions that are
> already settled and must not be re-litigated.

---

## 1. The goal

Run DeepSeek V4.1 Flash 1017 on a single box, as fast as practical, with:

- 1x RTX 3090 (24 GB VRAM),
- the PVE host's RAM (~96 GB usable if we free the VMs),
- one fast NVMe drive (Samsung 9100 Pro 1 TB, Gen5),
- Q4 quantization, 256K context,
- and vLLM as the serving engine (concurrency and continuous batching are a hard
  requirement, not a nice to have).

The PoC exists to answer two questions: how fast is it really, and is a disk/SSD expert
tier worth engineering for this box.

---

## 2. Purchase decision

Buy: **Samsung 9100 PRO 1TB**, azerty.nl, article 9232883, non-heatsink, EUR 259.

URL: https://azerty.nl/product/samsung-9100-pro-1tb-ssd/9232883

Verified live (2026-12-09): M.2 2280, PCIe 5.0 x4, NVMe 2.0, V-NAND TLC, 14700 MB/s
read, 13300 MB/s write, 1.85M / 2.6M IOPS 4K, 600 TBW, no heatsink. In stock in Raalte
(23 units) and supplier (99+). Purchase limit 2 per customer.

Variants considered (all PCIe 5.0 x4, 1 TB, live azerty prices):

| Drive | Price | NAND | Seq R/W (MB/s) | Random 4K R/W | Note |
|---|---|---|---|---|---|
| Lexar NM990 1TB | EUR 219 | spec says "MLC" (false) | 14000 / 7500 | 1.6M / 1.0M | spec sheet self-contradictory (lists PCIe 4.0); avoid |
| Crucial P510 (heatsink) 1TB | EUR 239 | TLC | 11000 / 9500 | 1.5M / 1.5M | safe budget floor, DRAM-less HMB |
| WD_Black SN8100 1TB | EUR 249 | TLC | 14900 / 11000 | 1.6M / 2.4M | best value, 2400 TBW |
| **Samsung 9100 Pro 1TB** | **EUR 259** | **TLC** | **14700 / 13300** | **1.85M / 2.6M** | **chosen** |
| Samsung 9100 Pro Heatsink 1TB | EUR 289 | TLC | same | same | heatsink variant |
| Kioxia Exceria Pro G2 1TB | EUR 279 | TLC | (Gen5) | | |
| SanDisk Optimus GX Pro 8100 1TB | EUR 309 | TLC | (Gen5) | | enterprise, overpriced for PoC |

Why the 9100 Pro over the SN8100: essentially tied on Gen5 speed, and the question is
close. The 9100 Pro wins on sustained write and brand-level sustained-read consistency;
the SN8100 is EUR 10 cheaper. Either is fine. If buying again on pure value, SN8100.

Heatsink note: the board (ASUS ProArt B850-CREATOR WIFI NEO) ships M.2 heatsinks, so the
bare drive is fine. But M.2_1 may sit under a 3090 with poor airflow. If the slot is
covered, the EUR 289 heatsink variant is worth the EUR 30.

Disk fit: 1 TB holds the Q4 model (~386 GB: ~276 GB backbone + ~110 GB Engram) or the
IQ2_XXS pack (~249 GB) with 600+ GB spare.

---

## 3. Hardware reality (the PVE host)

Board: ASUS ProArt B850-CREATOR WIFI NEO, ATX, AM5.
CPU: AMD Ryzen 7 7800X3D, 8 cores / 16 threads.
RAM: 116 GiB DDR5 (14 GiB free as of check). 4 DIMM slots, max 256 GiB.
GPUs: 2x RTX 3090 (GA102), both in the two PCIe 5.0 x16 slots, running **x8 / x8**,
passed through to VM 112 (`ai`). 24 GB each.

### M.2 and PCIe slots

From the ASUS spec (Ryzen 7000/9000 branch):
- **M.2_1: PCIe 5.0 x4, CPU-direct. FREE. This is the target slot.**
- M.2_2: PCIe 5.0 x4, CPU-direct. Occupied by Samsung 970 EVO Plus (Gen3 drive, links at
  8 GT/s x4).
- M.2_3: chipset, PCIe 4.0 x4 only, and it disables PCIEX16(G4). Do not use.
- M.2 WIFI: occupied.
- PCIEX16(G4) x4: free. PCIEX1: free.

Lane budget (7800X3D, 24 CPU 5.0 lanes): 16 for the two GPUs (x8/x8) + 4 for M.2_1 + 4
for M.2_2. Both GPUs at x8 do not starve M.2_1, so a Gen5 drive there gets full 5.0 x4.

Important: with **one** 3090 and the second slot empty, that card runs **x16** (PCIe 4.0
for the 3090), about 22 GB/s host-to-VRAM. With both cards, each is x8 (~14 GB/s). The
single-GPU PoC is the faster configuration for H2D.

### Existing storage (pve)
- nvme0n1 (Samsung 970 EVO Plus 1 TB, Gen3 x4): pve VG, thin pool 810 GB (76% used),
  pve-root 94 GB (57 GB free).
- SATA Crucial MX500 500 GB (winstore VG): ~93% used, no space.
- SATA Patriot P210 512 GB (satassd VG): ~89 GB free, slow (~550 MB/s).

### VMs
- 105 workspace (running, 48 GB RAM)
- 112 ai (running, 56 GB RAM) <- holds both 3090s
- 106, 113 windows desktops (stopped)

RAM to free for the PoC: the box has 116 GiB, of which ~102 is committed to VMs. A usable
~96 GB for the model means stopping or shrinking the other VMs.

---

## 4. Model facts and quantities

DeepSeek V4.1 Flash 1017 (numbers from the research in chat.md):
- 763B total parameters, ~16B active per decode token.
- Native FP4 KV: **890 bytes/token**. At 256K context: 890 x 262144 = **233 MB**. Trivial.
  KV is not the problem for this model.
- MoE: 384 experts per layer, ~6-8 routed per token, ~60 layers. <5% of experts are
  repeatedly activated per request (arXiv 2401.14361), which is what makes offload viable.
- Q4 (~4 bpw) on disk: backbone ~276 GB (552B backbone x 0.5 bytes), Engram ~110.6 GB
  (shared across builds), total ~386 GB.
- IQ2_XXS pack (~2 bpw): 138 GB backbone + 110.6 GB Engram = ~249 GB. Chat found IQ2_XXS
  quality-matched to base on AIME25 / GPQA / LCB.

### The one number that drives everything

Routed expert bytes read per decoded token:
- 2 bpw (IQ2_XXS): ~2 GB/token.
- **Q4 (4 bpw): ~4 GB/token.**

Decode is bandwidth-bound on this number. GPU compute is not the wall (3090 HBM = 936
GB/s). The wall is moving 4 GB into VRAM per token.

---

## 5. Physics and formulas

Bandwidth of each tier (this box):

| Tier | Bandwidth | Note |
|---|---|---|
| 9100 Pro SSD (Gen5 x4) | ~12.5 GB/s usable seq; ~7 GB/s random 4K | spec 14.7 seq, real lower |
| Gen4 x4 SSD (for comparison) | ~6.5-7 GB/s | |
| PCIe 4.0 x16 H2D (single 3090) | ~22 GB/s | |
| PCIe 4.0 x8 H2D (two 3090s) | ~14 GB/s | |
| 3090 HBM | 936 GB/s | |
| DDR5 RAM (CPU-side) | ~45-50 GB/s | but GPU transfer is PCIe-bound |

Decode ceiling = tier_bandwidth / bytes_per_token.

Prefill: a chunk above ~500 tokens statistically touches essentially all 384 experts per
layer, so it streams the whole routed pool once per chunk:
prefill_tok_s ~= SSD_bandwidth x chunk_size / pool_bytes.

---

## 6. Results: decode, prefill, concurrency (Q4, 256K, one 3090)

Assumptions: 96 GB RAM for the model, ~11 GB expert cache in VRAM, single 3090 in x16,
9100 Pro SSD.

### Ceilings

| Source of the 4 GB/token | Bandwidth | Decode ceiling |
|---|---|---|
| SSD (9100 Pro) | ~12.5 GB/s | **3.1 tok/s** |
| RAM over PCIe 4.0 x16 | ~22 GB/s | **5.5 tok/s** |
| VRAM hot reuse | 936 GB/s | unbounded |

So even with the whole model in RAM, single-stream decode caps at ~5.5 tok/s. Beating that
needs the hottest experts resident in VRAM. The SSD decides only how bad the cold cases are.

### Decode (Q4, 256K, one 3090)

| | Concurrency 1 | Concurrency 2 | Concurrency 4 |
|---|---|---|---|
| Aggregate tok/s (same topic) | ~6 | ~9 | ~13 |
| Per-stream tok/s | ~6 | ~4.5 | ~3.2 |
| Cold / topic switch (per stream) | ~3 | ~2 | ~1.5 |

Ranges: warm single stream 5-8; ceiling ~8-10 with excellent VRAM reuse; NVMe-bound floor
3.1. Concurrency lifts aggregate because batched tokens share expert reads (union grows
sublinearly); it helps a lot on the same topic, barely on mixed topics.

Reference: IQ1_S at ~1 bpw measured 26.4 tok/s decode on a 3090 with 126 GB RAM, but that
number came from 103 GB of pinned RAM holding the experts; with the RAM copies off it was
7.89 tok/s (llamaperf, maya-ds4 engine, DSpark). At Q4 (4 bpw) bytes double, so expect well
below the RAM-cached figure. Our ~5-8 tok/s Q4 estimate sits between the two.

### Prefill (Q4, one 3090)

Prefill streams the ~276 GB pool once per chunk at ~12.5 GB/s.

| Chunk | Single request | 2 concurrent (aggregate) | 4 concurrent (aggregate) |
|---|---|---|---|
| 8K tokens | ~250-300 tok/s | ~350-400 (each ~180) | ~400-450 (each ~100) |
| 16K tokens | ~400-600 tok/s | ~600-700 (each ~300) | ~700-750 (each ~180) |

Concurrency barely lifts aggregate prefill: the SSD is the shared serial resource, so it
mostly splits the same 12.5 GB/s between streams.

Cold 256K prompt: 256K at ~500 tok/s is **~8-11 minutes** of prefill. Incremental context
(build as you go) avoids most of it.

---

## 7. Results: is the Gen5 drive worth it

The SSD is slower than PCIe, so it is the binding tier on every cold read.

| | Gen4 x4 (~7 GB/s) | 9100 Pro Gen5 (~12.5 GB/s) |
|---|---|---|
| Cold decode | ~1.75 tok/s | ~3.1 tok/s |
| Prefill, 16K chunk | ~250-300 tok/s | ~400-600 tok/s |
| Warm decode | unchanged | unchanged |

~1.8x on cold decode and prefill for EUR 249. Best EUR 249 short of more RAM or a second
card. Does nothing once things are warm and cached.

RAM is the bigger lever and the board allows it: 4 DIMM slots, max 256 GB. Going to
~192-256 GB would let the ~276 GB Q4 pool almost fit in RAM, moving decode toward the 5.5
tok/s PCIe ceiling and killing most prefill re-streaming. Costs more than the drive, buys
much more.

---

## 8. Results: caching and "decode once, reuse" tricks

"Decode once at startup and reuse" only helps if it cuts bytes/token or raises cache
hits. Disk only helps store a bigger cache or read bytes faster, and disk is slower than
RAM. The tricks that work:

| Trick | Disk needed | Gain | Effort |
|---|---|---|---|
| KV prefix reload (prefill once, save KV, reload) | 233 MB at 256K | removes repeat prefill entirely | low, built into vLLM (prefix cache) |
| Expert reorder on disk by co-activation | 0 (relayout) | ~1.3-1.5x on misses (random->seq) | medium |
| Hot-set pin at startup (static placement) | 0 (list) | faster warmup only | low |
| Precomputed routing trace for prefetch | small | hides stalls, not bandwidth | medium |
| Q2 tail / Q4 hot (mixed precision by heat) | ~model size | ~1.5x decode | high |
| Dequantize once + cache wider weights | 2x model | **0.5x (worse)** | none |

Details:
- **KV prefix reload.** Prefill the stable 256K once, dump KV (~233 MB), reload on startup
  in ~20 ms. Standard prefix caching. Only pays if the long context repeats.
- **Expert reorder.** Profile co-activation offline, write co-firing experts contiguously.
  Turns random 4-8 KiB reads into larger reads, ~7 -> ~12.5 GB/s, ~1.3-1.5x on the miss
  path, zero quality cost.
- **Q2 tail.** Hot experts Q4, cold long tail Q2. If ~70% of reads are tail and halve,
  4 GB/token -> ~2.6 GB/token, ~1.5x decode, quality cost confined to rarely-read experts.
- **Do not** dequantize Q4 to FP16/BF16 and cache it: doubles bytes, SSD-bound, 2x slower.
  Dequantization is not the wall; bandwidth is.
- **Biggest lever: the quant itself.** Q4 = 4 GB/token, IQ2_XXS = 2 GB/token. 2x decode for
  free, same hardware and disk, quality-matched per chat. If PoC goal is speed, this beats
  every caching trick and is a config, not engineering.

---

## 9. Prior analysis preserved from chat.md (background)

These earlier threads shaped the design and must not be re-litigated:

### MFlashKV (MiniMax)
Needs Linux x86-64 with Hopper-or-newer (SM90) because a GPU warp drives NVMe over DOCA
GPUNetIO / RoCEv2 RDMA. RTX 3090 is Ampere SM86, below the minimum. Needs a ConnectX-6/7
RoCEv2 NIC and a raw, filesystem-less dedicated NVMe (kernel module takes the whole
controller). Offloads KV, not weights, so it never solves a 763B weights problem. Not a
route for this box. A 3090 port is plausible (kernels are plain warp-level CUDA, Makefile
takes ARCH=sm_86, DOCA has an Ampere MCST / CPU-proxy path) but pointless for Qwen-class
models with tiny KV, and the real work (MSA2-style 2-layer-ahead block prediction inside a
serving engine) is unbuilt.

### JetBrains kvq two-tier KV (llama.cpp fork)
Best consumer-hardware answer found. Tier 1 is the complete cache in VRAM at 1.5-2 bits
(K2V1 codes, ~3.1 KiB/token); tier 2 is exact q8 in pinned host RAM. Miss degrades quality
slightly instead of stalling, and decode is faster because it reads fewer bytes. 500K
context in 15.5 GiB VRAM + ~13 GiB RAM; 75.7 tok/s at 384K on a 4090; 97.8% top-1
agreement. Supports Qwen3.8-27B, Inkling-2-Mini, SenseNova-Loop, not qwen4_moe. Key
insight for us: a RAM tier carries full speed; an SSD tier does not. For this model KV is
233 MB at 256K, so KV tiering is a non-issue. The technique matters if we ever tier the
indexer, not the main KV.

### vLLM + io_uring SSD KV tier (earlier design, shelved for this model)
Bounded per-token reads (QSA selects fixed blocks), prediction via MTP drafts, io_uring
into pinned memory. Shelved because for DeepSeek V4.1 KV is FP4 and tiny; the fight is
expert weights, not KV.

### QSA research (applies if we ever use Qwen4)
10 of 40 layers full attention; indexer scores 4-token blocks and selects 512 blocks
(2048 tokens) per query per sparse layer; indexer pooled keys ~0.6 KiB/token FP8 are read
fully every step and must stay in VRAM (at 1M context the scan is 336 MB/token). Main KV
is ~20 KiB/token and is the tierable part. Mean-pooled keys under-rank single decisive
tokens (arXiv:2611.21917), so keep selection exact, values approximate.

### GDS / PCIe switch analysis (not applicable to this box, preserved)
The chat's 4x Gen5 behind a PEX88096-class switch + GPUDirect Storage idea (miss path
~7 -> ~25 GB/s, required hit rate 88% -> 59%) does not apply here: this is one box, one
GPU, one direct M.2. Also the 3090's BAR1 is ~256 MB, which caps GDS into VRAM. Every miss
bounces through host RAM, which is fine because RAM is large and PCIe x16 is 22 GB/s.

Measured anchors (llamaperf / GitHub, verified 2026-12-09; these replace the earlier
"26.45 IQ2_XS" note, which was mis-attributed):
- **The 26.4 tok/s 3090 report is IQ1_S, not IQ2_XS, and its speed came from RAM, not the
  drive.** Setup: maya-ds4 engine, Maya-XS IQ1_S (116.84 GB model + 161.28 GB Engram), DSpark
  on, 262K ctx, **experts copied into 103 GB of pinned RAM** on a 126 GB DDR5 host, 99781-token
  fill with a 2700-4000 token answer, decode over whole wall time. **With the RAM copies off,
  decode drops to 7.89 tok/s.** The report does not state drive speed.
- 2x 3080 20 GB, 128 GB DDR4, Strata-X: ~17 median, ~28 warm decode, ~300 cold prefill.
- 12 GB GPU + 46-64 GB RAM, Strata 0.2.4, 240-275 GB NVMe: 4-11 tok/s.

### The closest published work to this PoC (sybil-solutions/dsv41-flash-offload)

This is a full vLLM build of exactly the expert-tier idea, already done and measured on one
RTX 3090. Read it before building anything.
- Stack: vLLM 0.13 (lazymio backport with DeepSeek-V4.1 support) + Ampere sm_86 patches +
  the `vllm_exl3` plugin + exllamav3 kernels, plus a custom AVX2 CPU expert tier, a VRAM
  expert mirror cache, and staged-DMA prefill. MIT.
- Model: EXL3 3.0 bpw, ~200 GB of experts, 262,144 ctx.
- Host: EPYC 7443P (24 cores), **503 GiB DDR4**, one 3090 on PCIe 4.0 x16, **Samsung 990 PRO
  4 TB (Gen4, dm-crypt)** NVMe.
- **Drive is not the bottleneck there:** all 15,360 experts are pinned in host RAM (190.5
  GiB); "PCIe is the bottleneck: anything not resident in VRAM crosses at about 25 GB/s". The
  SSD only serves the Engram tables (mmap, ~50 random 4 KiB rows/token) and load.
- **Concurrency is measured (C1/C2/C4 aggregate decode, tok/s):** D141 default 19.3 / 24.0 /
  26.6; D135 19.8 / 23.0 / 25.6; D130 18.8 / 22.0 / 23.5; D107 (best decode) 21.34 / 26.27 /
  28.30. Prefill 690-790 tok/s from 8k to 261k at 16,384-token chunks. Prefix caching turns a
  cached 131k agent turn into 0.76 s to first token instead of 200.8 s.
- **Host requirement is 244 GiB minimum (256 GiB host)** because experts are pinned in RAM.
  **Our box has 116 GiB, so this build does not run as-is.** It is the reference for a vLLM
  expert tier and proof that vLLM supports the model, not a drop-in for us.

### People who ran DeepSeek V4.1 Flash on ONE ~24 GB GPU with the model on SSD (verified 2026-12-09)

This is the direct answer to "has anyone done one GPU + SSD". Yes. All at ~2-bit, not Q4.

| Setup | Engine | Quant / size | Decode | Prefill | Source |
|---|---|---|---|---|---|
| **RTX 3090 24 GB + 64 GB RAM, SSD** | Magnitude | 2-bit 249 GB | **9.4 tok/s** (was 5 before tuning) | | Tom Greenwald launch post |
| RTX 4090 24 GB + 64 GB RAM (capped), SSD | Strata | 2.25 bpw 274 GB | **15.0** (27.9 with more RAM) | | gitseonjeap |
| RTX 5070 12 GB + 64 GB RAM + 3.6 GB/s NVMe | Strata | 2.00 bpw 257 GB | ~4.7 | ~121 @4K | Strata README / microaione |
| RTX 3060 12 GB + 46 GB RAM | Strata | 2.00 bpw | 8-10 | 149 @8K | Strata README |
| RTX 5090 32 GB + 64 GB RAM + Gen5 SSD | Magnitude | 2-bit 249 GB | 10 | 183 | Magnitude benchmarks |
| RTX 5090 32 GB + 128 GB RAM + Gen4 SSD | Magnitude | 2-bit 249 GB | 17 | 351 | Magnitude benchmarks |
| RTX 5060 8 GB + 31 GB RAM + Gen5, 510 GB model | custom | FP8/FP4 510 GB | 1.6 disk-only / 2.4 with 16 GB cache | | helgard |
| 8 GB + 48 GB RAM, 129 GB | llama.cpp family | 2-bit | 3 short / 1.8 @2K | | nobukofu |

Drive-bandwidth ceiling (microaione, 2-bit ~2.04 GB/token, decode tok/s):

| cache hit | SATA 0.5 GB/s | NVMe 3.6 GB/s | PCIe4 ~7 GB/s | PCIe5 ~12 GB/s |
|---|---|---|---|---|
| 42% | 0.4 | 3.0 | 5.9 | 10.1 |
| 60% | 0.6 | 4.4 | 8.6 | 14.7 |
| 75% | 1.0 | 7.1 | 13.7 | 23.5 |

Conclusions that change the plan:
- **Gen5 is worth it and roughly doubles PCIe4 and triples a 3.6 GB/s drive** in the
  SSD-bound regime, but "CPU compute and memory bandwidth would then become the limit".
- **More RAM beats a faster SSD.** Magnitude: 5090 + 128 GB RAM + Gen4 = 17 tok/s vs
  5090 + 64 GB RAM + Gen5 = 10 tok/s. RAM capacity is the bigger lever.
- **Everyone runs 2-bit, not Q4.** A 500 GB Q4 file streams twice the bytes of the 249 GB
  2-bit one, which is why Q4 on SSD lands "well under a token per second" (Magnitude).
  Q4 + SSD streaming is the wrong combination; 2-bit is what people actually run.
- **Concurrency is unsolved for this model at low RAM.** Strata's `strata-dsv41` engine was
  reported (engine 0.2.5, 2026-11-01) to support **no parallel requests** on the DeepSeek
  path. The only C1/C2/C4 numbers are sybil's vLLM build, which needs 256 GiB RAM. So the
  user's hard concurrency requirement is the binding constraint, not RAM or the drive.


---

## 10. Engine decision: Strata (primary), vLLM (fallback)

**Decision (revised 2026-12-09 after reading Strata's docs): build on Strata, not
vLLM.** The earlier vLLM call was made not knowing that Strata (a) supports DeepSeek
V4.1-Flash and (b) already implements the SSD expert tier we were going to build. That is
the entire hard part of the PoC, already written and measured.

### What Strata is

- Original **Strata** (Niko1221/Strata, MIT) is a C++/CUDA/HIP/SYCL/Metal engine **built
  on parts of llama.cpp / ggml** (ggml in `engine/third_party/ggml`), plus a Python server
  (`serve/`) exposing OpenAI- and Anthropic-compatible APIs. Releases: `strata launch`,
  `strata setup`, engine ~0.1.x, app 0.2.x.
- **RustingStrata** (RustingStudio) is a separate pure-Rust reimplementation of the same
  idea, GGUF/ggml-types-compatible, kernels via NVRTC/cudarc, also Vulkan/HIP. It
  benchmarks itself against llama.cpp and against original Strata, and also runs
  `deepseek41`. Not the base under discussion, but worth knowing it exists and is faster
  in its own benches.

### What Strata already does (this is why it wins)

Strata's published design for exactly this problem:
- **Dynamic expert paging with an adaptive cache.** GPU keeps the most-used experts in a
  VRAM expert cache (adapts to the conversation); CPU computes the experts that are not on
  the GPU in place (AVX-512/AVX2, ggml i-quant kernels) at the same time as the GPU works.
- **SSD expert streaming for models bigger than RAM.** Release 0.2.4 note: for DeepSeek
  V4.1-Flash it "keeps the experts it uses most in RAM and streams the rest from your
  SSD", on a 12 GB card with 46-64 GB RAM. DeepSeek's 15,360 experts x 18.8 MB = 288.8 GB
  cannot fit in 64 GB RAM, so the SSD path is genuinely in use for this model.
- **Layer-major prefill / streaming.** Next layer's experts stream to the GPU over PCIe
  while the current layer's attention runs; long texts read in up to 8192-token pieces at
  >1000 tok/s (32K prompts ~2x faster, ~0.47x drive reads, per their issue #3976).
- **MTP "guess then check"** draft (1.6-1.8x), and **prompt lookup** for repeated text.
- **Prefix reuse:** after the first message it keeps the conversation and reads only what
  is new, so follow-ups start in seconds (the KV-prefix-reload win, built in).
- **A server with `--parallel N`** plus OpenAI/Anthropic APIs (`strata connect`).
- A community fork (bodhi37/strata) already adds **custom NVMe offloading** to run on 32 GB
  RAM + 12 GB VRAM + an SSD, which is literally our idea, already in the Strata ecosystem.

Measured on real cards (verified 2026-12-09): 26.4 tok/s decode on a 3090 with 126 GB RAM
(IQ1_S, maya-ds4, DSpark, 262K), but that was a 103 GB pinned-RAM expert cache; with RAM
off it is 7.89 tok/s. 4-11 tok/s on 12 GB cards. RAM expert store ~2x faster than mmap
(4.3-4.9 vs 1.8-2.2 tok/s on a 64 GB / RTX 5070 PC). For concurrency, see sybil-solutions
above: C1/C2/C4 = 19.3/24.0/26.6 tok/s on one 3090, all experts in 190 GiB RAM.

### Why that changes the decision

Projected vLLM path: confirm `deepseek41` support (unverified, possible blocker), then
**build** an SSD expert tier from scratch (io_uring into pinned RAM, async H2D, adaptive
VRAM cache, prefetch). Months.

Projected Strata path: the model already runs, the SSD tier already works, prefix reuse
and MTP already work. You tune, measure, and contribute improvements to a project that is
open to PRs (CONTRIBUTING.md, MIT, area-prefixed titles).

### The one thing vLLM still does better, and the gate

**Continuous batching.** vLLM's scheduler (PagedAttention, preemption, KV-aware batching)
is materially better than llama.cpp-family `--parallel` slots. Strata's `--parallel N`
gives parallel sequences but is not a vLLM-class batching scheduler, and with a model
streamed from SSD, concurrent requests multiply expert pressure and per-stream tok/s
collapses (see section 6). That is the only reason to prefer vLLM, and it is real.

So the gate is a measurement, not an opinion:
- **Measure Strata `--parallel 1 / 2 / 4` first.** If aggregate throughput is acceptable,
  Strata is the answer and the PoC is done faster.
- **Only if Strata's concurrency is clearly inadequate AND vLLM supports `deepseek41`** is
  the vLLM build (SSD tier from scratch) justified. Then Strata is the design reference to
  port, not a dead end.

Alternatives ranked for this PoC:
- **Strata:** primary. Model + SSD expert tier + prefix reuse + MTP + `--parallel` already
  exist; built on llama.cpp/ggml (familiar C++/ggml to extend).
- **vLLM:** fallback only if continuous-batching concurrency is the dominant requirement
  and Strata's `--parallel` disappoints. Then you own the SSD-tier build.
- **llama.cpp upstream:** the base Strata derives from; `--n-cpu-moe` + mmap page cache.
  Baseline, not a PoC base.
- **kvq (JetBrains fork):** KV-tiering reference, wrong model family.
- **MFlashKV:** ruled out (Hopper / RDMA / raw NVMe).

Practical note: Strata's DeepSeek engine is the newer, less-headline path (README's public
families are still Qwen3.8-Flash-Next and Qwen3.6-35B-A3B; DeepSeek came in 0.2.4
terminal, engine `strata-dsv41`). Expect rough edges there specifically.

---

## 11. Implementation plan

Phase 0. Baseline on Strata (no code).
- Install Strata terminal, run the IQ2_XXS pack (or Q4 if it fits) through the `strata-dsv41`
  engine on the box, one 3090.
- Measure decode and prefill at `--parallel 1 / 2 / 4`. This is the number to beat and the
  concurrency gate (section 10).
- Run `fio` random 4-8 KiB read and sequential read on the 9100 Pro in M.2_1 to get the
  real bandwidth, not the spec.

Phase 1. Decide from the Phase 0 numbers.
- If Strata `--parallel` aggregate is acceptable: stay on Strata, skip to tuning.
- If concurrency is inadequate: check whether vLLM supports `deepseek41` at all. If it does
  not, that is the answer (stay on Strata or improve its scheduler). If it does, the vLLM
  build below is justified, with Strata as the design reference.

Phase 2 (only if vLLM path). SSD expert tier from scratch.
- Port Strata's approach: io_uring into pinned RAM, async H2D, adaptive/LRU VRAM expert
  cache, layer-ahead streaming, miss fetch from disk. Behind `--ssd-expert-tier`.
- Measure. Compare against Strata Phase 0.

Phase 3 (either engine). Prediction and layout.
- Routing-trace / MTP prefetch.
- Expert reorder by co-activation.
- Optionally the Q2-tail layout.

Phase 4 (either engine). KV prefix persistence.
- Strata does prefix reuse already; for vLLM this is its prefix cache / KVConnector.

Decision gate after Phase 0: if Strata's warm decode and `--parallel` meet the target,
stop there. Most of the engineering below is only worth it if concurrency is the hard
requirement and Strata fails it.

---

## 12. Open questions and risks

Unverified, must be checked before or during build:
- **Strata `strata-dsv41` on a single 3090 at Q4 + 256K, and `--parallel` concurrency.**
  The engine exists and runs DeepSeek V4.1-Flash, but **(a) Q4 (vs the IQ2 packs it ships),
  (b) the exact `--parallel` behaviour, and (c) it was reported to support no parallel
  requests on the DeepSeek path (0.2.5)** are unmeasured here. This is the Phase 0 gate, and
  the concurrency point is the one most likely to fail the user's requirement.
- **Does vLLM support "DeepSeek V4.1 Flash 1017" at all?** Only matters if we take the
  vLLM fallback. Architecture support in vLLM is unconfirmed.
- **Q4 at 256K inside 24 GB during 16K+ prefill chunks.** Activations at large chunks on a
  763B MoE in 24 GB is tight. May need smaller chunks (costs prefill speed).
- **IOMMU / passthrough of the M.2_1 NVMe to VM 112 (ai).** Not checked. Whole-controller
  passthrough gives true Gen5 numbers; an LVM volume adds overhead.
- **Physical clearance of M.2_1** under the 3090s. Check the board before/after purchase.
- **RAM freeing.** VMs currently hold ~102 GiB. Getting ~96 GB for the model means stopping
  or downsizing 105/112.
- **3090 BAR1 (~256 MB)** rules out GDS straight to VRAM; all misses bounce through RAM.
- **Real SSD bandwidth** in this slot is a spec number until `fio` runs.
- **Q4 availability.** A Q4 GGUF/AWQ of this exact model must exist; IQ2_XXS is confirmed,
  Q4 is assumed.

Known hard limits (not fixable by engineering):
- Single-stream decode at Q4 is ~5-8 tok/s; the physical ceiling with everything in RAM
  is 5.5 tok/s because of PCIe x16.
- Cold 256K prefill costs ~8-11 minutes.
- Q2 vs Q4 is a 2x decode difference; quality is the trade.

---

## 13. One-line summary

One 3090 + 96 GB RAM + a 9100 Pro at Q4, 256K: ~5-8 tok/s decode single stream (up to ~13
aggregate at four concurrent), ~400-600 tok/s prefill (cold 256K ~8-11 min). The SSD is
worth buying and is the binding tier on cold reads.

**Engine: Strata (built on llama.cpp/ggml), not vLLM.** Strata already runs DeepSeek
V4.1-Flash with the dynamic expert paging + SSD streaming + prefix reuse + MTP that the
vLLM plan would have had to build from scratch, and it has `--parallel N` for concurrency.
The PoC is therefore: prove it on Strata, measure `--parallel`, and only fall back to a
vLLM fork (which means writing the SSD expert tier yourself) if Strata's concurrency is
clearly inadequate. More RAM and a lower quant remain the two biggest speed levers, both
bigger than any caching trick.
