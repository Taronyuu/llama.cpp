# MoE Offloading and Streaming Inference Systems, 2023-2026

Survey for: DeepSeek V4.1 Flash (763B total, 16B active, ~250-350 GB quantized) on
AMD 7800X3D (Zen 4, AVX-512, no AMX, 8 cores), RTX 4060 Ti 16 GB (288 GB/s, PCIe 4.0 x8),
RTX 3090 24 GB (936 GB/s, PCIe 4.0 x16), 128 GB DDR5 (~90 GB/s), Samsung 9100 Pro Gen5
(~12-14 GB/s seq, ~6-9 GB/s random 3 MiB). Model does not fit in 40 GB VRAM + 128 GB RAM.

All numbers below are quoted from the cited primary source unless flagged.

## Table of systems

| System | Year | Hardware assumed | Core technique | Reported decode | Reported prefill | What our box breaks |
|---|---|---|---|---|---|---|
| [Mixtral-offloading](https://arxiv.org/abs/2312.17238) (Eliseev & Mazur) | 2023 | RTX 3090 24 GB, RTX 4090, Colab T4/3060/3080 | HQQ mixed quant (2-bit FFN, 4-bit attn), per-expert offload, LRU expert cache, speculative prefetch via next-layer gating | ~1 tok/s on RTX 3090 (no prefetch); 2-3 tok/s on T4/3060/3080; ~30 tok/s on RTX 4090 with prefetch (flag: approximate, from paper text/README, not re-verified) | not reported separately | Prefill is the weak point; their prefetch is single-step gating, weaker than MTP-based lookahead we have |
| [Fiddler](https://arxiv.org/abs/2402.07033) (Kamahori et al., ICLR'25) | 2024 | 1x 24 GB GPU + CPU RAM | Decides per-expert whether to send activations to CPU or move weights to GPU; CPU expert compute avoids PCIe transfer | >3 tok/s uncompressed Mixtral 8x7B on one 24 GB GPU | long-prefill speedups reported (ICLR'25 version) | Repo notes CPU expert path is slow without AVX-512; we have AVX-512 but only 8 cores |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) (Xue et al.) | 2024, v3 2025 | Personal machine, single GPU <24 GB, host RAM, SSD | Activation-aware expert cache (pEAM trace), one-shot prefetch of predicted experts, SSD tier | 3.1-16.7x per-token latency vs vLLM/Ollama/DeepSpeed/BrainStorm (relative, not absolute tok/s) | not separately reported | Relative numbers only; assumes one GPU, no heterogeneous split |
| [PowerInfer](https://arxiv.org/abs/2312.12456) (SOSP'24) | 2023 | RTX 3090/4090 + CPU | Hot/cold neuron split: hot neurons preloaded on GPU, cold neurons computed on CPU; adaptive predictor | up to 11.69x over llama.cpp; OPT-30B at 82% of A100 rate on RTX 4090 | not reported | Neuron-level (not expert-level) sparsity; dense-ish models; our MoE has expert-level locality |
| [PowerInfer-2](https://arxiv.org/abs/2406.06282) | 2024 | Smartphone (Xiaomi-class) | Neuron-cluster decomposition, sparse-activated CPU compute, DRAM-bounded | 11.68 tok/s TurboSparse-Mixtral-47B on a phone | not reported | Phone-class; useful only as evidence sparse CPU compute works |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) (Tsinghua/kvcache.ai, SOSP'25) | 2024-2026 | Xeon Sapphire Rapids (AMX) or AMD Zen4 (AVX-512) + 1x 24 GB GPU + 382 GB-1 TB DRAM | Experts in DRAM, attention/KV/shared on GPU; kt-kernel AMX or AVX512/AVX2 variants; selective expert activation | 8.73-13.69 tok/s decode (Xeon 6454S 32c, 4090); 14-17.4 tok/s (EPYC 9654/5090, KTransformers 0.2.4) | 54-286 tok/s prefill (up to 286 with AMX kernel + 6-expert selection); 105-112 tok/s on AVX512-only config | Their headline numbers assume AMX or 32-64 cores; we have 8 cores and no AMX, so expect the low end of their range |
| [FlexGen](https://arxiv.org/abs/2303.06865) | 2023 | 1 GPU + CPU + disk | Zigzag offload schedule, throughput-oriented large batches | ~1 tok/s class for OPT-175B at huge batch (throughput regime) | batch-optimized | Optimized for throughput with big batches; our goal is single-stream latency |
| [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) | 2022 | Multi-GPU cluster | Expert + tensor parallelism, PR-MoE pruning | up to 3.7x vs baseline (flag: from memory, not re-verified) | not reported | Multi-GPU oriented; no CPU/SSD offload story |
| [FastMoE](https://arxiv.org/abs/2103.13966) | 2021 | Multi-GPU | Expert/data/tensor parallelism for PyTorch MoE | not reported | not reported | Pre-offloading era; baseline only |
| [Tutel](https://arxiv.org/abs/2206.03382) (MLSys'23) | 2022 | Multi-GPU | Adaptive expert/data/tensor/pipeline parallelism, hierarchical all-to-all | not reported | not reported | Cluster system; relevant only for the two-GPU split idea |
| [HetuMoE](https://arxiv.org/abs/2203.14685) | 2022 | Commodity GPU cluster | Trillion-scale MoE training, hierarchical all-to-all | 15%+ speedup over prior (training) | n/a | Training system, not inference |
| [Fiddler-adjacent: Efficient CPU-GPU Collaborative Inference](https://arxiv.org/abs/2512.16473) | 2025 | Threadripper 7960X + RTX 4090 | Compute experts on CPU instead of transferring weights when CPU is faster | two CPU cores beat GPU offload for Mixtral 8x7B | not reported | Confirms our 8-core Zen 4 can do useful CPU expert compute |
| [FineMoE / fMoE](https://arxiv.org/abs/2502.05370) | 2025 | 6-GPU testbed, HF Transformers | Fine-grained expert selection patterns + prompt semantic hints guide prefetch/cache/offload | latency -47%, expert hit rate +39% vs SOTA | not reported | Multi-GPU testbed; single-box adaptation needed |
| [ProMoE](https://arxiv.org/abs/2410.22134) | 2024 | Edge GPU + host memory | Proactive caching: predict next experts from intermediate results, fetch off critical path | 2.07x avg (up to 5.02x) decode; 2.20x (up to 3.21x) prefill | same | Assumes reactive-miss baseline; directly applicable idea |
| [HOBBIT](https://arxiv.org/abs/2411.01433) | 2024 | Edge device | Mixed-precision expert cache: high-precision for hot experts, low-precision for cold; LHU eviction | significant speedups vs uniform-precision baselines (flag: exact numbers not extracted) | not reported | Edge focus; mixed-precision idea transfers |
| [ExpertFlow](https://arxiv.org/abs/2510.26730) | 2025 | Memory-constrained GPU | Adaptive prediction horizon from runtime stats (bandwidth, dims), hybrid pregating + intermediate-state prediction | stall time <0.1% of baseline | not reported | No absolute tok/s given; the adaptive-horizon idea is hardware-agnostic |
| [Speculating Experts](https://arxiv.org/abs/2603.19289) | 2026 | CPU-GPU MoE serving | Predict experts from internal representations, prefetch to overlap transfer with compute | up to 14% lower time per output token | not reported | Modest gain on their baseline; combine with our MTP head |
| [Pre-Attention Expert Prediction](https://arxiv.org/abs/2511.10676) | 2025 | MoE LLM serving | Predict experts before attention, prefetch during attention | not extracted | not extracted | Newer than most; unverified details |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) `-ot` + [moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) | 2024-2026 | Any GGUF box; experts on CPU via `-ot '.*exp.*=CPU'`, mmap, `--moe-cache-mib` GPU expert cache | Tensor-level offload, file-backed experts, optional GPU expert cache | DeepSeek-R1-671B Q4_K_M: 9.4 tok/s decode, 118 tok/s pp2048 (RTX 4090 + EPYC 9374F, 12-ch DDR5) | same | 12-channel DDR5 (~460 GB/s) vs our 2-channel ~90 GB/s: our RAM is the hard ceiling |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) `-fmoe` | 2025-2026 | Same as above, Zen4/AVX-512 tuned | Fused MoE kernels, `-mla 3` compressed KV | 15.8 tok/s decode, 295 tok/s pp2048 (RTX 4090, EPYC 9374F) | same | Same RAM-bandwidth ceiling; but proves 8-core-class Zen 4 works |
| [vLLM](https://vllm.ai/blog/2025-12-17-large-scale-serving) | 2025 | Multi-GPU (H200 x8+), `--cpu-offload-gb`, `--enable-expert-parallel` | Wide expert parallelism, EPLB load balancing | 2.2k tok/s DeepSeek on 8x H200 (serving) | same | Cluster scale; `--cpu-offload-gb` is coarse weight offload, not expert-aware |
| [SGLang](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx) | 2025 | Multi-GPU, DeepEP + DeepGEMM | Expert parallelism with `--moe-a2a-backend deepep`, EPLB | not extracted | not extracted | Requires ep_size = tp_size, multi-GPU; single-box use is degenerate |

## Notes on the key systems

### KTransformers: does it need AMX?

No, but AMX is where its headline numbers come from. The [tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md) says "Intel is currently the only CPU vendor that supports AMX-like instructions", and the 286 tok/s prefill figure is explicitly the "optimized AMX-based MoE kernel". But kt-kernel ships AVX512/AVX2 variants with runtime selection ([README](https://github.com/kvcache-ai/ktransformers/blob/main/README.md), [DeepWiki hardware page](https://deepwiki.com/kvcache-ai/ktransformers/7-hardware-acceleration)), and [issue #314](https://github.com/kvcache-ai/ktransformers/issues/314) reports an AMD EPYC 9654 (Zen 4, AVX-512, no AMX) hitting 14 tok/s decode at 1K context and 10 tok/s at 10K on one RTX 4090. v0.7.0 (Aug 2026) extended AVX512-without-AMX support to fine-tuning too. So our 7800X3D is supported; the question is whether 8 cores can feed the experts fast enough. The [Tinker AI Lab benchmark](https://tinker-ai.com/guides/epyc-ddr5-hybrid-cpu-gpu-ktransformers-ik-llama-cpp-deepseek-r1-671b-qwen3-235b-benchmark/) (verified 2026-11-04) is the best controlled comparison: on EPYC 9374F (32 Zen 4 cores, 12-ch DDR5 ~460 GB/s) + RTX 4090, mainline llama.cpp gets 9.4 tok/s, ik_llama.cpp `-fmoe` gets 15.8, KTransformers 0.2.4 on a 5090 gets 17.4. It also flags the traps we share: NUMA/SMT pinning, and that dual-socket or SMT-on setups lose 18-65%.

### Mixtral-offloading

The [paper](https://arxiv.org/abs/2312.17238) and [repo](https://github.com/dvmazur/mixtral-offloading) are the canonical reference for LRU expert cache + speculative prefetch (multiply hidden states by the next layer's router to predict experts one layer ahead). HQQ mixed quantization (2-bit FFN, 4-bit attention, group 16/64) is what makes 46.7B fit 24 GB + RAM. Their own numbers: 1.08-2-3 tok/s on 3090-class hardware without prefetch, and the repo's issue tracker discusses the prefetch/VRAM tradeoff. The [AdapMoE breakdown](https://dl.acm.org/doi/pdf/10.1145/3676536.3676741) measures gating 1.25x, prefetch 1.22x, cache 1.29x over baseline.

### MoE-Infinity

[paper](https://arxiv.org/abs/2401.14361), [repo](https://github.com/EfficientMoE/MoE-Infinity). Activation-aware caching (pEAM) plus one-shot prefetch, plus an SSD tier, targeting batch-1 personal machines. Reports 3.1-16.7x per-token latency over vLLM/Ollama/DeepSpeed/BrainStorm but no absolute tok/s in the abstract. The v3 (Mar 2025) version adds continuous batching and a serving engine.

### Fiddler

[paper](https://arxiv.org/abs/2402.07033), [repo](https://github.com/efeslab/fiddler). The interesting idea for us is not the cache but the placement decision: for small batches, sending activations to a CPU-resident expert beats moving weights. Their repo notes the CPU path is slow without AVX-512, which we have.

### CoAct

Unresolved. No paper named "CoAct" found in the MoE-offloading space. Closest candidates: the CoAct co-activation metric inside [FLAME-MoE](https://arxiv.org/abs/2505.20225), and [Efficient MoE with Speculative Decoding via Expert Coactivation](https://arxiv.org/abs/2609.22471) (2026, co-activation-aware expert transfer for speculative decoding). Flagged unverified.

## Gaps for our box

**(a) Two heterogeneous GPUs (3090 24 GB + 4060 Ti 16 GB).** Every offloading system above assumes one GPU. Nobody exploits a heterogeneous pair where one card is 3.25x faster per byte (936 vs 288 GB/s) and has 1.5x the VRAM. The natural split is not tensor parallelism (PCIe 4.0 x8 on the 4060 Ti is the weak link) but role split: 3090 holds attention/KV/shared experts and the hot expert cache; the 4060 Ti holds cold experts and/or serves as a prefill worker while the 3090 decodes. SGLang/vLLM EP machinery assumes homogeneous cards; KTransformers is single-GPU. This is the biggest unexploited axis.

**(b) Gen5 SSD (~12-14 GB/s seq).** MoE-Infinity has an SSD tier but nobody benchmarks it hard; every other system treats disk as far below RAM. At 12-14 GB/s the SSD is ~15% of RAM bandwidth, so a 16B-active model's per-token expert fetch (~0.3-0.6 GB at Q4) can stream from NVMe in ~30-50 ms if the prefetcher is right. A three-tier cache (VRAM / RAM / NVMe) with Gen5 as a real tier, not an afterthought, is unexplored. The 9100 Pro's ~6-9 GB/s random 3 MiB matters for scattered expert reads.

**(c) No AMX but AVX-512.** KTransformers' best numbers are AMX numbers; the AVX512 path is the fallback and nobody has published a careful 8-core Zen 4 (as opposed to 32-64 core EPYC) study. Our 8 cores at ~90 GB/s RAM give a decode ceiling of roughly 90/0.6 ≈ 100-150 tok/s if every active byte came from RAM, but CPU compute, not bandwidth, will bind first on 8 cores. The unexploited move: use the MTP/DSpark draft head to shift work from CPU expert compute to GPU-verified speculation, since draft verification is compute-cheap and the 3090 is idle-ish during CPU-bound decode.

**(d) MTP/DSpark draft head.** Speculating Experts (2603.19289) and the expert-coactivation + speculative decoding paper (2609.22471) both note that speculative decoding with MoE inflates expert transfers (more verified tokens = more experts touched). No system yet combines a built-in MTP head with an expert prefetcher: the draft head tells you the next 1-3 tokens, hence the next 1-3 expert sets, for free. That is a strictly better prefetch signal than Mixtral-offloading's one-layer gating or ProMoE's intermediate-state prediction, and it is unique to this model.

## Unverified / flagged

- Mixtral-offloading's ~30 tok/s on RTX 4090: from paper text and secondary sources, not re-measured here.
- DeepSpeed-MoE 3.7x and FastMoE numbers: from memory of the papers, not fetched.
- HOBBIT exact speedups: abstract only.
- CoAct: no paper found under that name; candidates listed above.
- KTransformers issue #314 numbers are user-reported on an EPYC 9654, not a lab benchmark.
- The Tinker AI Lab benchmark is a third-party verification page, not a peer-reviewed source.