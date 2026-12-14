# Heterogeneous multi-GPU expert parallelism for MoE inference on consumer hardware

Target: RTX 3090 24 GB (936 GB/s, PCIe 4.0 x16) + RTX 4060 Ti 16 GB (288 GB/s, PCIe 4.0 x8), AMD 7800X3D, no NVLink, no PCIe switch, 128 GB DDR5. Model: DeepSeek V4.1 Flash, 763B total / 16B active, 384 experts per layer, 6 routed per token.

Everything below is a web survey. Numbers marked **[computed]** are mine, derived from datasheet bandwidth and the model config; numbers marked **[measured]** come from a published run on some hardware that is probably not this one.

---

## 0. The framing that decides everything else

A 763B MoE at 4-bit is roughly 430 GB of weights ([oflight.co.jp](https://www.oflight.co.jp/en/columns/deepseek-v41-flash-requirements-vram-local-2026), [canirun.ai](https://canirun.ai/model/deepseek-v4.1-flash/)). Two consumer cards give 40 GB. So the question is not "EP or TP or PP", it is "where do 390 GB of experts live", and the answer is host RAM plus NVMe, with the 40 GB of VRAM acting as a cache for the hot experts and the KV cache.

That reframes the survey. The published evidence for large-MoE decode on consumer hardware is overwhelmingly about **weight streaming**, not about interconnect:

- KTransformers dashboard, 4x RTX 5090: DeepSeek-V4-Pro (49B active) at 5.6 tok/s, Qwen3.5-397B-A17B at 34.0 tok/s, Kimi-K2.6 at 29.1 tok/s ([lecompute.fr](https://lecompute.fr/en/runtimes/moe-batch-network/)).
- DeepSeek-V4-Flash (284B total, 13B active) on **2x RTX 5060 Ti 16 GB**, one Gen5 x8 and one Gen4 x4, **no CUDA P2P**: llama.cpp layer split, 5.804 tok/s generation, 92 tok/s prompt processing ([github.com/CostanzoPadovano/deepseek-v4-local](https://github.com/CostanzoPadovano/deepseek-v4-local)). That repo is the closest published analogue to this box: two unequal consumer cards, mixed PCIe widths, no P2P, expert payload streamed from NVMe through pinned host buffers.
- The same repo's own conclusion, worth quoting: "More free VRAM does not automatically make the model compute faster: routed expert reads, PCIe copies, per-token expert dispatch and sequential layer dependencies still dominate."

So: the 40 GB of VRAM is a cache-hit-rate question, not a parallelism question. Section 5 returns to it.

---

## 1. Does EP work at batch size 1, and what does the all-to-all cost?

**Yes it works, and at batch 1 it is cheap, because the volume is tiny and the latency is the only thing that matters.**

Volume. Per MoE layer, dispatch sends each token's hidden state once per chosen expert and combine brings the results back. For DeepSeek-V3 (7168 hidden, top-8, FP8 dispatch, BF16 combine) that is 8 x 7168 x 3 bytes = about 168 KiB per token per layer, roughly 10 MB for the whole traversal of 58 MoE layers ([lecompute.fr](https://lecompute.fr/en/runtimes/moe-batch-network/)). For our model: 6 experts x ~8 KB = ~48 KB per layer per direction, ~6 MB per full traversal **[computed]**. With 384 experts split over 2 GPUs and random routing, about half the copies stay local, so the cross-GPU share is roughly 24 KB per layer, 3 MB per token.

Latency. This is the part that matters at batch 1, and the published numbers are latency-dominated, not bandwidth-dominated. DeepEP's own low-latency kernels on 8x H800 measure dispatch at 77 us and combine at 114 us at EP8, rising to 192 us / 369 us at EP128 ([lecompute.fr](https://lecompute.fr/en/runtimes/moe-batch-network/), sourced to DeepEP v1 tables). At EP2 on a PCIe-only box, expect the same order of magnitude per collective: the transfer itself is a few microseconds, the launch, the barrier and the dependency wait are the rest. **[computed, unverified for this hardware]**

Per token, then, roughly 61 layers x 2 collectives x ~30 us = about 3.7 ms of pure all-to-all overhead, against a decode step of maybe 10 to 30 ms for 16B active params at 4-bit on a 3090 (8 GB of expert weights at 936 GB/s is 8.5 ms before attention and KV). So all-to-all is somewhere between 10% and 30% of the step. Not negligible, but not the bottleneck either.

The crossover argument is the strongest single result in this survey. Weight traffic amortises across the batch; all-to-all traffic does not, it is charged to each token outright. On an H800 the two curves cross at a batch of roughly 1000 (about 3000 if traffic stays intranode). Our PCIe link is slower than their intranode link, which pushes the crossover **down**, but it is still in the hundreds, far above batch 1. Below that, reading weights dominates so completely that all-to-all vanishes into the noise ([lecompute.fr](https://lecompute.fr/en/runtimes/moe-batch-network/)).

One caveat from the same source that cuts against buying bandwidth: UBEP measured communication occupying about half of decode wall-clock on DeepSeek-R1/V3.2 across 128 ranks, while the network hardware was only actually busy for a fifth of it. The rest is waiting on a dependency. More bandwidth fixes a fifth of the problem.

---

## 2. P2P / GPU Direct on consumer cards

NVIDIA blocks P2P on GeForce in the driver, not in the silicon. Tom's Hardware reported the confirmation in 2023 ([tomshardware.com](https://www.tomshardware.com/news/nvidia-confirms-geforce-cards-lack-p2p-support)). Two community forks now patch it out:

- [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules), driver 620.70.06, forces BAR1 P2P on GeForce. Requires Resizable BAR, a BAR1 aperture large enough to map usable VRAM, and **IOMMU in passthrough mode** (`amd_iommu=on iommu=pt`), otherwise DMA fails.
- [QuixiAI/open-gpu-kernel-modules](https://github.com/QuixiAI/open-gpu-kernel-modules), same idea, ported forward.

The measured result is the useful part. Sam McLeod ran Qwen 3.5 35b-a3b on **dual RTX 3090** with vLLM, tuned fused-MoE configs for the 3090, and got 90 to 197 tok/s with P2P enabled versus 35 to 65 tok/s with it disabled: a 10 to 30% gain depending on workload, with the note that MoE models benefit particularly because expert routing creates cross-GPU traffic in every layer ([smcleod.net](https://smcleod.net/2026/02/patching-nvidias-driver-and-vllm-to-enable-p2p-on-consumer-gpus/)). He also had to hack vLLM: `vllm/platforms/cuda.py` queries pynvml for P2P support and refuses consumer cards even after the driver patch, so he short-circuited the check to `return True`.

Fallback without P2P: every transfer stages through host RAM, at the PCIe link rate in each direction. Practically, PCIe 4.0 x16 gives about 25 to 28 GB/s and x8 about 12 to 14 GB/s, and a copy through host memory pays both directions, so the effective cost is worse than either number. On this box the 4060 Ti is on x8, which is the binding constraint.

**Two caveats for this specific pair.** First, the patch is tested on same-model pairs (3090+3090, 4090+4090); a 3090 + 4060 Ti pair across a consumer motherboard chipset is unverified, and the two cards are not on symmetric links. Second, the patch needs IOMMU passthrough, which is a boot-flag change on an AMD board and may or may not be acceptable here.

---

## 3. What the literature assumes

| System | Hardware assumed | What it assumes about the link |
|---|---|---|
| DeepSpeed-MoE ([arxiv 2201.05596](https://arxiv.org/abs/2201.05596)) | 128x A100, Azure NDm A100 v4 | NVLink + InfiniBand; EP plus DP, no heterogeneous case |
| Tutel ([blog](https://www.microsoft.com/en-us/research/blog/tutel-an-efficient-mixture-of-experts-implementation-for-large-dnn-model-training/), [github](https://github.com/microsoft/tutel)) | 8x A100 per node | Optimised for NDm A100 v4; 8.49x on 8 GPUs, 2.75x on 2. Explicitly claims no-penalty switching of parallelism at runtime, which is the closest thing to a heterogeneous story in the MoE literature |
| FasterMoE ([PPoPP'22](https://doi.org/10.1145/3503221.3508418), [repo](https://github.com/thu-pacman/FasterMoE)) | Training cluster | Hierarchical all-to-all that splits communication and computation into groups and reschedules them; Dynamic Shadowing replicates hot experts by access pattern. Training, not decode |
| Megatron-Core MoE ([docs](https://docs.nvidia.com/megatron/moe)) | 8 GPUs per node | Explicit guideline: "Keep EP and TP Communication Within NVLink Domain", and "when scaling beyond one node, prefer PP over expanding TP/EP". For very large MoE it concedes EP may exceed NVLink bandwidth |
| SGLang EP ([docs](https://docs.sglang.io/docs/advanced_features/expert_parallelism)) | H100/H200, 8 or 96 GPUs | Backends are DeepEP, mooncake, NIXL, pplx, flashinfer. Every one of them assumes NVLink or RDMA. The `none` backend (all-reduce/all-gather dispatch) is the only one that works for hybrid EP+TP, and it is what a PCIe box would use |
| vLLM EP + EPLB ([docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)) | 8x H100 class | `--enable-eplb`, redundant experts, tuning interval. No heterogeneous support: mixing GPU models in one TP/PP group is an open request ([issue 13760](https://github.com/vllm-project/vllm/issues/13760), [issue 27239](https://github.com/vllm-project/vllm/issues/27239), [forum](https://discuss.vllm.ai/t/mixed-gpu-support/2506)) |
| MegaScale-Infer ([arxiv 2504.02263](https://arxiv.org/html/2504.02263v4)) | Multi-node | Splits the batch into micro-batches for a ping-pong pipeline between attention nodes and expert nodes. Hides the idle GPU, does not speed up one stream |

**Nobody addresses a fast+slow consumer pair head-on.** The closest things:

- **Aurora** ([arxiv 2410.17043](https://arxiv.org/html/2410.17043), [ToN 2025](https://doi.org/10.1109/ton.2025.3645806)) is the one paper that treats heterogeneity as a first-class problem. It optimises expert deployment plus all-to-all ordering jointly, proves optimality in three of four settings, and reports up to 2.38x on homogeneous and **3.54x on heterogeneous** clusters. Its Theorem 5.1 states that in a heterogeneous cluster the optimal assignment is to sort experts (by popularity, presumably) and assign them in that order across GPUs of differing capability. I did not read the theorem's exact statement, only the search-result summary, so treat the details as unverified.
- **Helix** ([arxiv 2406.01566](https://arxiv.org/pdf/2406.01566v2.pdf)) uses max-flow / MILP for heterogeneous GPUs and networks. General LLM, not MoE-specific.
- **HetRoute** ([arxiv 2608.00577](https://arxiv.org/abs/2608.00577)) is a cost model over cross-server transmission, GPU-CPU offloading, queueing and quantization penalty. Edge-oriented.
- **Soulmate-Halo/heterogeneous-gpu-pd-lab** ([heatdrop.ai](https://heatdrop.ai/repo/Soulmate-Halo/heterogeneous-gpu-pd-lab)) is the most concrete: a fast small-VRAM card (RTX 3080, RTX 6000D) plus a large-memory slow host (DGX Spark, M3 Ultra). Hot experts and the dense main path on the fast card, cold experts on the big-memory side, prefill/decode separated. That is exactly the topology of this box, and it is a hobby lab, not a paper.
- **EXO** ([blog.exolabs.net](https://blog.exolabs.net/nvidia-dgx-spark/), [PR 2229](https://github.com/exo-explore/exo/pull/2229)) does bandwidth-aware layer placement and token-relay decode across heterogeneous devices, reporting 10 to 40% TPS gains.

---

## 4. Load balancing across unequal GPUs

Published schemes, in order of how much they transfer to a 2-GPU box:

1. **Redundant (hot) expert replication.** DeepSeek's EPLB duplicates heavy-loaded experts and heuristically packs the copies to equalise load; vLLM exposes it as `--enable-eplb` with `num_redundant_experts` ([deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB), [vLLM docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)). Reported 1.49x on EP and 2.54x on throughput at scale. A side benefit is that adding 32 redundant experts to 256 frees the parallelism degree from powers of two, allowing 12 or 72 ranks. On 2 GPUs this is the single most useful idea available.
2. **Proportional placement by frequency.** Place hot experts on the GPU with more capacity and more bandwidth, and spread a hot expert's replicas across devices so one straggler does not become the barrier. NVIDIA's EP load balancer blog says exactly this ([developer.nvidia.com](https://developer.nvidia.com/blog/scaling-large-moe-models-with-wide-expert-parallelism-on-nvl72-rack-scale-systems)).
3. **Capacity factors.** A cap on tokens an expert accepts relative to its nominal share. Low cap means overflow or dropping, high cap means padding and wasted work. For inference, measure real routing skew and use the smallest safe cap.
4. **Bandwidth-proportional assignment.** Aurora's Theorem 5.1: sort experts and assign across GPUs of differing capability.
5. **The caveat that matters most.** Profiling assumes the past predicts the present. ReLibra measured the overlap between the busiest experts of consecutive micro-batches across models from 30B to 235B and found the intersection rate is low enough that static replication churns ([lecompute.fr](https://lecompute.fr/en/runtimes/moe-batch-network/)). UltraEP measured busiest-rank-over-mean load ratios of 1.30 to 4.01 at EP64 and brought them to 1.01. At the individual expert level, Qwen3-235B spreads 10 to 20x.

For a 2-GPU heterogeneous pair, the practical scheme is: 384 experts, weighted by measured frequency, split so that the *expected per-GPU load* is equal, not the expert count, and put the replicas of the top experts on the 3090. The 4060 Ti's x8 link is the straggler, so give it fewer and colder experts.

---

## 5. Is 2-GPU EP worth it versus one GPU?

**For decode latency: probably not much. For cache hit rate: yes, decisively.**

Latency. Splitting experts across two GPUs does not make one token faster, because the token still visits 6 experts and still crosses the interconnect twice per layer. It only helps if the two GPUs' aggregate bandwidth beats one GPU's bandwidth for the same bytes, and here it does not: 936 + 288 = 1224 GB/s of HBM, but the bytes have to be *placed*, and the placement link is 12 to 28 GB/s. The 3090 alone at 936 GB/s reads a 16B-active 4-bit expert payload in about 8.5 ms; adding a 288 GB/s card behind an x8 link adds capacity, not throughput. The measured evidence agrees: the dual-5060-Ti build above gets 5.8 tok/s on a 284B model, and the dual-3090 vLLM P2P result is a 10 to 30% gain from *removing the staging hop*, not from having two cards.

Cache hit rate. This is where the second card pays. 40 GB of VRAM against 24 GB is a 67% increase in the expert cache, and the whole game is whether the 6 experts a token needs are already resident. With 384 experts per layer and 6 draws per token, a cold expert costs a PCIe or NVMe round trip; a resident one costs nothing. Every GB of VRAM spent on resident hot experts is a GB not spent on the host-RAM path.

Measured 2-consumer-GPU results for a large MoE, all of them the same shape:

- 2x RTX 5060 Ti 16 GB, DeepSeek-V4-Flash 284B, layer split, no P2P: 5.804 tok/s generation, 92.163 tok/s prompt ([repo](https://github.com/CostanzoPadovano/deepseek-v4-local)).
- 2x RTX 3090 with NVLink, DeepSeek-R1 671B Q4_K_M: reddit r/LocalLLaMA, [thread](https://www.reddit.com/r/LocalLLaMA/comments/1iutern/running_deepseek_r1_671b_q4_k_m_with_a_dual_rtx/). Numbers not extracted from the thread, flagged as unread.
- 2x RTX 3090, Qwen3.5 35b-a3b, vLLM: 90 to 197 tok/s with P2P, 35 to 65 without ([smcleod.net](https://smcleod.net/2026/02/patching-nvidias-driver-and-vllm-to-enable-p2p-on-consumer-gpus/)).
- 14x RTX 3090 + 512 GB, DeepSeek-R1 671B, KTransformers: [ahmadosman.com](https://www.ahmadosman.com/blog/r1-ktransformers-inference-livestream/).

Note the honest counterpoint from the EXO writeup: "distributed inference adds capacity, not speed. You get the memory of all of them, but roughly the speed of one, minus network overhead." ([runaihome.com](https://runaihome.com/blog/exo-framework-distributed-vram-local-ai-2026/)).

---

## 6. EP vs TP vs PP on a slow PCIe link at batch 1

**Pipeline parallelism wins on capacity, tensor parallelism wins on latency, expert parallelism is a capacity play that costs latency. At batch 1 on this hardware, PP or a layer split is the pragmatic answer, and EP is the wrong axis entirely because the model does not fit in 40 GB anyway.**

- **TP** puts a collectives barrier in *every layer*, twice per layer, over the slowest link. On PCIe that erases the compute gain or makes it worse. Megatron's own guidance is to keep TP inside the NVLink domain ([docs](https://docs.nvidia.com/megatron/megatron/parallelism-guide)). It is only worth it if the model does not fit on one GPU at all, and then you are buying latency with capacity.
- **PP** moves activations at stage boundaries only, so it communicates far less. But at batch 1 the stages are strictly sequential and only one GPU is busy at a time, so per-token latency is the *sum* of both stages plus the boundary transfer. It buys capacity, not speed. The token-relay optimisation in EXO PR 2229 (only the last rank runs lm_head and sampling, token id circulated by one integer collective) recovers 10 to 40% TPS by removing the redundant work at each stage.
- **EP** is neither: it distributes experts, so its benefit is capacity and load distribution, and its cost is two collectives per MoE layer that do not amortise at batch 1.

The measured comparisons for a slow link at batch 1 are thin. The clearest data point is the dual-5060-Ti repo, which tried and documented that layer split is what works there and that TP is not: "This remains llama.cpp layer split, not tensor parallelism."

**Recommendation for this box.** Do not build an EP system. Do this instead:

1. Split by layers across the two cards (llama.cpp `--tensor-split` or EXO), 3090 getting the larger share and the hotter experts.
2. Keep the 3090 as the home for the dense/attention path and the top-frequency experts, the 4060 Ti for cold experts and part of the KV cache. That is the heterogeneous-gpu-pd-lab topology.
3. Spend the effort on the expert cache, not the interconnect: pinned host staging buffers, a bounded VRAM cache of hot experts, and prefetch of the experts the router is likely to pick next. KTransformers is the reference implementation for exactly this, and its SOSP'25 paper ([PDF](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)) reports DeepSeek-V3 at 6.9 ms per token on one socket, 5.8 ms on two.
4. Try the P2P driver patch anyway. It is a boot flag plus a one-line vLLM hack, the measured gain on dual 3090s was 10 to 30%, and it is the cheapest experiment in this whole survey.

---

## Unverified / flagged

- All per-layer microsecond figures in section 1 are **[computed]** from DeepEP's published tables and datasheet bandwidths, not measured on this hardware.
- The P2P patch is verified on same-model pairs only. 3090 + 4060 Ti across a chipset is untested, and the 4060 Ti sits on x8.
- Aurora's Theorem 5.1 exact statement was not read, only a search summary of it.
- The dual-3090 NVLink DeepSeek-R1 reddit thread was found but its tok/s numbers were not extracted.
- No published source measures EP=2 on a heterogeneous consumer pair specifically. Everything here is extrapolation from homogeneous 8-GPU datacenter runs plus two hobby builds.