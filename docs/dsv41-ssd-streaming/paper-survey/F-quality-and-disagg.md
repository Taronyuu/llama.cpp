# F. Quality vs cost, and draft/target disaggregation

Target box: RTX 3090 24 GB + RTX 4060 Ti 16 GB (40 GB VRAM), 128 GB DDR5, Gen5 NVMe, 7800X3D.
Candidates: DeepSeek V4.1 Flash (763B total / 552B backbone, 16B active, 1M ctx, DSpark drafter, streams from SSD at Q2) and Qwen3.8-Flash-Next (180B on disk incl. 51B n-gram table + 4B MTP, 6B active, resident at Q4).

---

## QUESTION 1: quality vs cost

### Published scores, official cards

DeepSeek-V4.1-Flash, instruct at `reasoning_effort=100`, 1M ctx ([HF card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)):

| Benchmark | DS-V4-Flash | DS-V4-Pro | DS-V4.1-Flash | Opus-5.0 |
|---|---|---|---|---|
| GPQA Diamond | 89.9 | 92.4 | **90.9** | 93.4 |
| HLE (text subset) | 37.8 | 42.7 | 36.8 | 56.3 |
| Terminal-Bench 2.1 | 82.7 | 87.9 | **90.6** | 89.1 |
| Terminal-Bench 3.0 | 7.6 | 11.8 | 30.0 | 43.3 |
| DeepSWE v1.1 | 54.4 | 62.7 | **74.2** | 74.0 |
| NL2Repo-Bench | 54.2 | 61.5 | 64.0 | 75.3 |
| CyberGym | 76.7 | 83.3 | **88.1** | 84.5 |
| Agent's Last Exam | 25.2 | 25.7 | **31.8** | 28.6 |
| LongBench-V2 (base) | 44.7 | 51.5 | 45.2 | |

Qwen3.8-Flash-Next ([HF card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)):

| Benchmark | Qwen3.8-Flash-Next | DS-V4-Flash | Qwen3.7-Plus | Opus-4.6 Max |
|---|---|---|---|---|
| DeepSWE 1.1 | **58.7** | 54.4 | 16.5 | |
| SWE-bench Pro | **62.5** | 56.0 | 55.8 | 53.4 |
| SWE-bench Multilingual | **81.0** | | 75.8 | 77.5 |
| NL2Repo-Bench | 48.1 | **54.2** | 41.1 | 47.6 |
| CoWorkBench | **73.9** | 45.1 | 65.1 | 68.2 |
| Toolathlon Verified | **73.5** | 70.3 | 50.6 | |
| IFBench | **81.3** | 79.2 | 79.1 | 62.5 |
| GPQA Diamond | **91.7** | 90.8 | 90.3 | 91.3 |
| LiveCodeBench v6 | **91.9** | 90.6 | 89.6 | 88.8 |
| Agents' Last Exam (pass@1) | 24.3 | 25.2 | 13.2 | |

Read together: DS V4.1 Flash is the stronger *agentic* model (Terminal-Bench, DeepSWE, CyberGym, ALE). Qwen3.8-Flash-Next is stronger on *code* benchmarks proper (SWE-bench Pro, Multilingual, LiveCodeBench, IFBench) and on long-horizon office work (CoWorkBench 73.9 vs 45.1 for DS-V4-Flash). Neither is dominant.

Independent: BenchLeader puts DS V4.1 Flash 1017 at 66.4 vs Qwen3.8-Flash-Next 61.6 on its index, inside the stated +-6.5 margin, at $0.525 vs $0.230 per 1M blended tokens ([benchleader.com](https://www.benchleader.com/compare/deepseek-v4-1-flash-1017-vs-qwen3-8-flash-next)). Artificial Analysis lists GLM-4.7 (reasoning) at 34 and MiniMax-M2 at 29 on its v4.3.2 index, with MiniMax cheaper ($0.39 vs $0.76) and faster (95 vs 79 tok/s) ([artificialanalysis.ai](https://artificialanalysis.ai/models/comparisons/glm-4-7-vs-minimax-m2)). Treat the AA index as version-fragile: v5.0.x is a different scale and the two are not comparable.

### Quantization cost, measured

DeepSeek V4.1 Flash, one RTX 5090 + 990 PRO, demand-only expert cache, 16 GiB GPU / 64 GiB pinned ([acrogenesis recipe kit](https://raw.githubusercontent.com/acrogenesis/deepseek-v41-flash-recipe-kit/main/RESULTS.md)):

| Weights | Held-out PPL | PPL change | Top-1 agreement | Mean KL | Fresh tok/s |
|---|---|---|---|---|---|
| MXFP4 experts / Q8 dense | 6.3358 | ref | ref | ref | 7.08 |
| IQ2_XXS experts / Q8 dense | 7.5721 | +19.5% | 76.9% | 0.365 | 21.37 |
| Public Q2_K mix | 12.6486 | +99.6% | 62.7% | 0.983 | 10.92 |

That is the whole story in one table. The 2-bit recipes buy 1.5x to 3x the speed and pay with 23 to 77 percent worse perplexity and 23 to 37 points of top-1 agreement. The public Q2_K mix is the worst of both: slower *and* worse than the custom IQ2_XXS build.

Other DeepSeek quants agree on direction. A 2.7 bpw EXL3 build reports mean KLD 0.0304 nats and 94.95% top-1 against native ([0xSero](https://huggingface.co/0xSero/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw)). An MI300X ladder gives Q4_K_M at +7.7% PPL with 98.4% router overlap and Q3_K_M at +15.8% ([Zrald](https://huggingface.co/Zrald/zralddeepseekv4.1/blob/main/docs/DEEPSEEK_V41_FLASH_ON_MI300X.md)). So the DeepSeek family tolerates Q4 well and degrades sharply below it.

Qwen3.8-Flash-Next degrades more gracefully because the n-gram and MTP tables are kept at 4 bits or better ([Unsloth](https://unsloth.ai/docs/models/qwen3.8-next)):

| Quant | GB | top-1 | mean KLD |
|---|---|---|---|
| UD-IQ1_S | 72.5 | 77.3% | 0.396 |

Unsloth reports 1-bit reaching DeepSWE 54.0 and Terminal-Bench 2.1 68.3, and claims Dynamic V3.1 recovers about 95% of full-precision behaviour with up to 50% fewer output tokens. Their engram table is separately selectable: BF16 102.4 GB, Q8_0 54.4 GB, Q5_1 38.4 GB, IQ4_NL 28.8 GB, with relative RMSE 0 / 0.0053 / 0.0376 / 0.0757. That is a cheap dial: Q8_0 costs 54 GB and buys 0.5% error.

### The verdict

Streaming DeepSeek V4.1 Flash at Q2 is **not** worth 3x the cost per token, for most of the work you would run on this box.

The arithmetic: at Q2 you read roughly 335 GB of weights per pass and get 62 to 77 percent top-1 agreement with the native model. At Q4 you read about 111 GB resident and keep the DeepSeek family within 8 percent PPL. The quality gap you buy is not small (0.365 to 0.983 mean KL is a real distribution shift, and the Q2_K build failed 3 of 8 functional checks in the acrogenesis run), and the throughput gain is partly an artefact of the cache: the same repo shows the Q2_K build at 1.99 tok/s with no cache and CPU experts, versus 10.92 with a 16 GiB GPU expert cache. The cache, not the quant, is doing most of the work.

Where it *is* worth it: long-context and agentic runs, where DeepSeek's CSA2 plus SWA Bounded Replay gives 890 bytes of KV per token, roughly a quarter of V4-Flash, and where 1M context is the point. If the workload is a 200K-token agentic loop, the KV advantage beats the quant loss. If the workload is short code and chat, Qwen at Q4 resident wins on both axes.

The quality/$ frontier on this box, cheapest to dearest:

1. **Qwen3.8-Flash-Next Q4 resident, n-gram table at Q8_0.** Best quality per dollar. 111 GB resident fits the 40 GB VRAM only with host offload, but the 6B active and the 51B n-gram table are both cheap to stream and both tolerate 4 to 8 bits.
2. **gpt-oss-120b MXFP4.** Native MXFP4 at 4.25 bits/param, 67 GB of weights, 2.7 GB read per token ([OpenAI model card](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)). Community runs report up to 176 tok/s and average quality 79.1 across 4 runs on 3 GPUs ([llm-bench.io](https://llm-bench.io/models/gpt-oss-120b)). This is the safest resident option and the one to benchmark first.
3. **GLM-4.7 or MiniMax-M2 Q3.** AA index 34 vs 29, MiniMax 2.4x cheaper per token. Both around 200K ctx.
4. **DeepSeek V4.1 Flash Q2 streamed.** Only for long-context agentic work. Accept the KL.

Unverified: I found no head-to-head measurement of both models on the *same* box at the *same* quant. Every comparison above crosses hardware.

---

## QUESTION 2: disaggregation and expert-set reuse

### Draft/target on two devices: yes, published, and someone has done it on your exact GPU

- **SwiftSpec** ([arXiv 2506.11309](https://arxiv.org/abs/2506.11309), ASPLOS'26 as [Disaggregated Speculative Decoding and Fused Kernels](https://dl.acm.org/doi/10.1145/3779212.3790246)): redesigns SD so the draft group runs asynchronously and off the critical path. On 8xH800 it reaches 369 tok/s for Llama-3.3-70B with a Llama-3.2-3B drafter, 347 for Llama-3-70B, 472 for deepseek-coder-33b, 274 for Qwen2-72B ([repo](https://github.com/ByteDance-Seed/SwiftSpec)).
- **AMUSD** ([arXiv 2410.17375](https://arxiv.org/abs/2410.17375)): asynchronous multi-device SD, draft and target on separate devices to remove the idle bubble.
- **DFVG** ([ASPLOS'26](https://dl.acm.org/doi/10.1145/3779212.3790153)): draft on FPGA, verify on GPU. The clearest heterogeneous-device result.
- **DuoDecoding** ([arXiv 2503.00784](https://arxiv.org/html/2503.00784)) and **FlowSpec** ([arXiv 2507.02620](https://arxiv.org/html/2507.02620v3)): hardware-aware heterogeneous drafting and continuous pipelining across N+1 devices.
- **DSSD** ([arXiv 2507.12000](https://arxiv.org/html/2507.12000v1)): distributed split SD for edge-device pairs.

The one that matters most for this box: [ProprietaryLegal/dsv41-remote-dspark-drafter-3090](https://github.com/ProprietaryLegal/dsv41-remote-dspark-drafter-3090). DSpark drafting moved off two DGX Spark GB10 nodes onto an x86 one-card RTX 3090 worker, target verification staying on the Sparks, over RDMA, in "capacity mode" (no local drafter, freed VRAM goes to a larger target KV pool). Measured:

- Step p50 39.6 ms drafted vs 27.7 ms target-only. The drafter costs 11.9 ms per step on that link.
- Async rounds vs sync: **minus 1 to minus 4 percent** on step p50. The overlap buys very little.
- Near-saturated link traffic (35 Gb/s achieved) costs about 2 percent of prefill. Ordinary traffic costs less.
- 2,048 production rounds, 0 failures, 0 watchdog fires.

So the honest number for disaggregated drafting on a 3090 is a 1 to 4 percent win, not the 2x people quote from SwiftSpec on 8xH800. The comms are cheap; the drafter is just not free, and moving it does not make it free.

### Expert-set prefix caching: partly built, mostly not published

Closest to what you describe:

- **SGLang Paged Experts** ([docs](https://docs.sglang.io/docs/advanced_features/paged_experts)): K of E routed experts resident per layer on GPU, all E in pinned host memory, optional disk tier. Explicitly *not* keyed on prefix, and it rejects speculative decoding at startup. Its rationale is the one you already have: "consecutive tokens reuse many of the same experts".
- **Megatron-LM PR 4301** ([link](https://github.com/NVIDIA/Megatron-LM/pull/4301)): per-block MoE routing storage on the KV block allocator, so "prefix-cached blocks retain routing from the original request". This is the nearest thing to expert-set prefix caching in a shipped engine, and it is a month old.
- **FlashMoE** ([arXiv 2601.17063](https://arxiv.org/html/2601.17063v1)): ML-based cache replacement approximating Belady, +51% hit rate over LRU/LFU and up to 2.6x speedup on SSD-resident MoE.
- **PagedMoE** ([arXiv 2611.03173](https://doi.org/10.48550/arxiv.2611.03173)): cross-precision expert caching, byte hit rate 40.81% to 59.98% at a 24 GiB budget.
- **"Who Should Own the Expert Cache?"** ([arXiv 2608.12103](https://arxiv.org/html/2608.12103)): decode-time routing locality is 57 to 59 percent at W8, so most reuse is already present without any policy.
- **"Cacheable by Design?"** ([arXiv 2608.18261](https://arxiv.org/html/2608.18261)): a pre-registered *negative* result. Oracle cache 86%, LRU 73%, LRU generating 1.9x the I/O. Training routers for locality did not help much.

Your own 1bit traces (85 to 96 percent on repeated context, 68 percent on one-shot code) sit above the published range, which is consistent with chat and long-context workloads having far more routing locality than code. No paper reports a hit rate keyed specifically on "this fixed long context or system prompt", so treat expert-set prefix caching as an open slot rather than a solved one.

### Engram: an opportunity, and a second cache you have to pay for

Engram is a 196B conditional-memory module: hashed n-grams into embedding tables, gated by the hidden state, O(1) addressing ([arXiv 2601.07372](https://arxiv.org/abs/2601.07372)). Reported gains: MMLU +3.4, CMMLU +4.0, BBH +5.0, HumanEval +3.0, MATH +2.4, and Multi-Query NIAH from 84.2 to 97.0. The paper's own efficiency claim is that "deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead."

That determinism is the opportunity. Unlike experts, Engram keys are a pure function of the token n-gram, so the read set for a fixed prefix is known before the token is generated. You can prefetch the whole table for a known prefix, and you can share it across requests without any routing bookkeeping. It is also read-only, so it can be mmap'd once and never evicted, which is exactly what the acrogenesis recipe does: Engram tables stay on SSD, memory-mapped, costing disk and not RAM.

The cost is that it is a *second* streaming axis. The 335 GB figure for Q2 covers experts; the Engram tables are on top of it, roughly 195 GiB of them, and at ~12 KiB per token they add a fixed read that no expert cache absorbs. The acrogenesis run also caps context at 16K because the runtime does not implement the full 1M attention mask, which is the practical limit you should assume on this box until someone proves otherwise.

Unverified: the 12 KiB/token figure came from your brief, not from a source I could confirm. The 196B parameter count is confirmed by the HF card.

---

Skipped: no local inference, so every tok/s figure here is borrowed from someone else's hardware. Risk: the quant numbers are dominated by cache configuration, so a different expert-cache budget on this box could move the Q2 result substantially in either direction.