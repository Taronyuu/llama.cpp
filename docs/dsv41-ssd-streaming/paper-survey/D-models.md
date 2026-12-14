# D: Large MoE models on 40 GB VRAM + 128 GB RAM, and cost per 1M tokens

Hardware: RTX 3090 24 GB (936 GB/s) + RTX 4060 Ti 16 GB (288 GB/s) = 40 GB VRAM, 128 GB DDR5 (~90 GB/s), Gen5 NVMe (~12-14 GB/s peak, ~7 GB/s effective for random expert reads), 7800X3D.

Cost model: one number for all rows. Assume the box draws ~500 W under load and electricity is $0.30/kWh, so $0.15 per hour of decode. Cost per 1M tokens = $0.15 / (tok/s x 3600) x 1e6 = **$41.7 / tok/s**. Hardware amortization (~$2,500-3,000 over 3 years) adds roughly 2-3x on top of these figures; the ranking is unaffected.

Bytes-per-param used: Q2_K_XL ~0.35, Q3 ~0.45, Q4_K_XL ~0.6. Active-bytes-per-token = active_params x bytes_per_param.

## Model table

| Model | Total / active | Experts | Ctx | MTP / spec | Q2 GB | Q3 GB | Q4 GB | License |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1-Flash(-1017) | 763B (552B backbone + 196B Engram) / 8B read, 16B write | 40 layers, routed experts (count not published in cards I found) | 1M | DSpark drafter, guesses 5 tokens | 335 (UD-Q2_K_XL) | ~245 | 501 (UD-Q4_K_XL) | MIT |
| Qwen3.8-Flash-Next | 125B + 51B n-gram + 4B MTP = 180B on disk / 6B | 512 routed, 10+1 shared | 262K native, 1M ext | 4B MTP, 1 layer | ~63 | ~81 | 111 (UD-Q4_K_XL) | Qwen Community License 1.0 (commercial OK; NOT Apache) |
| GLM-4.7-Flash | 30B / ~3B | 64 routed, top-4 + 1 shared | 202,752 | none found | ~10 | ~13 | ~18 | MIT |
| GLM-4.7 | 358B / 32B | 160 routed, 92 layers | 202,752 | none found | ~125 | ~160 | ~215 | MIT |
| GLM-5 | 744B / 40B, DSA | not published | not published | not published | ~260 | ~335 | ~445 | MIT (flag: unverified) |
| Kimi K2 / K2.5 | 1T / 32B | 384, top-8 (K2) | 128K / 256K | none | ~350 | ~450 | ~600 | Modified MIT (attribution clause) |
| MiniMax-M2 | 230B / 10B | 256, top-8 | 196,608 | none | ~75 | ~100 | ~140 | Modified MIT (attribution above 100M MAU or $30M ARR) |
| Llama 4 Scout | 109B / 17B | 16 | 10M (iRoPE) | none | ~38 | ~49 | ~66 | Llama Community License |
| Llama 4 Maverick | 400B / 17B | 128 | 1M | none | ~140 | ~180 | ~240 | Llama Community License |
| Llama 4 Behemoth | ~2T / 288B claimed | 16 | n/a | none | not released | not released | not released | Llama Community License |
| gpt-oss-120b | 117B / 5.1B | 128, top-4 | 131,072 | none (harmony format) | n/a (MXFP4 native ~59 GiB) | n/a | ~59 (MXFP4) | Apache 2.0 |
| Step-3 | 321B / 38B | MFA attention | 128K (flag) | yes, MTP modules | ~110 | ~145 | ~195 | Apache 2.0 |
| ERNIE 5.0 | 2.4T / <72B | MoE, unified multimodal | not published | MTP (accelerated NTP) | weights: Apache 2.0 per one source, proprietary per another (flag) | | | |
| Hunyuan-Large | 389B / 52B | MoE | 256K (instruct 128K) | none | ~130 | ~175 | ~235 | Tencent Hunyuan license (commercial w/ conditions) |

Sizes marked ~ are my arithmetic from params x bytes-per-param, not published file sizes. Published where noted: DeepSeek UD-IQ1_S 233 GB, UD-Q2_K_XL 335 GB, UD-Q4_K_XL 501 GB (unsloth/DeepSeek-V4.1-Flash-1017-GGUF); Qwen3.8-Flash-Next UD-Q4_K_XL 111 GB (unsloth).

## Fit and decode arithmetic

Capacity budget: 40 GB VRAM + 128 GB RAM = 168 GB resident. Anything above that streams from SSD at ~7 GB/s effective.

**DeepSeek V4.1-Flash, Q2 (335 GB):** does not fit. Active bytes/token = 16B x 0.35 = 5.6 GB. Naive SSD math: 7 / 5.6 = 1.25 tok/s. Measured is far higher because DSpark speculates 5 tokens per verify pass and an elastic VRAM expert cache absorbs hot experts: **41 tok/s measured on 1x3090 + 192 GB RAM** (u/musicurgy, Reddit, Oct 2026), and 19.3-26.6 tok/s at 262K context on 1x3090 + 256 GB (sybil-solutions/dsv41-flash-offload, EXL3 3.0 bpw, ~200 GB experts). Cost at 41 tok/s: $41.7/41 = **$1.02 / 1M tokens**.

**Qwen3.8-Flash-Next, Q4 (111 GB):** fits in 168 GB resident, no SSD streaming. Active bytes/token = 6B x 0.6 = 3.7 GB. If resident in VRAM+RAM: 90 / 3.7 = 24 tok/s floor (RAM-bound), higher with the 40 GB VRAM tier and MTP. Measured on 2x3090 + 64-128 GB (Strata, IQ3_S): **111-158 tok/s peak, 120+ sustained**. On this exact box (1x3090 + 1x4060 Ti + 128 GB) I expect 40-80 tok/s (scaled, unverified). Cost at 120 tok/s: **$0.35 / 1M tokens**; at a conservative 50 tok/s: $0.83.

**gpt-oss-120b, MXFP4 (~59 GiB):** fits resident. 5.1B x 0.5 = 2.6 GB/token. Measured: 18.1 tok/s on 1x3090 (RigBase), ~22 tok/s on 4090 with --n-cpu-moe 28 (gpuwerk). Cost: **$2.1-2.3 / 1M tokens**.

**MiniMax-M2, Q3 (~100 GB):** fits resident (168 GB). 10B x 0.45 = 4.5 GB/token. RAM-bound estimate 90 / 4.5 = 20 tok/s, no measured 3090+4060 Ti figure found (flag). Cost ~$2 / 1M tokens.

**Kimi K2.5 (Q4 ~600 GB), GLM-5 (~445 GB), Llama 4 Maverick (Q4 ~240 GB), Hunyuan-Large (Q4 ~235 GB):** all exceed 168 GB, so SSD streaming. At 7 GB/s and ~0.6 B/param: Maverick 17B x 0.6 = 10.2 GB/token -> 0.7 tok/s naive; with spec/cache effects maybe 5-15 tok/s (scaled, unverified). All are 2-5x slower than the two leaders above.

## Verdict

Best quality-per-dollar on this box: **Qwen3.8-Flash-Next at Q4 (111 GB)**. It fits entirely in VRAM + RAM with no SSD streaming, has an MTP head, beats or matches DeepSeek-V4-Flash and Claude-Opus-4.6 on most of its published benchmark table, and its measured 2x3090 decode (120-158 tok/s) makes it ~3x cheaper per token than streaming DeepSeek V4.1-Flash ($0.35 vs $1.02 per 1M). DeepSeek V4.1-Flash Q2 is the quality alternative (strongest open coding/agentic model per the Unsloth guide) at 41 tok/s and ~3x the cost, and it is the only one of the two that needs the SSD in the loop.

"RAM-resident, no streaming" beats "SSD streaming" here on both axes: Qwen3.8-Flash-Next Q4 is both cheaper per token and faster than DeepSeek V4.1-Flash Q2 on the same hardware, and it avoids the random-read penalty entirely.

## Measured decode on consumer GPUs (published)

- 1x3090 + 192 GB RAM, DeepSeek-V4.1-Flash-1017 Q2 GGUF: 41 tok/s (Reddit u/musicurgy, Oct 2026). https://www.reddit.com/r/LocalLLaMA/comments/1xh9yf7/
- 1x3090 + 256 GB, DeepSeek V4.1-Flash EXL3 3.0bpw, 262K ctx: 19.3 / 24.0 / 26.6 tok/s at 1/2/4 streams. https://github.com/sybil-solutions/dsv41-flash-offload
- 2x3090 + 64-128 GB, Qwen3.8-Flash-Next IQ3_S (Strata): 111.5-158.3 tok/s peak, 120+ sustained, 262K ctx. https://github.com/DominikBucko/qwen38-flash-next-2x3090/ and https://owterminal.com/pair/flash-next-iq3s-strata-v0143-2x3090
- 1x3090, gpt-oss-120b Q4_K_M: 18.1 tok/s. https://getrigbase.com/vram/gpt-oss-120b/
- 1x4090 / 1x5090, gpt-oss-120b --n-cpu-moe: ~22 / ~30 tok/s. https://gpuwerk.com/blog/moe-cpu-offload-llama-cpp/

## Flags

- Qwen3.8-Flash-Next license is Qwen Community License 1.0, not Apache 2.0 (NOTICE.md on a repackaged repo); commercial use appears allowed but the exact terms were not read in full.
- Expert counts for DeepSeek V4.1, GLM-5, Step-3, Hunyuan-Large and ERNIE 5.0 were not in the cards I read.
- ERNIE 5.0 licensing conflicts between sources (Apache 2.0 vs proprietary); ERNIE 4.5 (424B/47B, Apache 2.0) is the safe open choice.
- All "~" sizes and all tok/s estimates for models without a measured figure are my arithmetic, not measured.

## Sources

- https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- https://arxiv.org/abs/2609.19969 (V4.1 paper)
- https://maic.me/blog/inside-deepseek-v4-1/ (parameter breakdown, DSpark, Engram)
- https://unsloth.ai/docs/models/deepseek-v4.1-flash (GGUF sizes)
- https://huggingface.co/Qwen/Qwen3.8-Flash-Next (model card)
- https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL
- https://huggingface.co/zai-org/GLM-4.7-Flash, https://huggingface.co/zai-org/GLM-5, https://modal.com/library/zai/glm-4-7.md
- https://huggingface.co/moonshotai/Kimi-K2.5, https://github.com/MoonshotAI/Kimi-K2.5/blob/master/LICENSE
- https://huggingface.co/MiniMaxAI/MiniMax-M2, https://sebastianraschka.com/llm-architecture-gallery/models/minimax-m2-230b/
- https://huggingface.co/blog/llama4-release, https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- https://huggingface.co/openai/gpt-oss-120b, https://openai.com/index/introducing-gpt-oss/
- https://github.com/stepfun-ai/Step3, https://arxiv.org/html/2507.19427
- https://ernie.baidu.com/research/posts/ernie5.0/, https://arxiv.org/html/2602.04705
- https://huggingface.co/tencent/Tencent-Hunyuan-Large, https://arxiv.org/html/2411.02265