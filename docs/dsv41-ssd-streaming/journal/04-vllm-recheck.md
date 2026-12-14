# 04 - vLLM recheck: support yes, hardware no

The user was right that vLLM supports DeepSeek-V4.1-Flash, and the earlier audit in
`paper-survey/E-engine-audit.md:265-290` was wrong to say otherwise. This entry records what
was read, from the live repos at HEAD on 2026-12-14, and where it lands.

## Support: confirmed

- `vllm/model_executor/models/registry.py:382` registers `DeepseekV41ForCausalLM`.
- `vllm/models/deepseek_v41/` is a full package: `attention.py` 1745 lines, `compressor.py`,
  `sparse_mla.py`, `quant_config.py`, `decoder_replay_layers.py`, plus `nvidia/` (dspark,
  flashmla, flashmla_mega_attn, `ops/`, `specialized_decode/ampere|hopper`) and `amd/`.
- PR #56228 "[Model] DeepSeek-V4.1-Flash Model Definitions" MERGED 2026-09-10, in v0.30.0
  (2026-09-22). The recipe is `vllm-project/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`,
  `min_vllm_version: "0.31.0"`.
- DSpark drafting is implemented for this exact model (`DeepseekV41DSparkModel` in the registry).

So the audit's "no support statement" claim is corrected. It also explains why the audit
missed it: `docs/models/supported_models.md` still lists only `DeepseekV4ForCausalLM`, while
the code and the recipes repo are ahead of that table.

## Four gates that stop it on this box

| Gate | Evidence | This box |
|---|---|---|
| Sparse MLA attention backends are Hopper/Blackwell only | `flashmla_sparse.py:244` returns `capability.major in [9, 10]`; `flashinfer_mla_sparse_sm90.py` returns `== 9`; the Ampere package `specialized_decode/ampere/__init__.py:51` says "A100 and A800 (SM80)" and tests `capability.to_int() == AMPERE_CAPABILITY` | 3090 is SM86 (major 8) |
| Fit budget | `vram_minimum_gb: 614` (511 GB times 1.2), smallest single-GPU row is a GB300 with 252 GB HBM and ~430 of 494 GiB host DRAM in use | 24 GB VRAM, 24 GB RAM |
| Expert dtype | `quant_config.py:33` `_DEEPSEEK_V4_EXPERT_DTYPES = ("fp4", "fp8")` with a hard error | `UD-Q4_K_XL` is Q4_K, not servable |
| No SSD expert tier | `--offload-backend uva|prefetch` are host-DRAM only; `vllm/config/offload.py` has no disk path for weights; #66368 open with seven draft PRs | no tier below PCIe |

The only disk-resident weight path in vLLM is Engram PLE rows for Qwen4Exp
(`docs/features/engram.md:117`, `vllm/config/engram.py:173` refuses other models).

## What vLLM does better, recorded fairly

`--cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight` targets expert
tensors specifically rather than whole modules, and the recipe uses it on the single-GPU
GB300 row with 60 GiB offloaded. The MoE kernel reads host-resident experts in place over
UVA (`fused_moe.py:1755` `_weights_host_resident`), merged in #62054. A `prefetch` backend
hides H2D per layer group. So vLLM's offload is better than "whole modules in module order",
which is what the audit said.

What does not exist: any dynamic per-expert cache with eviction, and any disk tier. Issue
#66368's own measurement, on one Arc Pro B70 with `--cpu-offload-gb 8`: decode 110.40 with
no offload, 55.40 with experts in layer order, 57.99 with learned EPLB placement. So the
learned-placement win is **+5%**, not the +20% claimed earlier in that thread.

## Verdict

vLLM is the right shape (continuous batching, paged KV, prefix caching) with the wrong
hardware class. Running V4.1 on SM86 needs the sparse-MLA kernels ported, a Q4_K expert
kernel path (upstream is DeepGEMM MXFP4/MXFP8), and an SSD expert tier that does not exist.
That is three ports before the box boots, against a 25x VRAM shortfall.

llama.cpp is the only engine that runs this architecture on SM86 today and already ships the
per-expert cache plus O_DIRECT staging. Its weakness is exactly what vLLM is strong at:
batching quality.

Decision taken: baseline and fork on `ggml-org/llama.cpp`. The concurrency question then
becomes "how good is llama-server batching and what does the expert cache do under N
sequences", which is measured in `06-concurrency.md`.
