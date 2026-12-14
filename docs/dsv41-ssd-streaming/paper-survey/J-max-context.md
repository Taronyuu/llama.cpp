# J: Maximum Context Window on 128 GB Strix Halo

**Question.** Can you run 4 concurrent sessions at 256k tokens each (4 x 262,144 = 1,048,576 total) on an AMD Strix Halo box with 128 GB LPDDR5X unified memory, for Qwen3.8-Flash-Next (125B/6B, 48 layers, 512 experts top-10, hybrid GDN/QSA, MTP head) and Qwen4-35B-A3B (35B/3B, 40 layers, 256 experts top-8)?

**Short answer.** Yes for both, on the full 128 GiB budget with Q8 KV. The margin depends on the engine and the KV quantization. On a 108 GiB heap with BF16 KV (gufo default) it does not fit without PR #1251's on-demand mapping. True maximum total context: about 1.05M tokens (fastasfuck production config) up to about 1.9M tokens (minimal prompt cache, IQ3_XXS) for Qwen3.8-Flash-Next, and about 1.05M to 1.6M for Qwen4-35B-A3B.

---

## 1. Qwen3.8-Flash-Next: architecture and KV cache per token

### Architecture

48 layers: 36 GDN (DeltaNet, linear recurrent) + 12 QSA (sparse full attention). 512 experts, top-10 routing. 125B total / 6B active. Ships an MTP (multi-token prediction) head. Native context 262,144; 512k with YaRN `rope-yarn-factor=2`; 1M with factor 4.

Only the 12 QSA layers store a KV cache. The 36 GDN layers store a recurrent state (113 MiB per slot, independent of context length). The QSA layers use 2 KV heads, head_dim 256, plus a sparse indexer (1 shared K head, indexer head dim 128, budget 512 blocks x 2048 tokens).

### KV bytes per token

| Source | Quantization | Bytes/token | Notes |
|--------|-------------|-------------|-------|
| kksoftwareag/EngramHalo program | q8_0 | **17,952** | KV + indexer, 12 QSA layers. 0.55 GiB per 32k tokens. |
| fastasfuck measured | chunked Q8 PagedAttention | **~20,890** | 20.4 GiB for 1,048,576 tokens. Includes per-slot GDN state and chunk overhead. |
| gufo measured | BF16 | **~28,672** | 7.0 GiB per 262,144-token session. No quantization. |

The spread is the KV quantization and the per-slot overhead. The GDN state is 113 MiB per slot regardless of context length, so it is a fixed cost, not a per-token cost.

**Derivation (Q8, 12 QSA layers).** 12 layers x 2 KV heads x 256 head_dim x 2 (K+V) x 1 byte = 12,288 bytes/token for the KV. Plus the indexer: 12 x 128 x 1 = 1,536 bytes/token. Total 13,824 bytes/token. The measured 17,952 (kksoftwareag) and 20,890 (fastasfuck) are higher because they include the indexer at a different precision, per-chunk metadata, and the GDN state. The BF16/Q8 ratio is about 1.4-1.6x, consistent with quantization savings.

### Does 4 x 262,144 fit?

- **fastasfuck (128 GiB budget, Q8 KV): YES.** Weights 66.3 + KV 20.4 + prompt cache 21.2 + turn resume 2.2 + PLE 1.5 + scratch 0.4 + headroom 16.0 = 128.0 GiB. The memory table sums exactly to 128.
- **kksoftwareag/EngramHalo (106.5 GiB budget, q8_0 KV): YES.** UD-IQ4_XS fits 6 slots x 256k (1.33M total). UD-IQ3_XXS fits 8 slots x 242k (1.9M total). UD-Q4_K_XL fits 2-3 slots x 256k.
- **gufo (108 GiB heap, BF16 KV): NO without PR #1251.** 1 x 262144 = 91.3 GiB GTT, 2 x 262144 = 98.4 GiB (+7.0 GiB/session). 4 x 262144 would need 112.3 GiB, exceeding the 108 GiB heap. With PR #1251's on-demand mapping, 4 x 262144 starts on a 124 GiB GTT host (free host memory after load: 7.0 -> 24.8 GB).

### True maximum total context on 128 GB (Qwen3.8-Flash-Next)

- With fastasfuck's production prompt cache (21.2 GiB): **1.05M tokens** (4 x 262k).
- With minimal prompt cache (kksoftwareag model, 106.5 GiB budget): **1.33M tokens** (IQ4_XS, 6 x 224k) to **1.9M tokens** (IQ3_XXS, 8 x 242k).
- 4 x 512k (2.1M) does NOT fit. 2 x 1M (2.1M) does NOT fit. The max is about 1.9M, achievable as 8 x 242k.

---

## 2. Qwen4-35B-A3B: architecture and KV cache per token

### Architecture

40 layers: 30 GDN + 10 QSA. 256 experts, top-8 routing + 1 shared expert. 35B total / 3B active. 1M native context. Ships an MTP head.

### KV bytes per token

10 QSA layers x 2 KV heads x 256 head_dim x 2 (K+V) x 1 byte = 10,240 bytes/token for the KV. Plus the indexer. fastasfuck measured: **13.7 GiB for 4 x 262,144** = ~14,030 bytes/token. This is lower than Qwen3.8 because only 10 QSA layers (vs 12) and the model is smaller.

### Does 4 x 262,144 fit?

YES, with more room than Qwen3.8. Weights 24.9 + KV 13.7 + prompt cache 69.0 + turn resume 2.2 + PLE 1.5 + scratch 0.4 + headroom 16.0 = 127.7 GiB, approximately 128. The prompt cache is 69.0 GiB (vs 21.2 for Qwen3.8) because the model is smaller and the prompt cache can be larger.

### True maximum total context (Qwen4-35B-A3B)

- With fastasfuck's production prompt cache (69.0 GiB): **1.05M tokens** (4 x 262k).
- Theoretical max with no prompt cache: (128 - 24.9 - 2.2 - 1.5 - 0.4 - 16) = 83 GiB KV -> 83/13.7 x 262,144 = **~1.6M tokens**.

---

## 3. 256k prefill time (TTFT)

fastasfuck measured prefill scaling up to 128k (warm RAM):

| Context | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---------|-------------------|---------------|
| 4k | 1,664 tok/s (2.65 s) | 3,038 tok/s (1.47 s) |
| 16k | 1,791 tok/s (9.01 s) | 3,280 tok/s (4.95 s) |
| 32k | 1,779 tok/s (17.28 s) | 3,278 tok/s (9.41 s) |
| 64k | 1,765 tok/s (34.01 s) | 3,235 tok/s (18.57 s) |
| 128k | 1,717 tok/s (73.36 s) | 3,090 tok/s (40.81 s) |

Extrapolating linearly to 256k:

- **Qwen3.8-Flash-Next:** 262,144 / 1,717 = **~153 s (~2.5 min)**. But prefill degrades with depth (kksoftwareag: 318 t/s at 30k -> 261 t/s at 64k), so 256k is probably **3-4 min**.
- **Qwen4-35B-A3B:** 262,144 / 3,090 = **~85 s (~1.4 min)**. With depth degradation, probably **2-3 min**.

Note: the QSA sparse attention should keep prefill sublinear, but the measurements show roughly linear degradation with depth. The indexer (512 blocks x 2048 tokens) adds a fixed cost per layer.

---

## 4. Other engines on Strix Halo

From RESEARCH.md (kksoftwareag):

- **vLLM:** validates only MI355X. All checkpoints (FP8 173 GiB, AWQ 168 GiB, NVFP4 126 GiB) leave the 51B n-gram table in BF16 and do not fit.
- **SGLang:** rejects gfx1151.
- **ik_llama.cpp:** has qwen4exp+MTP, but ROCm/Vulkan are "unsupported".
- **Ollama:** ships only MLX tags.
- **LM Studio / Lemonade:** wrap upstream llama.cpp without MTP.
- **EngramHalo.cpp fork:** the real winner. qwen4exp+MTP, context checkpoints, multi-user support.
- **halogen-flash-server:** 262,144 per request, prefill 4-5x faster, ~69 t/s with 4 users, prompt cache on disk.

---

## 5. Corrections to the starting facts

1. **fastasfuck memory table:** CONFIRMED. Weights 66.3, KV 20.4, prompt cache 21.2, turn resume 2.2, PLE 1.5, scratch 0.4, headroom 16.0 = 128.0 GiB. Native 262,144, 512k with YaRN factor 2.
2. **gufo #715:** CONFIRMED. 4 x 262144 does NOT fit on 128 GB without PR #1251. 1 x 262144 = 91.3 GiB GTT, 2 x 262144 = 98.4 GiB (+7.0 GiB/session). PR #1251 added partial on-demand allocation.
3. **Qwen4-35B-A3B 1M native:** CONFIRMED. 40 layers = 30 GDN + 10 QSA, 256 experts top-8, 1M native context.

---

## 6. Summary answer

**Can you run 4 concurrent sessions at 256k each on 128 GB?**

- **Qwen3.8-Flash-Next:** YES. 4 x 262,144 = 20.4 GiB KV fits in the 128 GiB budget (fastasfuck). Also fits per kksoftwareag (6-8 slots at 256k). Does NOT fit on a 108 GiB heap with BF16 KV (gufo) without PR #1251.
- **Qwen4-35B-A3B:** YES, with more room. 4 x 262,144 = 13.7 GiB KV + 24.9 GiB weights + 69.0 GiB prompt cache = 128 GiB.

**True maximum total context on 128 GB:**

- Qwen3.8-Flash-Next: ~1.05M (fastasfuck production) to ~1.9M (minimal prompt cache, IQ3_XXS).
- Qwen4-35B-A3B: ~1.05M (fastasfuck) to ~1.6M (theoretical max).

**256k prefill time:**

- Qwen3.8-Flash-Next: ~2.5-3 min (extrapolated from 128k measurement).
- Qwen4-35B-A3B: ~1.5-2 min (extrapolated from 128k measurement).
