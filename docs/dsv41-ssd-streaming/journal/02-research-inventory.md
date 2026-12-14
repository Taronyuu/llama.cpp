# 02 - What the existing research already established

Sources read in full: `HANDOVER.md` (524 lines) and all eleven files in `paper-survey/`.
This entry is the inventory: what was decided, what numbers exist, and which of them are
stale now that the hardware changed.

## The decision HANDOVER.md made

`HANDOVER.md:361-445` (section 10, revised 2026-12-09) picks **Strata over vLLM**. Reason:
Strata already shipped dynamic expert paging, SSD expert streaming, layer-major prefill, an
MTP drafter and `--parallel N`, while the vLLM path meant writing the whole expert tier.

`HANDOVER.md:447-480` sets Phase 0: run `strata-dsv41` on the box, measure decode and prefill
at `--parallel 1/2/4`, and run `fio` for random 4-8 KiB and sequential.

## The model, as the engine documents it

From `strata-0.2.4/docs/DEEPSEEK41.md`, read on the `ai` box:

| Quantity | Value |
|---|---|
| Layers | 40 |
| Routed experts per layer | 384, 6 used per token |
| Total routed experts | 15,360 at 18.8 MB each = 288.8 GB |
| Dense weights | 16.8 GB |
| Engram (n-gram) table | 202.8 GB in the Q8 pack, 111 GB as IQ4_NL in the 2-bit sets |
| Drafter (DSpark) | 8 GB Q8_0, guesses 5 tokens |
| KV | FP4, 890 B/token |

Derived, and cross-checked against HANDOVER's own figure two ways: 240 expert reads per
token at 18.8 MB is **4.51 GB of routed expert bytes per token** at Q4, and half that at
2 bpw. HANDOVER:116-125 independently says "~4 GB/token at Q4". The two agree, so the
bandwidth ceiling arithmetic in the prior work is sound.

## Numbers the corpus already contains

| Setup | Quant | Decode | Source |
|---|---|---|---|
| 1x3090, 192 GB RAM | Q2 | 41 tok/s | `D-models.md:34`, recomputed to 12-25 by `H-redteam-plan.md:35-70` |
| 1x3090, 256 GB host | EXL3 3.0 bpw | 19.3 / 24.0 / 26.6 at C1/C2/C4 | `D-models.md:34` |
| Strata, 1x3090, 103 GB pinned | IQ1_S | 26.4 tok/s, 7.89 with RAM copies off | `HANDOVER.md:294-300` |
| Strata dsv41, 3060 12 GB + 46 GB | 2.00 | ~7.2 tok/s | `DEEPSEEK41.md` |
| Strata dsv41, 5070 12 GB + 64 GB | 2.00 | ~4.7 tok/s | `DEEPSEEK41.md` |
| Strata dsv41, 4x R9700 + 251 GB | 2.25 | ~31 tok/s, 55-69 with DSpark | `README` 0.2.4 |
| SGLang paged experts, 16 GB + 62 GB | V4-Flash | ~14 tok/s | `E-engine-audit.md:258` |
| KTransformers, 1x5090 | V4-Flash | 20+ tok/s | `E-engine-audit.md:288` |
| llama.cpp, 4090 + EPYC, 12-ch DDR5 | R1-671B Q4 | 9.4 tok/s | `A-offloading-systems.md:32` |

Every one of those runs has 46 to 503 GB of system RAM. None has 24.

## What the survey killed, and what it left open

- `E-engine-audit.md:71-75`, quoting Strata's own `docs/DEEPSEEK41.md`: support for this
  model was **removed after 0.2.13**. The audit's own conclusion at `:411-421` is that
  Strata is no longer the answer for the DeepSeek path.
- `E-engine-audit.md:270-288`: vLLM has no expert tier. `--cpu-offload-gb` moves whole
  modules in module order, and issue #66368 is the open request for the version we need.
  "Delta: the whole expert tier is unwritten, months."
- `B-route-prediction.md`: expert-route prediction ceiling is ~50% top-k recall for a linear
  predictor, ~70-72% for a 2-layer MLP. No published method beats that. Prediction is not
  the lever; cache replacement is (FlashMoE, +51% hit rate over LRU/LFU).
- `G-prefix-cache-feasibility.md:20-40`: prefix-keyed expert pinning does not transfer
  (Jaccard 0.066-0.188). Dead end by its own evidence.
- `H-redteam-plan.md:80-90`: promoting an expert through PCIe costs **3.2x** more than
  reading it from RAM, 6.4x on an x8 card.
- `H-redteam-plan.md:264,274`: the "7 GB/s random 3 MiB" drive figure is an **assumption**
  from the brief. Its falsifier is a `fio` run at QD32 below 4 GB/s. It has never been run.

## What is stale now

1. The hardware changed: HANDOVER assumes ~96 GB of host RAM and 40-60 layers. The box has
   **24 GB**, and the model has **40 layers**.
2. The Strata decision is dead as written: the engine that ran this model no longer does.
3. Nothing in the directory has ever been measured on `ai-research`. `grep` for the host
   name across the project returns nothing. Every number above is somebody else's box.

## Consequences for this project

The target of 100 tok/s on 3 streams cannot be reached by prediction quality, by a bigger
cache, or by a better eviction policy. At 4.51 GB of expert bytes per token, 300 tok/s needs
about 1.35 TB/s of effective expert bandwidth. The tiers are ~12.5 GB/s (Gen5 NVMe), ~22 GB/s
(PCIe 4.0 x16), ~45-90 GB/s (DDR5) and 936 GB/s (3090 HBM). Only HBM clears it, and the
routed pool is 288.8 GB.

So the honest design question is not "how do we hit 100 tok/s" but "what is the highest
aggregate this box can produce, and which mechanism actually moves it". The measured levers,
in order of size, are: bytes per token (quant), read concurrency (1bit's oracle: 1.4-4.8x
from the same bytes), speculation (DSpark: 1.8-2.2x), and prediction (+14% measured).
