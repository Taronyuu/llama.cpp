# B: Expert-route prediction and cache replacement for MoE inference

Scope: how much of a MoE's next-token expert set can be predicted before the router runs, what a predictor costs, what the cache policy should do, and what that means for a 250-350B MoE streamed from NVMe on a 40 GB VRAM / 128 GB RAM box.

Hardware reference throughout: RTX 3090 24 GB + RTX 4060 Ti 16 GB (40 GB VRAM), 128 GB DDR5, Gen5 NVMe at ~7 GB/s effective for random expert reads.

---

## 1. The central empirical fact: routing is not very predictable, and the ceiling is low

Every paper in this area converges on the same uncomfortable number. Expert routing is **highly dynamic and only weakly predictable across layers**, and the practical ceiling for top-k set recall sits somewhere between 50% and 80%, not 95%.

| Source | Claim |
|---|---|
| **Pre-gated MoE** (ICLR 2025, arXiv 2410.07125) | "the expert routing decisions are highly dynamic and only weakly predictable across layers." Their predictor is a **linear layer** taking the router output of layer i as input and predicting the routing of layer i+1, plus a gate deciding when to trust it. |
| **Pre-gated MoE** (second measurement) | A linear layer predicting layer i+1 from layer i's routing captures **only 50% of the true top-8 experts**. A 2-layer MLP reaches **70%**. |
| **PreScope** (arXiv 2605.22052) | "Expert routing is only weakly predictable across layers: a linear predictor from layer i to i+1 captures only ~50% of the true top-k experts, while a 2-layer MLP reaches ~70%." |
| **Colibri** (arXiv 2601.14274) | Reports **71.6% top-8 recall** for the layer+1 predictor. |
| **MROE** (arXiv 2509.23638) | "routing decisions are highly dynamic and only weakly predictable across layers" (same lineage of claim, different group). |
| **MoE-Beyond** (arXiv 2601.17063) | "Routing decisions are only weakly predictable across layers, with reported top-k recall of roughly 50-70%." |
| **ExpertFlow** (DAC'26, arXiv 2410.17954) | "methods that train separate models to predict expert usage ahead of time are often inaccurate or require significant training cost." |

Read together: **50% is the linear baseline, 70-72% is the MLP/best-known number, and nobody has published a clean 85%+ top-8 recall on a modern model.** That is the number to design against, not the number in any single paper's marketing table.

The reason matters for us: routing is *not* predictable across layers, but it is partly predictable across **tokens** and across **time**. That is where the wins actually are.

---

## 2. Predictor families

### 2.1 Cross-layer predictors (predict layer i+1 from layer i)

The cheapest family. The router of layer i is already computed, so a small network on top of it costs almost nothing.

- **Pre-gated MoE** (ICLR 2025): linear predictor, 50% top-8 recall; 2-layer MLP, 70%. Adds a *gate* that decides whether to trust the prediction or fall back to on-demand loading. This gate is the important part, not the predictor.
- **PreScope** (arXiv 2605.22052): "a lightweight predictor that exploits the correlation between adjacent MoE layers to anticipate the experts required by the next layer." Reports **50.7% of experts prefetched before use, 71.4% of accesses served from the cache, and 1.26x end-to-end speedup on Qwen3-30B-A3B.**
- **LayerScope** (arXiv 2602.01814, multi-batch legacy servers): predicts the next layer's expert set from the current layer's.
- **InferSSD** (llama.cpp fork, the closest thing to our exact deployment): runs the router **1-2 layers ahead of compute** and starts async NVMe reads before the expert is needed. This is the shipped, working version of the idea on exactly our hardware class (763B on 8 GB VRAM).
- **Pipit** (2026): "The baseline predictor applies layer l+1's router to layer l's post-attention state, which Colibri reports recalls 71.6% of the true top-8." Pipit adds a *placement-first* view: decide where experts live before deciding how to fetch them.

**Verdict:** cross-layer prediction gives you roughly one layer of lookahead at ~50-72% recall. Useful, but it is a partial win, not a solve.

### 2.2 Token-level / intra-sequence predictors

Routing is more predictable across *neighbouring tokens* than across layers, because adjacent tokens in natural text often share topic and therefore share experts.

- **MROE** (arXiv 2509.23638, "Expert Routing Prediction via a Lightweight Student Model for MoE Inference"): trains a **small student model to predict the expert routing of the next token from the current token's routing**, then uses that to prefetch. Reports **2.1x to 3.9x speedup with minimal accuracy loss**. This is the strongest end-to-end number in the whole survey and it comes from token-level prediction, not layer-level.
- **ExpertFlow** (DAC'26): a **transformer-based routing path predictor that estimates expert usage across all MoE layers in a single forward pass**, combined with a token scheduler that groups tokens with similar predicted routes, plus a predictive cache that corrects mispredictions at runtime. Reports **93.72% GPU memory reduction and up to 10x throughput over strong offloading baselines on a single GPU.** The token scheduler is the interesting piece: if you can batch tokens with similar routes, the cache hit rate jumps and the SSD read becomes amortised.
- **PRED-MoE** (arXiv 2510.26535, poster): "PRED-MoE predicts which experts will be activated by upcoming tokens and prefetches their weights, reducing memory stalls and improving throughput."
- **SpecMD** (arXiv 2606.28823): prefetch distance and prediction accuracy are the two knobs that decide everything, and they trade off against each other.

### 2.3 Speculative-decoding-driven prediction

Speculative decoding gives you free lookahead: the draft tokens are already computed, so their expert sets are known before the target model verifies them.

- **DraftExpert** (arXiv 2607.24434): "As soon as draft token i is kept, DraftExpert launches non-blocking prefetches for newly predicted verifier experts that are not already cached or in flight." Misses still load on demand.
- **SpecFit** (arXiv 2610.15417): the key finding is that **not all draft tokens cost the same**. Verifying a draft sequence of length gamma requires the **union** of experts activated by all gamma tokens at each layer. A larger draft tree therefore transfers *more* experts, and at some point the extra H2D traffic cancels the extra accepted tokens. They measure the layer-averaged unique-expert count as the cost metric.
- **The Limits of Speculation** (arXiv 2609.22156): bounds speculation in MoE by the same union argument.
- **Less Experts, Faster Decoding** (arXiv 2607.12696): cost-aware draft length selection.
- **Nunspark**: "Consecutive verify passes fire **74-80% overlapping expert sets**." Predicted experts stream into a buffer that can never evict the live working set. Up to 1.54 tok/s improvement.

**This 74-80% overlap figure is the single most useful number in the survey for our design.** It says: if you keep a small buffer of predicted experts separate from the live working set, consecutive passes mostly reuse what is already there. The cache is not being thrashed by speculation.

### 2.4 Learned / ML-based predictors

- **MoE-Beyond** (arXiv 2601.17063): "Learning-Based Expert Activation Prediction on Edge Devices." Trains a small transformer on the routing history to predict which experts will be active. Explicitly targets the edge, i.e. exactly our constraint.
- **FlashMoE** (arXiv 2601.17063 family / 2601.17063v1): uses a small **FFN** as a *cache replacement* policy rather than a predictor, taking normalised recency and frequency scores as input and predicting a Belady-optimal eviction target. See section 3.
- **Pipit** (2026): a small per-layer network that reads the true router and never alters routing. Worth noting as the discipline: predict, do not re-route.

---

## 3. Cache replacement: the policy question

### 3.1 What the baseline looks like

Expert caches in the literature are almost always **LRU or LFU over a per-layer fixed-capacity slot set**. FlashMoE's own framing: "previous MoE inference systems like Fiddler or DAOP rely on DRAM-based offloading and are not suitable for memory-constrained on-device environments."

FlashMoE's measurements on their desktop platform:

- **Expert loading accounts for over 70% of total decoding time.** The cache hit rate is therefore the dominant term.
- **ML-based replacement improves cache hit rate by up to 51% over LRU and LFU**, and gives **up to 2.6x speedup** over existing MoE inference systems.
- Their timing: FFN consumes **158 us** per operation, loading an expert from SSD takes roughly **3 ms**. So the compute is ~5% of the load. That is the whole argument: *any* replacement policy whose compute fits inside the load latency is free.

That 158 us vs 3 ms ratio is the design licence. On our box the same inequality holds with more room: a 7 GB/s NVMe read of a ~1 GB expert is ~140 ms, and a tiny MLP on the router output is microseconds.

### 3.2 The policies, ranked by what the evidence supports

1. **Belady-optimal (oracle).** FlashMoE trains toward it: the target is "the ideal, oracle-based experts to be evicted, with masked labels." Not achievable online, but it is the ceiling and it is why the ML approach works.
2. **ML over (recency, frequency).** FlashMoE's actual policy. Normalise recency as `1/r_t`, normalise frequency as `f_t / max(f_t)`, concatenate, feed an FFN, evict the max-score expert. Beats LRU and LFU by up to 51% hit rate. This is the best published result on the *replacement* side.
3. **LRU.** The default. Bad specifically because it evicts an expert immediately after routing and evicts hot experts just before they are needed (FlashMoE's own figure 2 makes this visual).
4. **LFU.** Better than LRU for skewed routing, worse for drift.
5. **LRU + frequency hybrid.** FlashMoE's input features, without the learned part. A reasonable cheap middle.
6. **Two-tier: live working set + predicted buffer.** Nunspark's trick. Predicted experts stream into a buffer that can never evict the live working set. This sidesteps the classic problem where a wrong prediction evicts a hot expert.

### 3.3 The two-tier insight

The failure mode of every single-tier cache is that a mispredicting predictor evicts the expert that was actually needed. Two defences appear in the literature:

- **Pre-gated MoE's gate**: decide whether to trust the prediction at all, and fall back to on-demand load when it should not.
- **Nunspark's separate buffer**: predicted experts go into a buffer that cannot evict the live set, so a bad prediction costs a wasted read and nothing else.

Both are cheap. Both are better than a smarter predictor.

---

## 4. What this means for our box

Our configuration: 250-350B MoE, 40 GB VRAM + 128 GB RAM resident (168 GB), the rest streamed from Gen5 NVMe at ~7 GB/s effective.

**The arithmetic.** At Q3 (~0.45 bytes/param), a 300B model is ~135 GB of weights. That fits in 168 GB resident, so a *naive* reading says no streaming is needed. But the active set per token is what matters for latency, and the resident set is what matters for hit rate. The D-models file already works this out: DeepSeek V4.1-Flash at Q2 (335 GB) does not fit, and measured decode is 41 tok/s on 1x3090 + 192 GB thanks to DSpark speculation plus an elastic VRAM expert cache. That is the shape of the problem.

**What the survey says we should do, in priority order:**

1. **Do not buy a better predictor first.** The ceiling is 50-72% top-8 recall and everyone hits it. A 70% predictor and an 80% predictor differ by less than the variance between models. Buy the *cache policy* first: FlashMoE's 51% hit-rate gain over LRU is a bigger lever than any predictor improvement in this survey.

2. **Two-tier cache, always.** Live working set in VRAM/RAM, predicted experts in a non-evicting buffer. This is the single structural change with the best evidence behind it, and it makes a bad predictor cheap.

3. **Predict across tokens, not across layers.** MROE's 2.1-3.9x comes from token-level prediction; the layer-level predictors cap out around 1.26x (PreScope). If we only build one predictor, build the token one.

4. **Use speculation as a free predictor.** We already run DSpark (5 tokens per verify pass) on DeepSeek V4.1. The union of experts over those 5 tokens is known before verification, and Nunspark measures 74-80% overlap between consecutive verify passes. That overlap is a prefetch schedule handed to us for free. SpecFit's warning applies: the union grows with draft length, so cap the draft length where the marginal expert transfer exceeds the marginal accepted token.

5. **Budget the read, not the compute.** 158 us compute vs 3 ms load (FlashMoE) is the ratio to beat. On our box it is worse in our favour: a ~1 GB expert at 7 GB/s is ~140 ms. Any replacement policy, even a learned one, fits inside that. There is no reason to run LRU because it is cheap.

6. **Per-layer capacity, not global.** Every system here allocates a fixed number of expert slots per layer (FlashMoE's formula: `(VRAM - size_non_expert) x total_experts / size_expert`). Do the same. A global LRU across layers is thrashed by the layer cycle.

**What I did not find.** No paper reports a predictor that beats ~72% top-8 recall on a modern (2025-2026) MoE with a published methodology. No paper reports end-to-end tok/s on *our exact* hardware (40 GB split VRAM across two different GPUs, which is an unusual configuration that most papers avoid). And no paper measures the interaction between speculative decoding and cache replacement policy, which is the combination we actually care about: SpecFit and Nunspark each do one half, nobody does both.

**Risk to flag.** The 2.1-3.9x (MROE) and 10x (ExpertFlow) speedups are against *offloading baselines*, not against a well-tuned LRU cache with a two-tier buffer. Read them as "prediction beats no prediction," not as "prediction gives you 3x."

---

## Sources

| Paper | arXiv / venue | Key number |
|---|---|---|
| Pre-gated MoE | 2410.07125, ICLR 2025 | 50% top-8 (linear), 70% (2-layer MLP) |
| PreScope | 2605.22052 | 50.7% prefetched, 71.4% cache-served, 1.26x |
| Colibri | 2601.14274 | 71.6% top-8 recall |
| MROE | 2509.23638 | 2.1-3.9x speedup, token-level student predictor |
| ExpertFlow | 2410.17954, DAC'26 | 93.72% memory cut, up to 10x throughput |
| FlashMoE | 2601.17063 | +51% hit rate over LRU/LFU, 2.6x speedup, 158 us vs 3 ms |
| MoE-Beyond | 2601.17063 | learned edge predictor, 50-70% recall |
| PRED-MoE | 2510.26535 | prefetch on predicted experts |
| SpecMD | 2606.28823 | prefetch distance vs accuracy tradeoff |
| DraftExpert | 2607.24434 | non-blocking prefetch from draft tokens |
| SpecFit | 2610.15417 | expert union cost of draft length |
| Limits of Speculation | 2609.22156 | union bound on speculation |
| Less Experts, Faster Decoding | 2607.12696 | cost-aware draft length |
| Nunspark | github/sharma-open-source | 74-80% overlap between verify passes |
| LayerScope | 2602.01814 | cross-layer scheduling, multi-batch |
| Pipit | zenodo 24144908 | placement-first, 71.6% recall baseline |
| InferSSD | llama.cpp fork | router 1-2 layers ahead, 763B on 8 GB VRAM |