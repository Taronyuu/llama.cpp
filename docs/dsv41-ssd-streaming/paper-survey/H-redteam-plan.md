# Red team: the plan, the arithmetic, and what the evidence actually supports

Adversarial pass over A-G plus `HANDOVER.md`. Read 2026-12-09. Nothing built or run.
Every number below is recomputed from the files, not quoted from them.

---

## 1. Verdict in one paragraph

The plan is well researched and it is pointed at the wrong bottleneck. Seven documents
agree that the drive is slow and that the cache is the thing to tune, and five of them
carry a measurement that says the real lever is **read concurrency, not cache policy and
not a second drive**. 1bit's oracle result (all of a token's expert reads in flight at
once is 1.4-4.8x faster from the same bytes) is the single most load-bearing number in the
set, and nobody turns it into a plan item. F9 (prefix pinning) is a 3-5 day experiment
whose own evidence says it loses; F8 (striping) needs a purchase and two to three weeks
and only pays if the latency-bound hypothesis holds; FlashMoE's +51% is a hit-rate gain
on a workload shape nobody here has. The plan should start with the concurrency curve on
the drive you already own, because that one measurement decides whether F8, F9 and the
whole SSD-streaming premise are worth anything.

There is also a version collision that nobody has noticed: `HANDOVER.md` picks **Strata**
as the engine, `G` recommends **InferSSD**, and `E`'s audit says Strata **dropped**
DeepSeek V4.1 at 0.2.13 while `HANDOVER` cites 0.2.4/0.2.5 as the release that added it.
Three documents, three different engines, and the engine question is the one the plan is
supposed to settle.

---

## 2. The arithmetic, checked

Cost per 1M tokens at 500 W and $0.30/kWh is `$0.15/h / 3600 s = 4.167e-5 $/s`, so
**$/1M = 41.67 / tok/s**. D's own table is internally consistent: 41 tok/s gives $1.02,
120 tok/s gives $0.35, both correct to the cent. The formula is right. The inputs are not.

### 2.1 The 41 tok/s number does not survive a bandwidth check

D's headline: DeepSeek V4.1 Flash Q2 at **41 tok/s on 1x3090 + 192 GB RAM**, sourced to a
single Reddit post (u/musicurgy, r/LocalLLaMA).

Bandwidth needed at 41 tok/s, using D's own 5.6 GB of active bytes per token:
`41 x 5.6 = 230 GB/s`. The box has 90 GB/s of RAM and 7 GB/s of drive. 230 is 2.5x the
RAM ceiling. So the number is only reachable if something amortizes the bytes, and the
only thing that does is **MTP/DSpark speculation**.

Model it with no speculation and no cache, using the residency fractions:

| tier | share of 335 GB | active bytes from it | time at that tier's bandwidth |
|---|---|---|---|
| VRAM (3090) | 24/335 = 7% | 0.39 GB @ 936 GB/s | 0.42 ms |
| RAM | 192/335 = 57% | 3.19 GB @ 90 GB/s | 35.5 ms |
| SSD | 119/335 = 36% | 2.02 GB @ 7 GB/s | 288 ms |
| **total** | | | **324 ms = 3.1 tok/s** |

To reach 41 you need a 13x improvement over the no-cache floor. Speculation at 2.5x gets
you to 7.7. A cache that converts 70% of SSD reads into RAM hits gets you to 8.2. Neither
alone nor stacked reaches 41 on this arithmetic. The number is reachable only if the
*active set per token is far smaller than 5.6 GB*, which is what MTP plus a strong cache
together would do. That is plausible. It is also unmeasured, and D presents it as a
measurement.

**Correction: 12-25 tok/s, midpoint 18, is what the bandwidth supports on 128 GB RAM.**
D's 192 GB is the giveaway: their box holds 57% of the model in RAM, ours holds 38%. Our
hit rate is structurally worse.

The corroborating anchor agrees with me. `HANDOVER.md` reports Strata measured at
**26.4 tok/s** on a 3090 with 126 GB RAM and a 103 GB pinned expert cache, and **7.89
tok/s with RAM off**. SGLang measured **14 tok/s** on DeepSeek-V4-Flash (137 GiB experts,
16 GB card, 62 GB RAM). Three independent measurements cluster at 14-26. The 41 is the
outlier by 1.6-3x.

### 2.2 The Qwen 40-80 tok/s estimate is also optimistic, and it hides a hard threshold

Same treatment, 6B active at Q4 = 3.6 GB/token, 40 GB VRAM, 128 GB RAM.

Realistic VRAM expert budget: not 40 GB. Attention, dense layers, KV cache and the 26.8 GiB
per-layer token embedding table (E) all take a cut. Call it **25 GB of experts, 35% of the
71.7 GiB routed set**.

| hit rate on the SSD tier | VRAM share | RAM share | SSD share | tok/s |
|---|---|---|---|---|
| 50% | 35% | 50% | 15% | 12 |
| 80% | 35% | 45% | 20% | 15 |
| 95% | 35% | 55% | 10% | 26 |

To reach 40 tok/s you need 25 ms per token, i.e. **144 GB/s of effective expert bandwidth**,
which is 1.6x the RAM. That requires >60% of active bytes to come out of VRAM, which
requires the hot 35% to capture more than 60% of routing mass. C's skew data (10-20x per
expert on Qwen3-235B) says that is possible. It does not say it is.

**Correction: 20-45 tok/s, midpoint 30, is the defensible band.** D's 40-80 is the upper
half of a range whose lower half is what the bandwidth supports.

The threshold nobody wrote down, and it is the most useful number in this report:

> **Promoting an expert through PCIe costs 3.2x more than reading it from RAM.**
> 1 GB over PCIe 4.0 x16 at 28 GB/s is 35.7 ms; the same 1 GB from RAM at 90 GB/s is
> 11.1 ms. On the 4060 Ti at x8 (14 GB/s) it is 71 ms, **6.4x worse**.

So promotion only pays when the expected reuse exceeds 3.2 (3090) or 6.4 (4060 Ti). Below
that, read from RAM directly and never promote. This is a design rule with a number, and
it is the rule that decides whether the VRAM cache is worth building at all. It appears in
none of the seven files.

### 2.3 Two arithmetic slips that change conclusions

**B, section 4: "a ~1 GB expert at 7 GB/s is 140 ms."** Wrong by ~50x. 763B over 40 MoE
layers x 384 experts = 49.7M params per expert; at 2.8 bpw that is **17.4 MB**, and
`HANDOVER` independently says 18.8 MB. At 7 GB/s that is **2.5 ms**, not 140 ms. The
conclusion survives (2.5 ms load against 158 us of compute is still a 16x ratio, so
"any policy fits inside the load latency" holds), but the margin is 16x, not 20x, and the
argument was written against a number that is wrong by two orders of magnitude.

**A, section 1: "a 16B-active model's per-token expert fetch (~0.3-0.6 GB at Q4)."** Also
off. 16B x 0.6 bytes = 9.6 GB. Even 6B active is 3.6 GB. 0.3-0.6 GB is neither.

**C, section 3: "3.7 ms of all-to-all against a 10-30 ms step" then "all-to-all vanishes
into the noise."** 3.7/20 = 18%. That is not noise, that is a fifth of the step. C states
both and does not reconcile them.

---

## 3. Contradictions, ranked by how much they cost

**C1. Three engines, three documents.** `HANDOVER` section 10 decides on Strata and calls
vLLM the fallback. `G` section 5 decides on InferSSD and calls SGLang the stronger paper.
`E` says Strata 0.2.13 **dropped** DeepSeek V4.1 while `HANDOVER` says 0.2.4/0.2.5 **added**
it. Either the version numbering is wrong or the support was added and removed. This is the
first thing to settle, because every other recommendation is engine-specific.

**C2. The recommended engine has no speculation.** `E`'s matrix: InferSSD has **no F4
(draft union) and no F5 (MTP)**. `G` recommends InferSSD anyway, on the grounds that it is
the only engine where DeepSeek and the SSD tier are both live. But section 2.1 above shows
that the 41 tok/s claim *requires* speculation to be arithmetically possible. The engine
G picks cannot produce the number G is building the case on. Magnitude has F4+F5 and the
best residency module, and is rejected for thin docs and unproven two-GPU support. That is
a documentation objection against a bandwidth argument.

**C3. F9's own evidence contradicts F9.** G quotes both direct measurements: static pinning
loses to LRU at 59.2% vs 65.9% (Cacheable by Design) and 57% vs 74% (oracle, 2608.12103).
G's pro-F9 case is then an *inference*: "the same argument run backwards says two turns of
one prompt should have near-identical expert sets. That inference is mine, not the paper's."
Then G argues the weak evidence is "a reason to do it, not a reason to skip it". That is
rhetoric, not evidence. E independently reports that 1bit's policy sweep found **no
classical policy beats shared LRU by more than 2.4 points**, W-TinyLFU 13 points worse, and
that "the missing 7-22 points are in the future routes, which only a predictor can see."
Two sources say the policy lever is exhausted.

**C4. The concurrency result is in the files and is not in the plan.** 1bit's oracle: one
layer's 1-2 misses in flight pays the drive's loaded latency; all of a token's reads in
flight together is **1.4-4.8x faster from the same bytes**. E's PR #644 exists because a
serialized QD=1 read per layer was the cold-tail bottleneck before it was fixed. G quotes
both and then recommends F9, which changes *what* is read and not *how many reads are in
flight*. The cheapest 2x in the whole evidence base is a scheduler change and it is not a
plan item.

**C5. F's long-context selling point is undercut by the runtime.** F's argument for
DeepSeek over Qwen is 1M context and 262K. F also reports the acrogenesis run **caps
context at 16K**, and D's own table puts the sybil numbers at 19-27 tok/s at 262K. So the
capability is in the model and not in the box.

**C6. Two arXiv id collisions.** B lists FlashMoE as 2601.17063 *and* MoE-Beyond as
2601.17063. B lists ExpertFlow as 2410.17954 in its sources table and 2510.26730 in A.
At least one id in each pair is wrong.

**C7. D and G are answering different questions and never say so.** D optimizes $/token for
this box and concludes "run Qwen resident". G optimizes the PoC's research question and
concludes "run DeepSeek and build F9". Both are defensible. Nobody states that they are
two projects, and the plan reads as one.

---

## 4. Is F9 the right first move?

**No. And neither is F8, and neither is FlashMoE.**

The question as posed offers three candidates. All three are downstream of a measurement
that has not been taken.

- **F9 (prefix pinning)** is 3-5 days and its own two measurements say it loses on its own.
  G's saving grace is the stacking argument, which is real but is a reason to do it *third*,
  after the harness exists. G's own kill criterion ("under two points, dead end") is the
  right criterion, and it is a reason to run it cheaply, not first.
- **F8 (striping)** needs a second drive and 2-3 weeks, and its +20-60% estimate is
  conditional on the workload being latency-bound. G says "it is, at 25-50% residency".
  That conditional is the whole plan, and it is asserted rather than measured.
- **FlashMoE's +51%** is a hit-rate gain measured on a desktop with a real GPU, against
  LRU/LFU baselines. E's sweep says the classical-policy ceiling here is 2.4 points. The
  +51% is not transferable to a box where the policy axis is already flat.

The lever underneath all three is **read concurrency**, because that is the one axis with a
measured 1.4-4.8x and no hardware purchase. It is also the prerequisite: you cannot evaluate
F8 or F9 until you know the shape of the QD curve.

Corrected order:

1. **Read-concurrency curve** (one day, no purchase). Sweep in-flight expert reads per
   layer from 1 to 32. Decides everything below.
2. **F8 striping**, *if and only if* step 1 shows >= 2x. Two drives double the in-flight
   parallelism, which is exactly the lever step 1 identifies.
3. **F9 prefix pinning**, always, because it is 3-5 days and it is the only thing that
   helps the repeated-context workload. But run it against the step-1 harness, not before it.
4. **Stacked replacement (FlashMoE / LCNU)** last, because the policy axis is measured flat.

---

## 5. The one experiment

**Setup.** This box, one 3090, the existing Gen5 NVMe, no purchase. Two models:
Qwen3.8-Flash-Next Q4 (resident) and DeepSeek V4.1 Flash Q2 (streamed). Three cache
configs each: no VRAM cache, 25 GB VRAM cache, 25 GB VRAM cache with all of a token's
misses issued in one batch. Sweep the in-flight read depth 1 / 4 / 16 / 32 on the streamed
model. Record tok/s, hit rate, and drive bandwidth at each point. One day of compute, no
code beyond a flag.

**Pass/fail.** The pass condition is the *slope* of the concurrency curve, not the
absolute tok/s:

> If going from in-flight depth 1 to in-flight depth 16 yields **>= 1.4x** decode tok/s on
> the streamed model, the workload is latency-bound and the drive is the bottleneck.
> If it yields **< 1.4x**, it is not.

**Three outcomes.**

1. **>= 2.0x.** The drive is the bottleneck and concurrency is the lever. Buy the second
   drive, do F8, and the PoC's premise holds. Expected: 18 -> 30+ tok/s on DeepSeek.
2. **1.4-2.0x.** Latency-bound but modest. No hardware purchase. The win is in the
   scheduler and in F9. Budget the two weeks against those, not against striping.
3. **< 1.4x.** The drive is not the bottleneck. Then **90 GB/s of RAM is the wall**, the
   SSD tier is decoration, and the answer is Qwen resident plus a bigger RAM stick, not a
   new engine. This is the outcome the plan is least prepared for and the one that would
   invalidate the most work.

---

## 6. Decision table

Model x workload, on this box (40 GB VRAM, 128 GB RAM, one Gen5 NVMe at ~7 GB/s random).
Costs at $0.15/h.

| Model | Workload | Expected tok/s (corrected) | $/1M | Verdict |
|---|---|---|---|---|
| Qwen3.8-Flash-Next Q4 (111 GB) | chat, repeated context | 35-45 | $0.93-1.19 | **Run this.** Fits resident, best $/token, no drive dependency |
| Qwen3.8-Flash-Next Q4 | one-shot code | 20-30 | $1.39-2.08 | Acceptable, but hit rate is the whole story. Measure before committing |
| Qwen3.8-Flash-Next Q4 | 16K+ prefill | prefill-bound | n/a | Fine. Layer-major streaming already handles it |
| DeepSeek V4.1 Q2 (335 GB) | chat, repeated context | 15-25 | $1.67-2.78 | **Only if concurrency step passes.** Needs MTP to be credible |
| DeepSeek V4.1 Q2 | one-shot | 10-15 | $2.78-4.17 | Poor. The cache has nothing to key on |
| DeepSeek V4.1 Q2 | 262K context | 19-27 (sybil, 190 GB RAM) | $1.55-2.19 | The capability exists, the box may not deliver it |
| DeepSeek V4.1 Q2 | 4 concurrent | 19-27 aggregate (sybil) | $1.55-2.19 | Concurrency is the binding constraint, not RAM or the drive |

The two rows that matter: **Qwen resident at 35-45 tok/s costs $0.93-1.19 per 1M and needs
nothing bought.** That is the floor the whole PoC has to beat, and nothing in A-G beats it.

---

## 7. Five load-bearing claims, ranked

| # | Claim | Source | Confidence | Falsified by |
|---|---|---|---|---|
| 1 | **41 tok/s** DeepSeek V4.1 Q2 on 1x3090 + 192 GB | D, one Reddit post | **Low** | A controlled run on 128 GB giving < 25 tok/s. The bandwidth arithmetic already says 12-25 |
| 2 | **Read concurrency gives 1.4-4.8x** from the same bytes | 1bit oracle, via E and G | **Medium-high** | A QD curve on our drive that is flat. This is the experiment in section 5 |
| 3 | **Qwen Q4 gives 40-80 tok/s** here | D, explicitly "scaled, unverified" | **Medium** | A VRAM-tier hit rate below 50%. Bandwidth says 20-45 |
| 4 | **Static pinning loses to LRU** | G, two papers, both measured | **High** | A prefix-keyed measurement. Nobody has run one |
| 5 | **The drive does 7 GB/s random 3 MiB** | brief, A, D | **Medium** | A `fio` run at QD=32 on the 9100 Pro giving < 4 GB/s. `HANDOVER` already asks for this and it has not been run |

Claim 1 is the one to attack first. It is the number the cost table is built on, it has one
source, and it is the only claim in the set that a bandwidth calculation actively
contradicts.

---

## 8. What I would do differently

1. **Run `fio` before anything else.** Half a day, no code, and it settles claim 5 and the
   whole premise. `HANDOVER` asks for it in Phase 0 and nobody has done it.
2. **Settle the engine in one document.** Strata or InferSSD or Magnitude, with the version
   conflict (C1) resolved, before any feature work. Three documents currently disagree.
3. **Make the concurrency curve the Phase 0 gate**, not the Strata `--parallel` gate. The
   concurrency gate is about batching; the concurrency curve is about the drive. The second
   one decides whether the project is worth doing.
4. **Drop the 41 tok/s number or source it properly.** Right now the cost table rests on it
   and it is a Reddit comment.
5. **Write down the PCIe break-even.** Promote only above 3.2x expected reuse on the 3090,
   6.4x on the 4060 Ti. That single rule decides the VRAM cache design and it is in none of
   the seven files.
6. **Treat C2 as a blocker, not a footnote.** The engine G recommends has no MTP, and the
   headline number G is defending needs MTP. Pick the engine that can produce the number.

---

## 9. Confidence

Everything above is recomputed from A-G and `HANDOVER.md`. The bandwidth arithmetic in
sections 2.1, 2.2 and 2.3 is mine and is checkable. The corrected tok/s bands are my
estimates from that arithmetic, not measurements. The experiment in section 5 is designed,
not run.

Not checked: whether Strata 0.2.13 actually dropped DeepSeek V4.1 or whether the version
numbers in C1 are simply misquoted; whether the six public trace datasets contain a shape
close enough to DeepSeek V4.1 Flash's 384-expert top-6 routing to use directly; whether
Magnitudedev's two-GPU support is real (G flags it, nobody has tested it).