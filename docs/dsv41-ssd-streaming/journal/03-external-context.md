# 03 - External context: engines, packs, and where the target breaks

Every claim carries its provenance: `[DISK]` means read this session from a real clone on
`ai` (`~/strata-0.2.4`, `~/strata` 0.1.45, `~/llama.cpp` at `ad8d82199`); `[DIGEST]` means
quoted from an earlier session's note in this repo, which did fetch the source.

## MFlashKV (the MiniMax blog) and what transfers

An I/O library, not an engine. It reads and writes named 4 KiB blocks on a raw NVMe device,
with a GPU warp driving the I/O over RoCEv2 RDMA so data lands in VRAM with no host bounce
buffer. The intelligence is in MiniMax's sparse attention, which predicts the 4 KiB KV
blocks two layers ahead so the read hides behind compute.

Hard constraints: validated on Hopper (SM90) with a ConnectX-6/7 NIC and GPUDirect RDMA.
The 3090 is SM86 with ~256 MB BAR1, which rules out GPUDirect Storage into VRAM entirely.

Three things transfer to expert weights: 4 KiB read granularity, **two-layer lookahead** as
the measured sweet spot, and the pattern of the engine owning a raw block map. None is new:
Strata, InferSSD and 1bit all do the same. The transport win is unavailable on this box, so
every miss bounces through host RAM regardless.

## Packs: what exists, and what the engine accepts

| Pack | Size | Experts |
|---|---|---|
| unsloth `UD-Q4_K_XL` (what we are downloading) | 500.7 GB, 9 shards | Q4_K |
| unsloth `UD-Q2_K_XL` | 335 GB | ~2 bpw |
| unsloth `UD-IQ1_S` | 233 GB | ~1.75 bpw |
| ISTA-DASLab `IQ2_XXS` | 138 GB + 111 GB Engram = 257 GB | 2.00 bpw |
| ISTA-DASLab `IQ2_XS` | 155 GB + 111 GB Engram = 274 GB | 2.25 bpw, KL 0.107, ppl +7.3% |
| unsloth `UD-Q8_K_XL` | 508.4 GB | MXFP4 experts, rest BF16 |

Strata's dsv41 packer accepts the three ISTA sets and `UD-Q8_K_XL`, and its expert kernels
name MXFP4 and trellis (TQK4-TQK7). **A `UD-Q4_K_XL` DeepSeek set is not in the list**, so
the Strata leg is a kernel port, not a config.

## Strata, read directly

- Two engine packages: `engine/` (Qwen) and `engine-dsv41/` (`strata-dsv41`, ported from
  Project Maya's `maya-ds4`).
- **Concurrency does not exist on the DeepSeek path.** Verbatim: "Not in this version:
  several requests at once (`--parallel` is ignored with a warning)".
- Measured prediction gain on the SSD path, its own tuning table: "About half of the SSD
  reads were predicted; mean +14% (6.9 -> 7.9 tok/s)". That is the measured value of the
  exact lever this project wanted to build around.
- `STRATA_LOOKAHEAD=0` disables it; `STRATA_LOOKAHEAD_K` sets experts per token (default 10).
- The drafter costs "7 GB of the graphics memory" before it buys anything.
- RAM floor: "Under about 40 GB of RAM it is untested and slow".
- Dense weights need about 16 GB of a 24 GB card before any expert is cached.
- 0.2.13+ is reported `[DIGEST]` to have removed the model entirely.

## SGLang Paged Experts, the only shipping engine measured on this model family

Keeps K of E experts in a VRAM table, all E in pinned host memory, optional disk tier with
O_DIRECT and several reads in flight. LRU decided on the GPU inside the CUDA graph. Lookahead
k=1, 3 experts per layer, softmax-topk routers only.

Measured: DeepSeek-V4-Flash (137 GiB of experts), RTX 5070 Ti 16 GB, 62 GB RAM, 45 GB host
budget: **about 14 tok/s decode**, 8.5 s TTFT for a 1.5k prompt on PCIe 5.0 NVMe.

Structurally incompatible with two thirds of this project: **speculative decoding is refused
at startup** on that path, and so are TP/EP/DP and fused shared experts. Single GPU only.

## llama.cpp, read from the clone

Upstream (2026-07-13) has `LLM_ARCH_DEEPSEEK4`, so the architecture is supported. Flags
that matter, verbatim from `common/arg.cpp`:

- `-ot, --override-tensor "<pattern>=<buffer>"`, `-cmoe/--cpu-moe`, `-ncmoe/--n-cpu-moe N`
- `--spec-draft-override-tensor`, `--spec-draft-n-cpu-moe` for the draft model separately

Newer than our clone `[DIGEST]`: `--moe-cache-mib` keeps recently and repeatedly used
experts of host-resident MoE layers in a device buffer, `--moe-cache-cpu-share F`, and the
policy is ClassLRU (one LRU list per frequency class, CRF decayed with a token half-life,
retained across evictions). When unpinned mmap'd experts exceed 1.2x available memory it
reads them with O_DIRECT into a pinned 64 MiB staging ring per GPU, 8 threads, upload
overlapping the read. `scripts/moe-cache-tune.py` fits upload and CPU speeds.

That combination, mmap over a GGUF plus a GPU expert cache plus O_DIRECT staging, is exactly
the mechanism this project wants, shipping, upstream, with continuous batching.

## The drafter question

- DSpark, the real drafter for this model: 8 GB Q8_0, 5-token guesses. Measured 31 -> 55-69
  tok/s on four R9700. In Strata the Qwen engine notes "Batch windows carry no MTP drafts".
- DFlash2 in this codebase is a Qwen vLLM path, not a DeepSeek drafter. Measured gains
  there: MTP 16-32%, DFlash2 19-35%. Nothing connects it to a 763B MoE.
- Prefetch from a draft: **unbuilt anywhere**. The literature ceiling is 50-72% top-k
  recall. 1bit measured that "the reads per generated token are the same with and without
  MTP, within 0.5%" because each token's experts are read once either way, so drafting is
  latency hiding, not bandwidth saving.
- 1bit's oracle, the useful counterpoint: with perfect lookahead "all of a token's reads are
  in flight together: 1.4-4.8 times faster, from the same bytes". **Read concurrency, not
  prediction, is the lever.**
- CommitMoE: a mispredicted expert transfer costs 13.7-47.6% overhead because transfers
  serialize.

## Other engines, for completeness

- KTransformers: `--kt-num-gpu-experts K`, dynamic expert update during prefill. No SSD tier,
  all experts must fit in DRAM. 20+ tok/s on one 5090 with K=10.
- MoE-Infinity: activation-aware expert cache, pEAM, one-shot prefetch, SSD tier, batch-1.
  Relative speedups only. Its later version adds draft/verify session support.
- Fiddler: sends activations to a CPU-resident expert instead of moving weights, for small
  batches.
- vLLM: `--cpu-offload-gb` is whole-module offload in module order; issue #66368 is the open
  request for expert-aware offload. No per-expert tier.

## Where the target breaks

1. **Bandwidth.** 4.51 GB/token at Q4. 100 tok/s = 450 GB/s. Three streams at 100 = 1.35
   TB/s. Only 3090 HBM (936 GB/s) clears that, and the routed pool is 288.8 GB.
2. **RAM.** 24 GB is below every published run of this model (46-503 GB) and below Strata's
   own "untested" line.
3. **Quant.** `UD-Q4_K_XL` doubles the bytes of the 2-bit packs everyone actually runs, and
   it is not an accepted pack for the one engine that runs the model.
4. **Concurrency.** Not implementable on Strata's DeepSeek path at all.
5. **Drafter as prefetcher.** Measured worth +14% where it already exists, and structurally
   refused in the engine that does the streaming.
6. **Layer count in the prior work is wrong** (60 vs 40), which inflates every per-layer
   prefetch-latency argument by 1.5x.
