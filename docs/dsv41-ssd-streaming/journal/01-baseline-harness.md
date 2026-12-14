# 01 - Baseline: which engine, and how it gets measured

## The engine decision

**Baseline engine: upstream llama.cpp, unmodified, from `github.com/ggml-org/llama.cpp`.**

That is not one of the two options the brief offered, and it is not a preference. It is the
only base that satisfies the three hard constraints at once:

| Constraint | Strata | vLLM | llama.cpp |
|---|---|---|---|
| Runs this exact `UD-Q4_K_XL` GGUF | No: dsv41 packs want ISTA sets or `UD-Q8_K_XL`, expert kernels are MXFP4/trellis | No: no DeepSeek V4.1-Flash, no expert tier | Yes: `LLM_ARCH_DEEPSEEK4`, native GGUF |
| Three concurrent streams | No: "`--parallel` is ignored with a warning" | Yes in principle, no expert tier to run | Yes: `llama-server --parallel N`, continuous batching |
| SSD expert streaming with a VRAM cache | Yes, but no concurrency and removed after 0.2.13 | No | Yes: mmap + `--moe-cache-mib`, ClassLRU, O_DIRECT staging ring |

Strata's own engine is a llama.cpp derivative with a packer in front of it, so the fork is a
choice between a dead branch of ggml and live upstream. Upstream also merges: `-ot`,
`--moe-cache-mib` and the O_DIRECT staging ring are already there, which means this project
starts from a working expert cache instead of writing one.

Two consequences worth stating plainly:

1. The engine the brief leaned toward (Strata) cannot run three streams and may not run the
   quant we are downloading. Pinning `0.2.4` would buy the packer and lose concurrency.
2. The baseline is therefore *stronger* than either offered option, which is what a baseline
   should be. Beating unmodified llama.cpp is the real bar.

Fork target: **`ggml-org/llama.cpp`**. Nothing is forked yet; the baseline builds from a
clean upstream checkout so the number is attributable.

## Baseline configuration

The model is 500.7 GB against 24 GB of VRAM and 24 GB of RAM, so most of it is not resident
anywhere. That is the point: the baseline measures what the naive configuration does.

- `-ngl 99` with `-ot '.*ffn_exp.*=CPU'`, i.e. dense weights and attention on the GPU, all
  routed experts left in the mmap'd GGUF on the SSD.
- `--moe-cache-mib` sized to whatever is left after dense weights and KV. The dense share
  for this model is 16.8 GB of a 24 GB card, so the cache will be small; the exact figure is
  measured, not assumed.
- KV cache at a modest context first (8K), because 24 GB of RAM cannot hold a large KV and a
  large page cache at the same time.
- `llama-server` for the 3-stream run, `llama-cli`/`llama-bench` for the single-stream run.

## What gets measured, and in what order

| Step | Command | Why |
|---|---|---|
| Drive | `fio` random 3 MiB QD32, sequential, QD sweep | Falsifier from `H-redteam-plan.md:264`: below 4 GB/s random, the streaming math is wrong |
| Single stream | `llama-bench` or `llama-cli`, 128 generated tokens, 512 prompt | The headline decode number |
| Prefill | same, 4K and 16K prompt | Prefill is what makes a 3-stream test usable |
| Three streams | `llama-server --parallel 3` plus 3 concurrent `curl` streams | The actual target shape |
| Page cache effect | repeat single stream after a warm run | Distinguishes SSD misses from RAM hits |

Everything runs on `ai-research` with the model on the Gen5 NVMe at `/opt/models`. Nothing
touches PVE or any other box.

## Results

Filled in `04-fio.md` and `05-baseline-results.md` when the numbers exist.
