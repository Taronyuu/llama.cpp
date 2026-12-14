# 09 - Preparation while the model downloads

Everything here was done before the pack finished, so that Phase 1 runs as one command. It also
records two corrections that would each have burned a run.

## Build

`db5c8a0`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`. Three things the first attempt got
wrong:

1. `nvml.h` is in `cuda-nvml-dev-12-9`, a separate package from the toolkit set; without it
   `ggml-cuda.cu:96` fails to compile.
2. `CUDACXX` must be set to `/usr/local/cuda-12.9/bin/nvcc`. `/usr/local/cuda` is a symlink to
   `/etc/alternatives/cuda`, which has no `nvcc`, so CMake reports "No CMAKE_CUDA_COMPILER".
3. `GGML_CCACHE=OFF`, only to silence the missing-`ccache` warning.

## Correction 1: the expert pattern

The Phase 1 command line was going to be `-ot '.*ffn_exp.*=CPU'`. That is wrong twice over. The
DSV4 loader registers routed experts as `blk.%d.ffn_gate_exps`, `blk.%d.ffn_down_exps` and
`blk.%d.ffn_up_exps` (`src/models/deepseek41.cpp:212-214`, names in `src/llama-arch.cpp:574-577`),
while `ffn_exp_embd` is the Engram n-gram table, read through `GGML_OP_GET_ROWS`
(`src/llama-arch.cpp:655,1361`). The pattern matches the Engram table and no expert at all, so
`-ngl 99` would have been told to place 288.8 GB of experts on a 24 GB card and the load would
have failed. Correct form is `-cmoe` for the experts plus `-ot 'ffn_exp_embd=CPU'` for Engram.

Upstream also reads Engram metadata itself (`src/models/deepseek41.cpp:84-107`: token map,
per-layer hash constants, primes, offsets), so Engram is native to this model, not a bolt-on.

## Correction 2: llama-bench cannot measure this configuration

`tools/llama-bench/llama-bench.cpp` has its own argument parser, not `common_params_parse`. It
understands `-ncmoe` (a per-run list) and nothing else from the MoE cache set: there is no
`-cmoe` and no `--moe-cache-mib`. A `llama-bench` number would therefore be measured without the
expert cache, which is the mechanism under test. Every Phase 1 number comes from `llama-server`
instead, and the model is loaded once and reused for the single-stream and three-stream runs.

## The harness

`bench/bench.py` drives the workload defined in the spec: an 8192-token system prompt built from
repeated rule lines, byte-identical across sessions, then N turns of 256 output tokens at
temperature 0. It reads `timings` from each response and records `prompt_n`, `cache_n`,
`prompt_ms`, `predicted_n` and `predicted_ms`, so prefix reuse (AC 4) is a number rather than an
impression. `prefill_s` is prefill time, not true time-to-first-token; the difference is one
decode step and it is labelled honestly.

`bench/phase1.sh` runs: shard inventory, a 16-token load smoke with `--verbose` (which also
answers whether `ffn_exp_embd` is in the pack), then the server with `-np 3`, then one session
and three sessions against the same loaded model, then GPU and RAM state. Results land in
`/opt/bench/results/<stamp>/`.

`MOE_MIB` defaults to 4096: 24576 MiB of VRAM minus roughly 16.8 GB of dense weights leaves
about 7.7 GiB, and compute buffers for a 512-token ubatch take a chunk of that. KV is not a
factor at this size (890 B/token, so 16K x 3 slots is about 44 MB).

## Port surfaces, measured from the diffs

The seven candidate PRs were fetched as text diffs into `forks/` (`curl <pr>.diff`), not as git
objects. The checkout is a shallow clone (`git rev-list --count HEAD` is 1), and a shallow fetch
of a foreign PR downloads that commit's entire tree, hundreds of MB each, against a model
download already saturating a 387 Mbit cap.

| PR | Files | Added | Surface | Read |
|---|---|---|---|---|
| #33248 disk-backed host cache | 18 | 737 | `llama-moe-cache`, `llama-mmap`, `llama-model-loader`, `llama-context` | port first, contained |
| thecodacus #22 layer-major prefill | 42 | 1936 | `ggml-backend`, `ggml-alloc`, CUDA `getrows.cu`, every `llama-memory-*` and `llama-kv-cache-*`, `models/deepseek41.cpp`, `server-context` | invasive, port second |
| thecodacus #21 ISTA layout | 21 | 1465 | `ggml-cpu/unary-ops`, model loading | needs #22's base |
| thecodacus #20 dynamic re-election | 15 | 627 | cache policy | partly folded into #22, which already adds `--moe-cache-dyn` |
| #34318 `--moe-cache-fit` | 15 | 418 | tuner | cheap insurance |
| #30970 `--slot-attach` | 10 | 441 | KV cache + server | excluded for DSV4 by name |
| #32358 maintainer sharing | 7 | 532 | `llama-kv-cache.cpp` | excluded for DSV4 by name |

#22 already carries `--layer-major`, `--weights-in-ram` and `--moe-cache-dyn`, so it subsumes
part of #20 and its 42-file surface is the honest cost of the prefill work.

## Rebase surface, measured with git apply --check against db5c8a0

The file count above is a proxy. `git apply --check` is the measurement:

| Diff | Rejected hunks | Reading |
|---|---|---|
| **#33248** | **none, applies clean** | a zero-conflict cherry-pick onto master as it stands |
| #34318 | 1, `docs/moe-cache.md` only | the tuner lands with a docs edit; `common/fit.cpp` and `src/llama-moe-cache.cpp` apply |
| thecodacus #22 | 46 | a real port: the ggml allocation and memory-class changes have moved |
| thecodacus #21 | 39 | needs #22 first anyway |
| thecodacus #20 | 24 | partly subsumed by #22 |
| #30970 | 8 | excluded for DSV4 by name |
| #32358 | 10 | excluded for DSV4 by name |

So Phase 2's first step is not a port at all, it is a cherry-pick: the disk-backed host cache is
the one piece of the plan whose code already matches this tree. #34318 follows for free. Only
#22 costs porting time, and it is the one worth the time because nothing upstream does
layer-major prefill for a model larger than RAM.

## Correction 3: the context was going to be too small

`src/llama-context.cpp:441-451`:

```
kv_unified ? n_ctx_seq = n_ctx : n_ctx_seq = n_ctx / n_seq_max
```

and `--kv-unified` is the default only when `-np` is omitted. The plan said `-np 3 -c 16384`, so
each slot would have received 5461 tokens against an 8192-token system prompt: the run would
have failed on context, and the failure would have looked like a model problem. Phase 1 now uses
`-c 49152` for 16K per slot, with KV left non-unified because DSV4 brings its own compressed
cache class and unified KV on it is unverified.

## Still unverified, and what settles it

- Whether the unsloth pack contains `ffn_exp_embd`, and whether its Engram metadata satisfies
  the loader's consistency check. The 16-token load smoke answers both: a missing table loads
  without Engram, inconsistent metadata throws.
- Whether unsloth's tensor names match upstream exactly. Same smoke run.
- The 4 KiB read figure with the drive idle (AC 7). The download owns the drive until it ends.
- Real VRAM left for `--moe-cache-mib`. The load log prints buffer sizes; `MOE_MIB` is sized from
  that rather than from the estimate above.
