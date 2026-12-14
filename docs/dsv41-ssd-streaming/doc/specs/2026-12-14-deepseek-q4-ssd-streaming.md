# DeepSeek V4.1-Flash UD-Q4_K_XL on one 3090: a measured baseline, then an SSD expert tier in llama.cpp

**Goal:** produce the first measured decode, prefill and three-stream numbers for DeepSeek
V4.1-Flash `UD-Q4_K_XL` on `ai-research` from unmodified upstream llama.cpp, and a fork plan
whose every phase is gated on those numbers rather than on estimates.
**Amend-grant:** none
**Engine:** waves

## Problem

The prior work in this directory decided the engine twice on paper and measured nothing. It
picked vLLM, revised to Strata, and both are dead on this hardware: vLLM cannot start this
model on SM86 (sparse MLA backends test compute major 9 or 10, experts must be fp4 or fp8,
`vram_minimum_gb: 614`), and Strata removed this model's support after 0.2.13 while its
DeepSeek path ignores `--parallel`. `journal/04-vllm-recheck.md` and
`journal/03-external-context.md` carry the evidence. So the first task is not a design, it is
a number.

Upstream `ggml-org/llama.cpp` at `db5c8a0` is the base because it is the only engine that
runs `LLM_ARCH_DEEPSEEK41` on this GPU today, and because the expert tier this project set out
to build already ships in it: `--moe-cache-mib` with a per-layer device slot map, ClassLRU,
and O_DIRECT reads into a 64 MiB pinned staging ring per GPU when mmap'd experts exceed 1.2x
available RAM (`docs/moe-cache.md`). What it does not have is a disk-backed host cache
(PR #33248, open, `mergeable_state: blocked`), layer-major prefill for a model larger than RAM
(thecodacus #22), or dynamic expert re-election (thecodacus #20). Those are the port
candidates, in that order, in `journal/07-forks-and-prs.md`.

Two structural facts fix the shape of the work.

**Bandwidth.** Routed experts are 288.8 GB at 4-bit, 6 of 384 per layer over 40 layers, 18.8 MB
each: 4.51 GB of expert bytes per generated token with no cache hit. The box has 24 GB of VRAM,
24.5 GB of RAM and a Gen5 9100 Pro measured at 9.67 GB/s random 3 MiB (`journal/08-fio.md`), so
the drive alone permits about 2.14 tok/s cold at Q4 and everything above that must come from
hit rate, RAM, or fewer reads. QD1 equals QD32 at 3 MiB, so queue depth buys latency hiding
and not bandwidth.

**Prefill duplication.** For DSV4 compressed KV, `get_can_shift()` is hard-coded false
(`src/llama-kv-cache-dsv4.cpp:1573-1577`) and the server therefore refuses `--cache-reuse` and
context shift at startup. Reuse is exact-prefix, slot-affine only, so three sessions sharing a
system prompt prefill it three times, and every prefilled token re-reads its expert set from
SSD. Cross-slot cell sharing is excluded from both competing upstream PRs by architecture name,
because the compressed rows are position-derived and a shared cell cannot be shifted by either
owner (`journal/07-forks-and-prs.md`).

The stated target of 100 tok/s on three streams is not reachable on this box at any engine:
three such streams need about 1.35 TB/s of effective expert bandwidth against 9.67 GB/s of
drive. Choice A from the questionary stands: keep 100 tok/s aggregate as the goal, and report
the shortfall mechanism by mechanism rather than redefining success. The falsifier the prior
work set for the drive assumption passed, so the arithmetic below is sound; what is missing is
measurement.

## Acceptance criteria

Drafted from the design, no ticket rows:

- [ ] 1. `llama-server` loads `UD-Q4_K_XL` from the 9-shard pack and answers a 512-token prompt
  with a non-empty completion, with dense weights on the 3090 and routed experts in the mmap'd
  GGUF. in-scope
- [ ] 2. The single-stream decode rate for the defined workload is recorded together with the
  expert-cache hit counter and SSD bytes read for the same run. in-scope
- [ ] 3. Three concurrent sessions over the defined workload all complete, each reporting its
  own decode rate, the aggregate rate, and per-session time to first token. in-scope
- [ ] 4. A second turn on an existing session reports a non-zero reused-prompt-token count, so
  slot affinity is proven rather than assumed. in-scope
- [ ] 5. The measured single-stream rate is reconciled against the drive-only ceiling table,
  with the gap attributed to hit rate, page cache or prefill overlap. in-scope
- [ ] 6. Which of the Engram table and the DSpark drafter (the model's 8 GB Q8_0, 5-token
  speculative head) ship inside this pack is recorded, and the Phase 1 command line reflects the
  answer. in-scope
- [ ] 7. Random 4 KiB and 3 MiB read figures are re-measured with the drive idle, and the Engram
  read-cost estimate in `journal/08-fio.md` is updated from them. in-scope
- [ ] 8. The fork's go/no-go for Phase 2 is recorded with the Phase 1 number and gate that
  triggered it. in-scope

## Legs

### Leg: ai-ssd-prediction-streaming-poc
branch: dsv41-ssd-streaming
Rules: root only - paths unresolved
scope: AC 1, AC 2, AC 3, AC 4, AC 5, AC 6, AC 7, AC 8
design: `doc/specs`, `doc/plans`, `journal/` and the llama.cpp checkout on `ai-research` at
`/opt/llama.cpp`. Host-owned tree, no worktree contract: the working directory is untracked
inside the `/home/zander/Workspace` git root and the engine checkout is remote.

## Design

### Venue

One box, fixed: VM `ai-research` (PVE vmid 114, `100.76.116.39`), one RTX 3090 24 GB SM86,
24.5 GB RAM, 9100 Pro passed through as `nvme0n1p2`, model at `/opt/models`, engine at
`/opt/llama.cpp` (upstream `db5c8a0`), CUDA 12.9 at `/usr/local/cuda-12.9` (the
`/usr/local/cuda` symlink resolves to `/etc/alternatives/cuda`, which has no `nvcc`, so
`CUDACXX` must be set explicitly for CMake). PVE is off limits: no virtio queue changes, no
host tuning.

### Build

`cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_CURL=ON
-DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF`, then `cmake --build build-cuda -j 8`. Unmodified
upstream, so the baseline number is attributable to the engine and not to us.

### The workload, so that phases are comparable

One prompt shape used for every phase, defined here rather than improvised per run:

| Parameter | Value |
|---|---|
| System prompt | 8192 tokens, byte-identical across the three sessions |
| Per-session user turns | 4 |
| Output per turn | 256 tokens |
| Context per slot | 16K (`-c 49152` with `-np 3`, KV not unified) |
| Concurrency | 1 (single stream) and 3 (`-np 3`) |

Metrics per run: time to first token, decode tok/s per session, aggregate decode tok/s,
expert-cache hit rate, SSD bytes read, host RAM free. The 8192-token system prompt is chosen
because it is the smallest length where slot-affine prefix reuse is visible while leaving KV
inside RAM; a 24K variant is a follow-up, not the baseline.

### Phase 1: flags only, no code

```
-ngl 99 -cmoe -ot 'ffn_exp_embd=CPU' --moe-cache-mib <fit> --moe-cache-cpu-share 4 \
-np 3 -c 49152 --cache-ram 8192 --slot-prompt-similarity 0.5 \
--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 \
--spec-ngram-mod-n-max 64
```

`<fit>` is not guessed: the 16-token load smoke runs first and its log prints the buffer sizes,
and `<fit>` is whatever remains after dense weights and KV. The measured runs use that value.

`-c 49152` is 16K per slot and not 48K of usable context: `src/llama-context.cpp:441-451` sets
`n_ctx_seq = n_ctx` only when KV is unified, otherwise `n_ctx / n_seq_max`, and unified is the
default only when `-np` is omitted. With `-np 3` stated explicitly, `-c 16384` would have
given each slot 5461 tokens against an 8192-token system prompt, and the workload would have
failed on context rather than on bandwidth. `--cache-ram 8192` rather than `-1` because
"no limit" on a 24.5 GB box lets slot checkpoints consume RAM the mmap needs.

The expert pattern is not a guess either: the loader registers routed experts as
`blk.%d.ffn_gate_exps`, `blk.%d.ffn_down_exps` and `blk.%d.ffn_up_exps`
(`src/models/deepseek41.cpp:212-214`, names in `src/llama-arch.cpp:574-577`), and `-cmoe`
moves exactly those to the CPU buffer. `ffn_exp_embd` is a different tensor: the Engram n-gram
table, read through `GGML_OP_GET_ROWS` (`src/llama-arch.cpp:655,1361`), and the only tensor
the pattern `.*ffn_exp.*` would have matched. Pinning that to CPU is required and pinning it
by accident is not the same as understanding it: at 202.8 GB it must never follow `-ngl` onto
the 3090. Run order: pack-load check (AC 1, 6), single stream (AC 2), three streams (AC 3), a
second turn per session (AC 4), then the reconciliation (AC 5).

### The gates

Each gate is a Phase 1 result compared against a threshold that already exists, so that Phase 2
is either justified or skipped on evidence.

| Gate | Condition | Consequence |
|---|---|---|
| G1 | pack fails to load, or its expert tensors are not `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` | stop, fix the override pattern and the Engram split first; nothing downstream is valid |
| G2 | single-stream decode above 4.0 tok/s, the 4.28 tok/s ceiling row for Q4 at 50% hits rounded down | expert cache is already contributing; Phase 2 starts with speculation and prefill, not with the cache |
| G3 | single-stream decode within 15% of 2.14 tok/s | effectively zero reuse; Phase 2 starts with #33248 (disk-backed host cache) and thecodacus #20 (re-election) |
| G4 | aggregate three-stream rate below 1.5x single-stream | batching is not paying; thecodacus #22 (layer-major prefill, readahead) moves ahead of any cache work |
| G5 | second turn reports zero reused prompt tokens | slot affinity is not working, and `--slot-prompt-similarity` / `--cache-idle-slots` need fixing before any sharing work starts |

Phase 2 contents after the gates: #33248 plus the #34635 buffer-type seam for a
disk-backed tier; thecodacus #22 for layer-major prefill, `GGML_SCHED_READAHEAD` and
`--weights-in-ram`; #20 for dynamic re-election; #34318 as the `--moe-cache-fit` auto-tuner.
Ordering among them is decided by G2 through G4, not by preference, but the port cost is
measured and not guessed: against `db5c8a0`, #33248 applies with zero rejected hunks, #34318
rejects only a `docs/moe-cache.md` hunk, and thecodacus #22 rejects 46 hunks across the ggml
allocator and the memory classes (`journal/09-prep.md`). #33248 and #34318 are therefore
cherry-picks, and #22 is the only real port.

### Cross-slot KV sharing is not in the first plan

It is the one change that would make three concurrent agent sessions cheap rather than
merely parallel, and it is a research problem on the DSV4 compressed cache: position-derived
row metadata, four sub-caches and three mirrors fanned out by `seq_cp`, and a wrong-output
failure mode that upstream cites by name. It is deferred, not rejected, and G5 decides whether
it is entered at all.

### RAM budget, stated because it is the most likely silent failure

24.5 GB must cover part of a 500.7 GB mmap'd file, the 64 MiB O_DIRECT staging ring, KV for
`-np 3` at 16K, and the server's own footprint. Dense weights are 16.8 GB and live in VRAM,
not here. If the page cache thrashes, the run reports single-digit tok/s at low drive
utilisation, which is distinguishable from a bandwidth wall (drive saturated) and from a
compute wall (GPU busy at low I/O). Every Phase 1 run records drive throughput and GPU
utilisation for exactly this reason.

## Errors and edge cases

- `hf download` leaves partial shards under `.cache/huggingface/download/`; a complete shard is
  a `.gguf` at its final path. Nine such files are required before any run.
- Upstream may reject the third-party pack: unsloth tensor names are the risk, and the fallback
  is an `-ot` pattern derived from `gguf-dump` output rather than a new quant.
- If the Engram table is inside the pack, its 202.8 GB is part of the 500.7 GB and must be
  pinned to CPU by `-ot 'ffn_exp_embd=CPU'`; without that flag `-ngl 99` tries to place it on
  the 3090 and the load fails on a 24 GB card. If it ships separately, the loader's Engram
  metadata may be absent and the model may refuse to load at all, which G1 catches.
- Upstream reads Engram metadata itself (`src/models/deepseek41.cpp:84-107`: token map,
  primes, offsets, per-layer hash constants), so Engram is supported rather than bolted on.
- The download ran during the first `fio` pass, so those figures are a floor. AC 7 re-measures.
- CUDA 12.9 needs `CUDACXX=/usr/local/cuda-12.9/bin/nvcc`; the CMake default fails with
  "No CMAKE_CUDA_COMPILER could be found".

## Tests

- AC 1, 6: load the pack, then `llama-cli -m <shard 1> --no-warmup -p "hello" -n 16` and a
  `gguf-dump` listing that answers which tensors exist.
- AC 2, 3, 4: `llama-server` plus a small script that issues the defined workload on one and
  three connections, reads `/metrics`, and records TTFT, decode rate, hit rate and bytes read.
- AC 5: arithmetic over the recorded numbers against the ceiling table in `journal/08-fio.md`.
- AC 7: the two `fio` commands already recorded in `journal/08-fio.md`, with the download
  stopped.
- AC 8: the gate table above, applied to the recorded numbers.

## Documentation impact

- Feature or user-facing: none. This is measurement and a fork plan for a research box.
- Materially amended: `HANDOVER.md`, which still states Strata as the engine and 60 layers for
  a 40-layer model; it gains a supersession note naming `journal/02-research-inventory.md` and
  the engine decision here.
- Materially amended: `journal/00-index.md`, whose table names `04-fio.md` and
  `05-baseline-results.md` while the files are `08-fio.md` and an unwritten baseline entry.
- Derived or memory invalidated: the project memory notes recording vLLM and then Strata as the
  chosen engine are both superseded by llama.cpp.

## Out of scope

- Any change to PVE or host tuning. The NVMe is passed through at Gen5 x4 as a real PCIe
  device, so there is no virtio queue to tune; the 20,412 IOPS first-pass figure was taken under
  concurrent download writes and is re-measured by AC 7 rather than treated as a constraint.
- Cross-slot KV cell sharing for DSV4, deferred behind G5.
- Serving this model to real users, an HTTP front end, or any agent integration.
- Quant changes. `UD-Q4_K_XL` is fixed by the task; Q2 and IQ1_S appear only as ceiling rows.
- Engram-based n-gram acceleration as a feature, beyond costing its reads.
