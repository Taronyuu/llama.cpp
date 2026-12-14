# PLAN - DeepSeek V4.1-Flash UD-Q4_K_XL on one 3090

This is the entry point. Everything needed to pick this up cold is here or one pointer away.
Read this first, then `journal/10-product-roadmap.md` for phase detail, then the phase spec named
below. Do not re-derive the engine decision or the hardware survey: both are settled and the
evidence is cited.

Last updated 2026-12-14. Status: P1 built and waiting on the model download.

This file is kept current at every step, not at phase boundaries (see `AGENTS.md`). Its Status
log at the end records what changed and when; the sections above it always describe the present.

## 1. The absolute goal

**100 tokens per second across 3 concurrent streams, on DeepSeek V4.1-Flash `UD-Q4_K_XL`, on the
`ai-research` box as it is, streaming experts from disk.** Nothing else on the box is upgraded, and
PVE and every other machine are off limits. This goal does not change with the phases below.

It is not reachable, and the arithmetic is not close. Routed experts are 288.8 GB at 4-bit: 384 per
layer, 6 used per token, 40 layers, 18.8 MB each, so **4.51 GB of expert bytes per generated token**
at zero cache hit rate. Three streams at 100 tok/s therefore needs **1.35 TB/s** of effective expert
bandwidth. The box's tiers are 9.67 GB/s (NVMe), about 22 GB/s (PCIe 4.0 x16), 45 to 90 GB/s (DDR5)
and 936 GB/s (3090 HBM), and the routed pool is 12x the VRAM. Only HBM clears the target, for data
that does not fit in HBM.

So the working definition of success, recorded as choice A in the brainstorm and unchanged since:
**keep 100 tok/s on 3 streams as the stated goal, get as close as possible, and report the shortfall
mechanism by mechanism rather than redefining the goal.** A phase that moves the aggregate number
and says which mechanism moved it is progress; a phase that renames the target is not.

The measured levers, largest first, all from the survey in `paper-survey/` and `journal/02`:
read concurrency (1.4 to 4.8x from the same bytes under perfect lookahead), speculation (1.8 to
2.2x with DSpark), fewer bytes per token (quant), and route prediction (+14% measured, where it
already ships).

## 2. The box, verified

Everything here was read from the machine on 2026-12-14, not assumed.

| Item | Value | Verified by |
|---|---|---|
| Host | VM `ai-research`, QEMU on PVE vmid 114, `root@100.76.116.39` | `hostname`, ssh |
| GPU | RTX 3090, 24576 MiB, SM86, driver 580.196.07, **PCIe 4.0 x16 max** | `nvidia-smi --query-gpu=pcie.link.*` |
| RAM | **23.4 GiB usable** (24.5 GB), plus 8 GiB swap | `/proc/meminfo` |
| CPU | **AMD Ryzen 7 7800X3D**, 8 cores, 96 MB 3D-VCache | `/proc/cpuinfo` |
| Storage | Samsung **9100 PRO 1TB**, passed through as a real PCIe NVMe at **32 GT/s x4** (Gen5 x4); `/` is `nvme0n1p2` | `lspci`, `/sys/bus/pci/devices/0000:02:00.0/current_link_speed` |
| Other disks | `sda` 100G QEMU disk and `sr0` on virtio-scsi `09:01.0`; **not** used for the model | `lsblk -d` |
| OS | Ubuntu 24.04, GNU 13.3.0 | |
| CUDA | 12.9 at `/usr/local/cuda-12.9`; needs `cuda-nvml-dev-12-9` for `nvml.h` | build logs |
| Model | `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `UD-Q4_K_XL`, 500.7 GB, 9 shards | HF API, download |
| Model path | `/opt/models/DeepSeek-V4.1-Flash-1017/UD-Q4_K_XL/...-of-00009.gguf` | |
| Engine | `/opt/llama.cpp`, upstream `db5c8a0`, branch `dsv41-ssd-streaming`, built in `build-cuda` | `llama-server --version` |

Two corrections that cost real time and must not be re-learned:

- The CPU is a 3D-VCache part, which is why host-side expert matmuls are less bad here than on any
  box in the survey. Do not assume a generic server CPU.
- The drive is **not** behind virtio-scsi. Every "the VM storage path is slow" theory is wrong;
  measurements taken during the download are contaminated by concurrent writes.

## 3. The engine, and why not the two that were offered

The brief said Strata or vLLM, both work. Neither runs this model on this GPU.

- **vLLM** does support DeepSeek-V4.1-Flash (PR #56228, v0.30.0). It cannot start here: sparse MLA
  backends test compute major 9 or 10 (`flashmla_sparse.py:244`), the recipe needs
  `vram_minimum_gb: 614`, expert dtypes are fp4/fp8 only (`quant_config.py:33`), and offload stops
  at host DRAM with no disk tier. Full read: `journal/04-vllm-recheck.md`.
- **Strata** removed this model's support after 0.2.13, its DeepSeek path ignores `--parallel`
  with a warning, and the `UD-Q4_K_XL` pack is not one its kernels accept. Full read:
  `journal/03-external-context.md`.

**Decision: upstream `ggml-org/llama.cpp`.** It is the only engine that runs `LLM_ARCH_DEEPSEEK41`
on SM86 today, and it already ships the expert tier this project set out to build.

## 4. What upstream has, and what it does not

| Has, at `db5c8a0` | Where |
|---|---|
| Per-expert GPU cache over host-resident experts, `--moe-cache-mib`, `--moe-cache-cpu-share`, `-cmoe` | `src/llama-moe-cache.cpp` |
| ClassLRU replacement, in-graph lookup, no host round trip per layer | #31233, #33963 |
| O_DIRECT expert streaming when mmap'd experts exceed 1.2x RAM: 8 threads, 64 MiB pinned staging ring per GPU, read overlapped with upload | `docs/moe-cache.md` |
| Engram n-gram table natively (metadata read from the GGUF) | `src/models/deepseek41.cpp:84-107` |
| Continuous batching, `-np`, prompt cache in RAM, slot affinity | `tools/server/` |
| Multi-seq unified KV no longer penalised | #29510 |

| Does not have | Cost |
|---|---|
| Disk-backed host cache (PR #33248, **applies clean**) | cherry-pick |
| `--moe-cache-fit` auto-tuner (#34318, one docs hunk) | cherry-pick |
| Layer-major prefill for a model larger than RAM (thecodacus #22, 46 rejected hunks) | real port |
| Prefetch with lookahead, batched Engram reads, eviction beyond ClassLRU | P3, our own work |
| Cross-slot KV sharing for DSV4 | excluded by upstream for this model; P5 only |

Also settled, do not re-open: `ik_llama.cpp` is broken for multi-seq DeepSeek V4 (issue #2229);
every fork is 1400 to 3200 commits behind; `--slot-attach` and #32358 both exclude DSV4 by
architecture name because compressed rows are position-derived and a shared cell cannot be shifted.
Details in `journal/07-forks-and-prs.md`.

## 5. The phases

Each ends with a number and a decision. Detail for P2 to P5 is in `journal/10-product-roadmap.md`;
a phase gets its own spec when its gate opens.

### P1 - measured baseline (spec: `doc/specs/2026-12-14-deepseek-q4-ssd-streaming.md`)

Unmodified upstream, flags only. Load smoke, single stream, three streams, prefix reuse on a second
turn, idle drive re-measured. Gates G1 to G5 in the spec. Artifact:
`journal/05-baseline-results.md` (not yet written) plus `/opt/bench/results/<stamp>/`.

The command, as built and tested:

```
/opt/bench/phase1.sh
```

which is, in full:

```
llama-server -m <shard 1> \
  -ngl 99 -cmoe -ot 'ffn_exp_embd=CPU' -c 49152 --cache-ram 8192 \
  --slot-prompt-similarity 0.5 --moe-cache-mib 4096 --moe-cache-cpu-share 4 \
  -np 3 --host 127.0.0.1 --port 8080
```

### P2 - take what already exists

#33248 disk-backed host cache, #34318 tuner, thecodacus #22 layer-major prefill. Exit gate: the
three-stream aggregate beats P1 by 1.5x, or session-start TTFT falls under 60 s.

### P3 - the part nobody has

Two-layer-ahead prefetch driven by router logits already computed, batched Engram reads, eviction
policy. Exit gate: beats P2, with hit rate reported beside it so the win is attributable.

### P4 - make it a thing

One start command, health and metrics, working tool calls, a real agent task, a README with the
numbers. Exit gate: an agent completes a task, four numbers recorded.

### P5 - deliberately optional

Cross-slot KV sharing, DSpark drafter wiring, IQ2 comparison. Each only if the phase before it
leaves that as the top remaining lever.

## 6. The numbers we have

Drive, `--direct=1` on the passthrough NVMe (`journal/08-fio.md`). Taken during the download, so
floors, not ceilings:

| Test | Result |
|---|---|
| Random 3 MiB QD32 | 9.67 GB/s, p99 392 us |
| Random 3 MiB QD1 | 9.68 GB/s (queue depth buys latency hiding, not bandwidth) |
| Sequential 1 MiB QD32 | 6.86 GB/s (larger requests extract more from this drive) |
| Random 4 KiB QD32 | 20,412 IOPS, 83.6 MB/s, **contaminated by the download, re-measure in P1** |

Ceilings implied by the drive alone at Q4:

| Scenario | Bytes/token | Ceiling |
|---|---|---|
| Zero cache hits | 4.51 GB | 2.14 tok/s |
| 50% hits | 2.26 GB | 4.28 tok/s |
| 80% hits | 0.90 GB | 10.7 tok/s |

Zero measured tok/s exists yet for this model on this box at any quant. That is what P1 produces.

## 7. What is still unknown

Each has a named step that answers it, so none of these needs a new investigation.

- Whether the pack contains `ffn_exp_embd` (Engram) and the DSpark head. P1 load smoke, AC 6.
- Whether unsloth's tensor names match upstream exactly. Same run; G1.
- Drive behaviour on small reads with the disk idle. P1, AC 7.
- Whether non-unified KV works on DSV4's compressed cache with `-np 3`. P1 startup log.
- Real VRAM left for `--moe-cache-mib`. P1 load log prints buffer sizes.

## 8. Where everything lives

| What | Where |
|---|---|
| This project (versioned) | `/home/zander/Workspace/research/ai-ssd-prediction-streaming-poc`, own git repo |
| Research journal | `journal/00-index.md` is the map, 01 to 10 |
| Phase 1 spec | `doc/specs/2026-12-14-deepseek-q4-ssd-streaming.md` |
| Phase plan to product | `journal/10-product-roadmap.md` |
| Prior work, superseded in part | `HANDOVER.md`, `paper-survey/` |
| Harness | `bench/bench.py`, `bench/phase1.sh`, deployed to `/opt/bench/` on the box |
| Candidate PR diffs | `forks/*.diff`, on the box at `/opt/prs/` |
| Engine checkout | box: `/opt/llama.cpp`, branch `dsv41-ssd-streaming`, binary `build-cuda/bin/` |
| Fork | `Taronyuu/llama.cpp`, remote `mine` in that checkout, deploy key installed (read-write) |
| Cherry-pick test tree | box: `/opt/pr33248` on branch `pr33248-check` |
| Results | box: `/opt/bench/results/<stamp>/` |

Gotchas that cost time once each: CMake needs `CUDACXX=/usr/local/cuda-12.9/bin/nvcc` because
`/usr/local/cuda` resolves through `/etc/alternatives/cuda`; `llama-bench` cannot use `-cmoe` or
`--moe-cache-mib` (own parser) so all numbers come from `llama-server`; `-c` is split across slots
unless KV is unified, so 16K per slot needs `-c 49152 -np 3`; the checkout is shallow, which is why
PRs were fetched as `.diff` text rather than git objects.

## 9. Rules of engagement

- Nothing outside the VM and this project directory changes. No PVE, no host tuning, no other box.
- Every number states the command or source that produced it. Floors and ceilings are labelled.
- Assumptions are marked as assumptions. The prior work's failure was charts of estimates.
- The engine and the quant are fixed by the brief; only the mechanisms are open.
- No phase starts before its predecessor produced its number.

## 10. Do not re-litigate

Settled, with the evidence already read: engine choice (section 3), Strata's removal of the model,
vLLM's SM86 gates, the fork landscape and why upstream wins, cross-slot sharing being excluded for
DSV4, the route-prediction ceiling at 50 to 72%, prefix-keyed expert pinning not transferring,
MFlashKV's transferable parts (two-layer lookahead, 4 KiB granularity) versus its unavailable part
(GPUDirect into VRAM on SM86), and the quant landscape. Pointers: `journal/02`, `03`, `04`, `06`,
`07`, `paper-survey/A` to `J`, and `HANDOVER.md` sections 4 to 6 which survive.

## 11. Status log

Newest first. One line per change: what moved, and where the evidence is. Every entry is
accompanied by a correction in the section it touches, so nothing below has to be read twice.

| Date | Change | Evidence |
|---|---|---|
| 2026-12-14 | Drive measurements taken (3 MiB 9.67 GB/s, QD1 equals QD32, 4 KiB contaminated by the download and flagged for re-measure) | `journal/08-fio.md` |
| 2026-12-14 | Corrected: the NVMe is passed through at Gen5 x4, not behind virtio-scsi, so the 20,412 IOPS figure is an artifact of the concurrent download and not a VM constraint | `journal/08-fio.md`, section 2 above |
| 2026-12-14 | Engine decision settled on upstream llama.cpp; vLLM and Strata both excluded with evidence | `journal/04-vllm-recheck.md`, `journal/07-forks-and-prs.md` |
| 2026-12-14 | Rebase surface measured with `git apply --check`: #33248 clean, #34318 one docs hunk, thecodacus #22 forty-six | `journal/09-prep.md` |
| 2026-12-14 | Three flag errors caught before a run: expert tensors are `ffn_*_exps` not `ffn_exp`, `llama-bench` cannot use the cache flags, and `-c` splits across slots | `journal/09-prep.md` |
| 2026-12-14 | CUDA build complete and verified (`1.1.1-dev`, commit `db5c8a0`, sees the 3090) | box: `build-cuda/bin/llama-server --version` |
| 2026-12-14 | Fork created, deploy key installed with write access, branch `dsv41-ssd-streaming` created | `gh repo view Taronyuu/llama.cpp` |
| 2026-12-14 | P1 spec approved under `**Amend-grant:** none`, `**Engine:** waves`; critique pass applied five fixes plus three of my own | `doc/specs/2026-12-14-deepseek-q4-ssd-streaming.md` |
| 2026-12-14 | Plan written; goal, phases and settled questions consolidated into this file | this file |
| pending | P1 numbers: single stream, three streams, prefix reuse, idle drive re-measure | `journal/05-baseline-results.md` (to be written) |
