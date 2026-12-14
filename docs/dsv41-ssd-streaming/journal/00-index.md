# Journal index

Entry point is `../PLAN.md`: goal, hardware, engine decision, phases P1 to P5 with gates,
and the settled questions. This journal is the working log behind it.

Running log for the `ai-research` DeepSeek V4.1-Flash streaming project. One file per step,
written as the work happens, so a future session (or a different model) can pick up without
re-deriving anything.

Hardware under test, fixed and not negotiable:

| Item | Value |
|---|---|
| Box | VM `ai-research` (PVE vmid 114), tailnet `100.76.116.39` |
| GPU | one RTX 3090, 24576 MiB, SM86, driver 580.196.07 |
| RAM | 24 GB |
| Storage | Samsung 9100 PRO 1 TB, Gen5 x4 (32 GT/s), guest sees it as `/` on `nvme0n1p2` |
| Model | `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, `UD-Q4_K_XL`, 9 shards, 500.7 GB |

| # | File | What it holds |
|---|---|---|
| 01 | `01-baseline-harness.md` | Toolchain, build, and the baseline run procedure (upstream llama.cpp) |
| 02 | `02-research-inventory.md` | What HANDOVER.md and paper-survey/*.md already established |
| 03 | `03-external-context.md` | Engines, packs, measured anchors, and where the target breaks |
| 04 | `04-vllm-recheck.md` | vLLM does support V4.1-Flash; SM86 kernels, expert dtype and the 614 GB fit budget are what stop it |
| 05 | `05-baseline-results.md` | Not written yet: the baseline decode/prefill tok/s at 1 and 3 streams |
| 06 | `06-concurrency.md` | Batching for agentic coding: what vLLM has that llama.cpp does not, and DSV4's disabled shift |
| 07 | `07-forks-and-prs.md` | Which PRs to port, and why every fork is a worse base than upstream master |
| 08 | `08-fio.md` | Real drive numbers on this box (random 3 MiB, sequential, QD sweep) |
| 09 | `09-prep.md` | Build fixes, the three flag corrections, the harness, and the port surfaces of the candidate PRs |
| 10 | `10-product-roadmap.md` | What the finished product is, phases P1 to P5, and the exit gate that separates them |

The engine decision, the gates and the defined workload live in
`doc/specs/2026-12-14-deepseek-q4-ssd-streaming.md`, which supersedes the engine sections of
`HANDOVER.md`.

Rules the numbers follow: every figure states the command or source that produced it.
Untested assumptions are marked as assumptions, not charted as results.
