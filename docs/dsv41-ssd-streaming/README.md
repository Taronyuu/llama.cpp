# DeepSeek V4.1-Flash UD-Q4_K_XL on one 3090

Running DeepSeek V4.1-Flash `UD-Q4_K_XL` (500.7 GB, 9 GGUF shards) on one RTX 3090 with 24 GB of
VRAM, 23.4 GiB of RAM and a Gen5 NVMe, by streaming routed experts from disk. Goal: as close as
possible to 100 tok/s across 3 concurrent streams.

**Start at [`PLAN.md`](PLAN.md).** It holds the goal, the verified hardware, the engine decision,
the phases and their gates, the measured numbers, and which questions are already settled.

| Where | What |
|---|---|
| [`PLAN.md`](PLAN.md) | the plan, kept current |
| [`journal/`](journal/00-index.md) | working log, evidence, every number with its command |
| [`doc/specs/`](doc/specs/) | the bound spec for the current phase |
| [`bench/`](bench/) | the measurement harness |
| [`forks/`](forks/) | candidate upstream PRs, as text diffs |
| [`HANDOVER.md`](HANDOVER.md), [`paper-survey/`](paper-survey/) | prior work, superseded in part |

Engine: upstream `ggml-org/llama.cpp` at `db5c8a0`, forked as `Taronyuu/llama.cpp`, branch
`dsv41-ssd-streaming`. Neither vLLM nor Strata can run this model on this GPU; the evidence is in
`journal/03` and `journal/04`.
