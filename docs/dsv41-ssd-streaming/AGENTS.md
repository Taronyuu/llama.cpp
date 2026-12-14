# Project instructions

**`PLAN.md` is the single source of truth for this project.** Read it before doing anything here.

- It holds the absolute goal, the verified hardware, the engine decision, phases P1 to P5 with
  their exit gates, the measured numbers, the open unknowns, and the list of questions that are
  already settled and must not be re-litigated.
- **Update `PLAN.md` at every step, not at phase boundaries.** Any number measured, any gate
  passed or failed, any decision changed, any unknown resolved gets a line in its Status log and
  the affected section corrected in the same turn. A stale `PLAN.md` is the failure mode this
  project already paid for once.
- Evidence and reasoning go in `journal/`, numbered entries, `journal/00-index.md` is the map.
  `PLAN.md` states conclusions and points at the entry that proves them.
- Every number states the command or source that produced it. Assumptions are labelled as
  assumptions; measurements taken under load are labelled as floors.
- The engine and the quant are fixed by the brief. Only mechanisms are open.
- Nothing outside the `ai-research` VM and this directory changes. No PVE, no host tuning.
