# 10 - The road to a complete product

The spec covers Phase 1 only, on purpose: every later phase is chosen by a number Phase 1 has not
produced yet. This entry fixes what the finished thing is, what each phase must leave behind, and
the number that decides whether the next phase is worth starting. Detail for a phase is written
when its gate opens, not before.

## What the product is

One box, one command, three concurrent agent sessions, no correctness risk:

```
docker compose up  (or systemctl start)
→ an OpenAI-compatible endpoint on the tailnet
→ serving DeepSeek V4.1-Flash UD-Q4_K_XL with experts streaming from NVMe
→ three coding-agent sessions that keep their prefix between turns
→ a fork of llama.cpp that is a superset of upstream, not a divergence
```

"Complete" means someone can point a coding agent at it, the sessions behave, and the numbers are
known: sustained aggregate tok/s at three sessions with a warm cache, and time to first token on a
session start. It does not mean 100 tok/s, which this hardware cannot do at any quant, and it does
not mean a general serving platform: one model, one GPU, this box.

Not the product: other models, multi-GPU, TP/EP, a web UI, fine-tuning, or anything whose value
depends on a second machine.

## The phases, and the gate between them

Each phase ends with one recorded number and one decision. A phase that cannot show its number
does not hand off to the next one.

### P1 - baseline (in the spec, running now)

Flages-only measurement on unmodified upstream: pack loads, single stream, three streams, prefix
reuse on a second turn, idle drive re-measured. Gates G1 to G5 in the spec.

Leaves behind: `journal/05-baseline-results.md` with the four numbers, and the go/no-go for P2.

### P2 - take what already exists

Three contributions, in ascending cost, each measured against P1:

1. **#33248, disk-backed host cache.** Applies to master with zero rejected hunks. Adds
   `--moe-cache-host-mib` and a GGUF-to-host-cache-to-device-cache path, which is the tier this
   project was going to build from scratch.
2. **#34318, `--moe-cache-fit`.** One rejected docs hunk. Its own justification is that a plain
   `-cmoe --moe-cache-mib N` decodes 1.8 to 3.1 times slower than tuned arguments, so this is
   insurance against measuring a badly configured cache.
3. **thecodacus #22, layer-major prefill.** 46 rejected hunks across the ggml allocator and every
   memory class: each layer's weights read once per prompt whatever the ubatch size,
   `GGML_SCHED_READAHEAD=N` pread into pinned buffers, `--weights-in-ram`, and `--layer-major`.
   This is the prefill half nothing upstream has, written for this exact model.

Exit gate: the three-stream aggregate beats P1 by at least 1.5x, or TTFT on a session start falls
below 60 s. Either one justifies P3; neither means the porting target was wrong and P3 must be
re-chosen from the P1 numbers instead.

### P3 - the part nobody has

This is where the project earns its name, and it is chosen by what P2 leaves on the table:

- **Prefetch with real lookahead.** The measured lever is read concurrency, not prediction quality:
  1bit's oracle shows 1.4 to 4.8x from the same bytes when a token's reads are all in flight
  instead of serialised. MFlashKV's measured sweet spot is two layers ahead, and DSV4's router
  logits for layer N+2 are already computed by the time layer N reads, so the reads can be issued
  early without a predictor model.
- **Batch the Engram reads.** The 4 KiB figure (20,412 IOPS, 83.6 MB/s) makes per-row Engram
  lookups a first-class cost; a per-step bulk read makes them one large request instead.
- **Eviction policy.** ClassLRU ships; thecodacus #20's re-election argument ("an expert used now
  was used in the last 64 tokens 89% of the time") is the cheapest remaining hit-rate win.

Exit gate: the aggregate three-stream rate beats P2, and the expert-cache hit rate is reported
next to it so the win is attributable to reads rather than to luck in the prompt.

### P4 - make it a thing people can use

- One start command: compose file or systemd unit, with the flags pinned in a config file rather
  than in a shell history.
- Health and metrics: `/health`, plus the timings the bench harness already reads, so a restart
  can be verified without a human watching tok/s.
- Tool calling and grammar: DSV4 has a chat template in `common/chat.cpp`, and the coding agent
  needs working tool calls before anything else matters.
- Session behaviour under a real agent: prefix reuse turn to turn, slot affinity across reconnects,
  graceful behaviour when a slot's context fills, since context shift is disabled for this model.
- A README that states the measured numbers and the configuration that produced them, so the next
  person does not repeat this survey.

Exit gate: a coding agent runs a real task against it, with the four numbers recorded for that
workload.

### P5 - deliberately optional

- **Cross-slot KV sharing.** Only if P4 shows session-start TTFT still dominating, and only with a
  correctness harness, because the failure mode is silently wrong output. Upstream excludes DSV4
  by name for that reason.
- **DSpark drafter.** `--spec-type draft-dspark` is wired upstream; whether the pack ships the 8 GB
  head is AC 6. Worth wiring only if P2 to P4 leave speculation as the top remaining lever.
- **Quant comparison.** IQ2 at 2.26 GB/token halves the bytes and roughly doubles the cold ceiling;
  a P1-style run on it is the honest answer to "is Q4 worth it on this box".

## Where the numbers live

Every phase writes one journal entry with the command line, the numbers and the decision, in the
form `00-index.md` already lists. The fork's own code is the only artifact that leaves this
directory, and it stays a branch of upstream plus a small set of commits with reasons.
