# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Session start

Always read `~/.claude/memory/handoff/artificial-life.md` first, even if the user's opening message is about something else. Then summarize it back aggressively (3-5 lines: state, current problems, metrics, theory) and ask "is this where we are?" before proceeding. This syncs both sides — catches stale handoffs and refreshes the user's memory too. If the handoff date is >24h old, note that in the summary.

## What this project is

A reproduction of *Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction* (Agüera y Arcas et al., 2024 — `docs/paper.md`). A 2D grid of 64-byte Brainfuck-like ("BFF") programs is randomly initialized; each epoch, neighboring programs are paired, their tapes concatenated, executed under a shared interpreter, then split back. Self-replicators frequently emerge spontaneously and sweep the grid.

## Running

```bash
uv run main.py --seed 1
```

`ffmpeg` must be on PATH (frames are streamed to it via stdin). Python ≥3.14. Full flag reference: `docs/control_knobs.md`. **No test suite** — validation is empirical: a successful run prints `phase transition: DETECTED` when `high_order_entropy` crosses `TRANSITION_THRESHOLD = 1.0`.

## Hard invariants

- `grid_width * grid_height == num_programs` (CLI-checked)
- `tape_size == 64` (CLI-checked — required by 8×8 rendering)
- `tape_size` must be a power of 2 (relied on by `head_mask = tape_size - 1` in the interpreter)
- `rng_batch.py` must mirror `main.py`'s RNG call sequence exactly, or seeded reproducibility breaks

## Performance — don't re-litigate

`docs/gpu_investigation.md` documents that **Metal GPU and native C with GCD were both tried and were no faster than numba+prange**. Root cause: BFF is branch-heavy sequential code with `[]` loops up to 8192 steps; SIMD-group divergence kills GPU throughput on Apple Silicon. Current ~460 epochs/s on M-series is at the algorithmic limit. Future speedups require *algorithmic* changes (lower step budget, precomputed bracket tables, different execution model), not implementation tuning.

## Performance regression policy — HARD RULE

This is a long-running CPU simulation on a laptop with no GPU escape hatch. Single-thread efficiency is the only lever left, and small regressions compound — a feature that costs 10%, plus another 10%, plus another 10% lands you with a simulation that takes twice as long for no obvious reason. Metrics work especially is going to be tempting to bolt on without measuring.

**Before merging any change that could affect per-epoch cost — anything in `main.py`, `rng_batch.py`, the upcoming `metrics.py`, or new things in the hot path — benchmark against the previous version and append an entry to `docs/profiling.md`.** Don't skip this even when "it should be free": measure first.

Standard benchmark (defined in `docs/profiling.md`):

```bash
uv run main.py --seed 1 --num-epochs 1000 --frame-every 10000 --mp4-path /tmp/bench.mp4
```

`--frame-every 10000 > --num-epochs` makes frame rendering and metrics fire only on the first and last epoch, isolating the BFF + RNG hot path. Run once to warm the numba cache, then read steady-state epochs/s from the tqdm bar at ~95% completion (the *final* it/s number is dragged down by startup).

## Roadmap and conceptual context

The user's next steps, in order:
1. Implement the metrics from `docs/minimal_dashboard_metrics.md`. The current `compute_metrics` in `main.py` only has high-order entropy + unique tapes + opcode percentage; everything else in that doc is unimplemented. Expect a new `metrics.py` module.
2. Implement verification that distinguishes which emergent properties are *allowed* by the rules from what's merely observed.
3. Experiment with rule variants. Read `docs/computational_substrates_notes.md` first and be precise about whether a proposed change is microscopic specification, effective mechanism, or phenomenological regime.

Architecture is in flux during this work — read the current state of `main.py` / `rng_batch.py` / any new modules rather than relying on a description here.

## After every simulation run

When a run completes, read the metrics CSV and present the results to the user with interpretation: what regime the simulation is in (random soup / early structure / replicator takeover / post-takeover diversification), whether a phase transition was detected and when, notable trends in the time series (entropy, opcode%, unique tapes, and any new metrics as they land). Don't just dump numbers — say what they mean for this run.

## Checkpointing

`--save-state PATH` saves a ~2MB .npz at end of run (grid + epoch + seed + onset milestones). `--load-state PATH` resumes; `--num-epochs` means additional epochs from the checkpoint.

**Caveat:** `NoveltyTracker.seen` (up to 320MB) is NOT saved. On resume, `novel_count` resets and will re-count previously-seen sequences as novel. This creates a discontinuity in the `novel_count` time series at the resume point. If analysing `novel_count` across a checkpoint boundary, note the reset epoch.

## Metrics blind spot: substring replication

`unique_tapes` and `novel_count` operate at whole-program (64-byte) granularity and are blind to substring-level replication — the dominant replication mode in this system. A replicator can sweep the grid (H > 1.0, spatial_structure > 3) while `unique_tapes` stays at ~32400. See `docs/substring_replication.md` for the full analysis. The metrics that actually detect replication are `high_order_entropy` (brotli compression) and `spatial_structure` (positional byte matching between neighbors).

## Output artifacts

Default output: `universe.mp4` + `universe.csv` in CWD. `output/` holds historical large runs — don't commit them.
