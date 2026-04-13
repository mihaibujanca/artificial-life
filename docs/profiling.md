# Profiling ledger

A running log of changes that affect simulation throughput. Maintained by hard rule (see `CLAUDE.md` → "Performance regression policy"): every change to `main.py`, `rng_batch.py`, the upcoming `metrics.py`, or anything else in the hot path must be benchmarked before *and* after, and the result appended here.

The point isn't to forbid slowdowns. The point is that **slowdowns must be conscious**. A 5% regression with a known reason and a recorded mitigation is fine. A 5% regression that nobody noticed is the start of an unusable simulation.

---

## Standard benchmark

```bash
# Warmup (numba cache load + import overhead — discard this run)
uv run main.py --seed 1 --num-epochs 1000 --frame-every 10000 --mp4-path /tmp/bench_warmup.mp4

# Measurement: three seeds, take the median
uv run main.py --seed 1 --num-epochs 1000 --frame-every 10000 --mp4-path /tmp/bench1.mp4
uv run main.py --seed 2 --num-epochs 1000 --frame-every 10000 --mp4-path /tmp/bench2.mp4
uv run main.py --seed 3 --num-epochs 1000 --frame-every 10000 --mp4-path /tmp/bench3.mp4
```

- `--frame-every 10000 > --num-epochs` so frame rendering and `compute_metrics` fire only on the first and last epoch. This isolates the **BFF interpreter + RNG** hot path. If a change affects rendering or metrics specifically, run a separate measurement at `--frame-every 1` and note both numbers.
- **Read the steady-state rate from the tqdm bar at ~95% completion**, not the final-line `it/s` (which is dragged down by JIT cache load + numpy/numba import). A capture like `2>&1 | tr '\r' '\n' | tail -5` will show both.
- Report the **median** across three seeds, plus a min–max range.
- Re-run the warmup any time you've changed Python imports or numba-jitted code, since that invalidates the on-disk cache.

If you change the standard benchmark itself, all subsequent entries become incomparable to prior ones — bump the procedure version below and re-baseline.

**Procedure version: 1**
**Baseline hardware: Apple Silicon M-series laptop (12 perf cores)**

---

## Entry format

```
### YYYY-MM-DD — short description of the change

- **Before:** XXX epochs/s (procedure v1, seeds 1/2/3 → a/b/c)
- **After:**  YYY epochs/s (procedure v1, seeds 1/2/3 → a/b/c)
- **Delta:**  -Z% (or +Z% if it sped things up)
- **Why:**    one-paragraph reason for the change and the cost
- **Mitigations considered:** what you tried or rejected
- **Follow-ups:** anything left on the table
```

---

## Entries

### 2026-04-11 — baseline before metrics work begins

- **After:** 455 epochs/s median (seeds 1/2/3 → 449 / 455 / 483 epochs/s steady-state at ~95% completion)
- **Delta:** n/a (baseline)
- **Why:** Establishing a number to regress against before the metrics expansion (`docs/minimal_dashboard_metrics.md`) lands. Current state of the repo: numba `@njit(parallel=True)` BFF interpreter + double-buffered RNG pre-generation (`rng_batch.py`). The recently added `--op-density-factor` knob has no measurable cost at default (`1.0`) since `sample_random_bytes` is only called for init and the per-epoch mutation slice (≤800 bytes), well below noise.
- **Mitigations considered:** none needed.
- **Follow-ups:** the `compute_metrics` cost (brotli compression of the full 2 MB byte array) is currently amortized by `--frame-every 20`, so it doesn't show up in this benchmark. When new metrics land, run the benchmark a second time at `--frame-every 1` to see the per-frame metrics cost too.

### 2026-04-11 — Tier 1 dashboard metrics (PR1: snapshot-based)

- **Before (metrics call disabled, post-change main.py):** 516 epochs/s mean (seed 1, 3 trials → 477 / 521 / 550) — measures the hot path with the new module imported but the `compute_snapshot_metrics` call commented out
- **After:**  500 epochs/s median (seeds 1/2/3 → 471 / 518 / 500) — full pipeline with the new metrics
- **Delta:** −3% (within run-to-run variance; the same-day "before" vs documented 2026-04-11 baseline of 455 differs by +13%, illustrating thermal/background variance dominates short benchmarks)
- **Why:** Implements 8 of the 11 metrics from `docs/minimal_dashboard_metrics.md` (1, 2, 3, 4, 7, 8, 9b, 10) in a new `metrics.py` module. Critical design choice: replicators are detected as over-represented k-mers (k=8 by default), per the paper's framing that "a self-replicator is a substring" (paper line 785). This replaces the naive whole-program-Hamming approach and lets all replicator metrics run at snapshot cadence with **zero hot-path changes**. The hot path (`run_tape`, `run_epoch_pairs`, `select_pairs`) is byte-identical to the prior state.
- **Mitigations considered:** the original plan briefly explored instrumenting `run_tape` to count replication events in-flight (per-pair Hamming check with short-circuit). This was rejected in favor of substring-frequency analysis at snapshot cadence, which (a) is more paper-faithful, (b) catches substring replicators that whole-program detection misses, and (c) is genuinely free for the hot path. The metrics call itself adds ~80 ms each (k-mer extraction + np.unique on 1.85M int64s + brotli + novelty hash inserts), which fires twice in the standard benchmark (epochs 0 and 1000) — accounting for the ~3% delta above.
- **Follow-ups:** Tier 2 (PR2) — interpreter telemetry for runtime distribution, timeout fraction, and exec-class diversity (metrics 5, 6, 11) — will require modifying `run_tape`/`run_epoch_pairs` and is deferred to a separate PR with its own benchmark cycle. Also: the default `--replicator-threshold=100` triggers in pre-transition random-soup (max k-mer count is naturally ~700-2000 even pre-transition due to BFF execution correlations), so `time_to_first_replicator` fires too early. Tune to ~5000 once we observe a real transition.

### 2026-04-13 — replace k-mer replication metrics with spatial correlation

- **Before:** 500 epochs/s median (previous entry, same code minus the k-mer replication rework)
- **After:**  484 epochs/s median (seeds 1/2/3 → 484 / 482 / 486) — within thermal variance of previous entry
- **Delta:** −3% (within noise; 482-486 range is tighter than previous 471-518)
- **Why:** The k-mer-based replication metrics (`f_rep`, `replication_events`, `mean_offspring_similarity`, `time_to_first_replicator`) were conceptually wrong — k-mer frequency can't distinguish random correlations from active self-replication, and the dominance threshold of 100 fired at epoch 1 in random soup. Replaced with spatial correlation: sample 2000 neighbor pairs and 2000 global pairs (both filtered to copy-capable programs with DOT/COMMA), compare positional byte match rates. The ratio `neighbor_similarity / global_similarity` detects local copying — the physical trace of DOT/COMMA execution between neighbors. This is sub-millisecond vs ~50ms for the k-mer top-K analysis it replaced. K-mer stats (`max_kmer_count`, `kmer_entropy`) remain as structural diversity descriptors, not replication metrics.
- **Mitigations considered:** n/a — this is a correctness fix that also happens to be faster.
- **Follow-ups:** seed 2 shows `spatial_structure=1.58` and seed 3 shows `1.79` at epoch 1000, detecting local structure below the entropy-1.0 threshold. Validate in longer runs where phase transitions occur to confirm `time_to_first_replicator` fires before the entropy signal.

### 2026-04-13 — fix metrics pipeline 4.7x slowdown at --frame-every 20

- **Before:** 103 it/s steady-state (seed 1, `--frame-every 20`, `--num-epochs 1000`)
- **After:**  220-230 it/s steady-state (same settings)
- **Delta:** +113-123% throughput recovery (103 → ~225 it/s; baseline without metrics is ~480)
- **Why:** Previous entries benchmarked at `--frame-every 10000` which fires metrics 2x in 1000 epochs — hiding the real cost. At `--frame-every 20` (default), `compute_snapshot_metrics` fires 50 times and cost ~102ms each: `np.unique(kmer_hashes)` on 1.85M uint64s = 70ms, `np.unique(flat_tapes, axis=0)` = 26ms, rest ~6ms. Three fixes applied:
  1. **Dropped kmer diversity entirely** (`max_kmer_count`, `kmer_entropy` removed from CSV): 75ms/call, 80% of snapshot cost. It measured Shannon entropy of 8-byte substring frequencies — a structural descriptor left over from when kmer analysis was the replication detection method (replaced by spatial correlation). `high_order_entropy` (brotli compression) already captures substring repetition; `unique_tapes`/`raw_seq_entropy` capture whole-program diversity. Kmer drove no triggers and didn't clearly measure anything the other metrics don't cover.
  2. **Void view trick for unique tapes** (`metrics.py`): replaced `np.unique(flat_tapes, axis=0)` with `flat_tapes.view(np.void(64))` + 1D `np.unique`. Same result, ~4x faster (26ms → ~6ms). All non-brotli metric values are byte-identical.
  3. **Brotli quality 2→0** (`metrics.py`): on random soup, output is byte-identical. On structured data, `high_order_entropy` differs by avg 0.003 (max 0.011) vs a threshold of 1.0 — negligible.
- **Mitigations considered:** Tiered kmer cadence (compute every 5th snapshot) — recovered half the cost but still 75ms spikes. Numba hash table for kmer `np.unique` — complex. Python `set()`/`Counter` — measured slower (181ms/262ms). Decided to drop kmer outright since it's redundant with existing metrics.
- **Measured per-snapshot cost:** 17.9ms median (min 17.4, max 19.6). Was 102ms before.
- **Follow-ups:** Standard benchmark (`--frame-every 10000`) should be re-run to confirm no hot-path regression. If substring-motif tracking is needed in the future, it should be implemented as a separate low-cadence analysis, not baked into the per-snapshot pipeline.
