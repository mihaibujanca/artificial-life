# Substring replication: the metrics blind spot

## The observation (seed 8675309, 20k epochs)

At epoch 11700, `high_order_entropy` peaked at 1.48 (well past the 1.0 transition threshold). Brotli compressibility dropped from 8.0 to 5.1 bits/byte — the grid went from incompressible to 36% compressible. `spatial_structure` spiked to 3.96. By every compression and spatial metric, a replicator had swept the grid.

But `unique_tapes` stayed at 32399/32400 the entire time. `raw_seq_entropy` was pinned at 14.98 (the theoretical maximum for 32400 items). `novel_count` barely moved. At the whole-program level, nothing happened.

## Why

DOT and COMMA copy *partial* tapes between neighbors. A replicator doesn't need to duplicate entire 64-byte programs — it spreads a functional core (some 15-30 byte motif) while the remaining bytes stay random from prior mutation. Each tape is still unique at the 64-byte level, but thousands of tapes share the same substring.

This is consistent with the paper's framing: "a self-replicator is a substring."

The metrics decomposition at peak transition:

| metric | random soup (epoch 1) | peak (epoch 11700) | what it sees |
|---|---|---|---|
| `shannon` | 8.00 | 6.58 | byte frequencies skewed by replicator's content |
| `k_bits_per_byte` | 8.00 | 5.10 | repeated subsequences across tapes |
| `high_order_entropy` | 0.00 | 1.48 | the difference: structural repetition beyond byte frequency |
| `unique_tapes` | 32400 | 32399 | nothing — tapes are still unique at 64-byte level |
| `raw_seq_entropy` | 14.98 | 14.98 | nothing — completely blind |
| `neighbor_similarity` | 0.004 | 0.142 | neighbors share 14% of byte positions (up from 0.4%) |
| `spatial_structure` | 1.00 | 1.92 | local copying signal |
| `opcode_pct` | 3.9% | 17.7% | replicator floods grid with instruction bytes |

## What this means for our metrics

**Working well:**
- `high_order_entropy` (brotli) — correctly detects substring-level repetition. This is the right primary trigger.
- `spatial_structure` — correctly detects local copying. It fires early (epoch 980 here, 10k epochs before the entropy transition). It works because `neighbor_similarity` is byte-positional, not whole-tape.
- `opcode_pct` — correlates with replicator activity (functional programs have more opcodes).

**Not working:**
- `unique_tapes` — blind to substring replication. Only catches whole-program clones. In this run, it never dropped below 32395 even during full transition.
- `raw_seq_entropy` — derived from `unique_tapes` counts, inherits the same blind spot.
- `novel_count` — same 64-byte granularity, same problem. Showed essentially no signal during transition.

**Dropped (was too expensive, but relevant here):**
- `kmer_entropy` / `max_kmer_count` — measured 8-byte substring frequency distribution. Would have caught this directly: a spreading motif means one k-mer dominates. Dropped because `np.unique` on 1.85M hashes cost 75ms/call. If substring-motif tracking is needed, it should be reimplemented as a sampled or approximate version (e.g., sample 5000 random k-mers instead of exhaustive extraction, or use a fixed-size sketch like HyperLogLog).

## The collapse

This run also showed something unusual: the replicator swept and then collapsed. By epoch 15000 (3300 epochs after peak), H was back to 0.05 and neighbor_similarity back to 0.04. The replicator didn't establish a persistent dynamical system — it homogenized its motif into the grid, then background mutation eroded it faster than it could maintain itself.

Possible explanations:
- The replicator was fragile: a small mutation in its functional core breaks the copy mechanism, and there's no error correction.
- The replicator was too successful: by homogenizing the grid, it eliminated the diversity of neighbors it needed to interact with productively.
- The grid was already returning to a high-mutation equilibrium where no single motif can persist.

Distinguishing these requires tracking the identity of the dominant motif across snapshots (not just its frequency). This is noted in `docs/TODO_list.md` as a known gap.

## Output

Full run saved in `output/seed_8675309_20k.mp4` and `output/seed_8675309_20k.csv`.
