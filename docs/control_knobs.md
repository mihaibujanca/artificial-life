# Control Knobs

All flags are passed to `main.py`. Defaults match the paper's configuration.

## Core simulation

| Flag | Default | Description |
|---|---|---|
| `--seed` | `1` | RNG seed. Deterministic — same seed gives identical runs. |
| `--num-epochs` | `7500` | Total epochs to simulate. |
| `--mutation-rate` | `0.00024` | Per-byte probability of background mutation each epoch. Paper uses 0.024%. |
| `--no-mutation` | off | Disable background mutation entirely. Useful for isolating replicator dynamics from noise. |
| `--tape-size` | `64` | Bytes per program. Must be 64 (8x8 rendering). |

## Grid geometry

| Flag | Default | Description |
|---|---|---|
| `--grid-width` | `240` | Grid columns. |
| `--grid-height` | `135` | Grid rows. |
| `--num-programs` | `32400` | Must equal `grid-width * grid-height`. |
| `--neighbor-radius` | `2` | Interaction radius. Radius `r` gives a `(2r+1)x(2r+1)` neighborhood. Default 2 = 5x5 = up to 24 neighbors. Radius 1 = 3x3 = up to 8 neighbors (tighter locality, slower diffusion). Larger radii spread replicators faster but weaken spatial structure. |

## RNG pre-generation

| Flag | Default | Description |
|---|---|---|
| `--rng-batch-size` | `1000` | Epochs of random data pre-generated per batch. A background thread fills the next batch while the main thread runs BFF. Larger batches amortize thread overhead but use more memory (~270MB per 1000 epochs at 32K programs). Set to 1 to effectively disable double-buffering. |

## Output

| Flag | Default | Description |
|---|---|---|
| `--mp4-path` | `universe.mp4` | Output video path. |
| `--metrics-path` | `<mp4-path>.csv` | Per-frame metrics CSV. Defaults to the mp4 path with `.csv` suffix. |
| `--frame-every` | `20` | Sample a frame + compute metrics every N epochs. Lower = more frames but slower (metrics cost ~18ms per snapshot). |
| `--fps` | `20` | Video framerate. Independent of `--frame-every`. |
| `--save-state` | off | Save checkpoint (.npz, ~2MB) at end of run. Contains grid, epoch, seed, onset milestones. |
| `--load-state` | off | Resume from checkpoint. `--num-epochs` means additional epochs. Grid dims must match. `novel_count` resets (NoveltyTracker state is not saved). |

## Dashboard metrics

These tune the metrics from `docs/minimal_dashboard_metrics.md`. They take effect at `--frame-every` cadence; none affect the hot path.

| Flag | Default | Description |
|---|---|---|
| `--novelty-cap` | `5_000_000` | FIFO cap on the unique-sequence set used by `novel_count`. Bounds memory at ~320MB at saturation. |
| `--spatial-sample-size` | `2000` | Number of neighbor/global pairs sampled per snapshot for the spatial correlation replication detector. Higher = lower variance, negligible cost increase (sub-millisecond at 2000). |
| `--spatial-threshold` | `2.0` | Spatial structure ratio (`neighbor_similarity / global_similarity`) above which `time_to_first_replicator` fires. In random soup, ratio ≈ 1.0. Values of 1.5–1.8 have been observed pre-entropy-transition, indicating local copying that hasn't swept the grid. |

## Performance notes

At 32K programs on Apple Silicon (M-series):

| Configuration | Throughput |
|---|---|
| Numba + RNG double-buffer (default) | ~460 epochs/s |
| Numba, no double-buffer (`--rng-batch-size 1`) | ~360 epochs/s |

The BFF interpreter is the dominant cost (88%). The RNG double-buffer overlaps numpy random generation (permutations, neighbor proposals, mutation draws) with BFF execution in a background thread, recovering ~24% of epoch time.

GPU (Metal) and native C backends were investigated and found to be no faster — see `docs/gpu_investigation.md`.
