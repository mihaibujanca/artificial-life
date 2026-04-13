import argparse
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from numba import njit, prange
from tqdm import tqdm

from metrics import (
    DEFAULT_NOVELTY_CAP,
    DEFAULT_SPATIAL_SAMPLE_SIZE,
    DEFAULT_SPATIAL_THRESHOLD,
    NoveltyTracker,
    OnsetTracker,
    SpatialCorrelationTracker,
    compute_snapshot_metrics,
    save_metrics_csv,
)
from rng_batch import RNGDoubleBuffer, sample_random_bytes

# Threshold from the paper's Figure 6: "Distribution of the number of epochs
# needed for complexity to reach at least 1". Used as the yes/no transition
# detector at the end of a run.
TRANSITION_THRESHOLD = 1.0

ZERO, ONE = np.uint8(0), np.uint8(1)
LT, GT, LB, RB, MINUS, PLUS, DOT, COMMA, LBRACK, RBRACK = map(ord, "<>{}-+.,[]")
OPCODE_TOKENS = np.array(
    [LT, GT, LB, RB, MINUS, PLUS, DOT, COMMA, LBRACK, RBRACK], dtype=np.uint8
)
# Fast lookup: IS_OPCODE[byte] == True iff the byte is a BFF instruction.
# Used to skip the 10-way branch chain for the ~96% of random bytes that are
# no-ops, reducing branch mispredictions in the hot interpreter loop.
IS_OPCODE = np.zeros(256, dtype=np.bool_)
IS_OPCODE[OPCODE_TOKENS] = True
NON_OPCODE_TOKENS = np.setdiff1d(np.arange(256, dtype=np.uint8), OPCODE_TOKENS)


@njit(cache=True)
def run_tape(tape: np.ndarray, max_iterations: int = 2**13) -> np.ndarray:
    tape_size = tape.shape[0]
    head_mask = tape_size - 1  # tape_size is always a power of 2 (128)
    pc = head0 = head1 = 0

    def seek_match(pc: int, step: int, open_tok: int, close_tok: int) -> int:
        depth = 1
        pc += step
        while 0 <= pc < tape_size and depth:
            opcode = tape[pc]
            if opcode == open_tok:
                depth += 1
            elif opcode == close_tok:
                depth -= 1
            pc += step
        return pc - step if depth == 0 else -1

    for _ in range(max_iterations):
        if pc < 0 or pc >= tape_size:
            break
        opcode = tape[pc]

        if not IS_OPCODE[opcode]:
            pc += 1
            continue

        if opcode == LT:
            head0 = (head0 - 1) & head_mask
        elif opcode == GT:
            head0 = (head0 + 1) & head_mask
        elif opcode == LB:
            head1 = (head1 - 1) & head_mask
        elif opcode == RB:
            head1 = (head1 + 1) & head_mask
        elif opcode == MINUS:
            tape[head0] = tape[head0] - ONE
        elif opcode == PLUS:
            tape[head0] = tape[head0] + ONE
        elif opcode == DOT:
            tape[head1] = tape[head0]
        elif opcode == COMMA:
            tape[head0] = tape[head1]
        elif opcode == LBRACK:
            if tape[head0] == ZERO:
                pc = seek_match(pc, 1, LBRACK, RBRACK)
                if pc < 0:
                    break
        elif opcode == RBRACK:
            if tape[head0] != ZERO:
                pc = seek_match(pc, -1, RBRACK, LBRACK)
                if pc < 0:
                    break
        pc += 1

    return tape


@njit(cache=True)
def select_pairs(
    order: np.ndarray, proposals: np.ndarray, pairs: np.ndarray, taken: np.ndarray
) -> int:
    taken[:] = 0
    pair_count = 0

    for i in range(order.shape[0]):
        p = order[i]
        n = proposals[p]
        if n < 0 or taken[p] or taken[n]:
            continue
        taken[p] = 1
        taken[n] = 1
        pairs[pair_count, 0] = p
        pairs[pair_count, 1] = n
        pair_count += 1

    return pair_count


@njit(parallel=True, cache=True)
def run_epoch_pairs(programs: np.ndarray, pairs: np.ndarray, pair_count: int) -> None:
    tape_size = programs.shape[1]
    concat_size = tape_size * 2

    for pair_idx in prange(pair_count):
        idx_a = pairs[pair_idx, 0]
        idx_b = pairs[pair_idx, 1]

        tape = np.empty(concat_size, dtype=np.uint8)
        tape[:tape_size] = programs[idx_a]
        tape[tape_size:] = programs[idx_b]

        run_tape(tape)

        programs[idx_a] = tape[:tape_size]
        programs[idx_b] = tape[tape_size:]



def build_neighborhood(
    width: int, height: int, radius: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    num_programs = width * height
    max_neighbors = (2 * radius + 1) ** 2 - 1
    neighbors = np.full((num_programs, max_neighbors), -1, dtype=np.int32)
    neighbor_counts = np.zeros(num_programs, dtype=np.int32)

    for x in range(width):
        x_lo, x_hi = max(0, x - radius), min(width, x + radius + 1)
        for y in range(height):
            y_lo, y_hi = max(0, y - radius), min(height, y + radius + 1)
            idx = x * height + y
            count = 0

            for nx in range(x_lo, x_hi):
                base = nx * height
                for ny in range(y_lo, y_hi):
                    if nx == x and ny == y:
                        continue
                    neighbors[idx, count] = base + ny
                    count += 1

            neighbor_counts[idx] = count

    return neighbors, neighbor_counts


def build_color_lut() -> np.ndarray:
    opcode_palette = np.array(
        [
            [239, 71, 111],  # <
            [255, 209, 102],  # >
            [6, 214, 160],  # {
            [17, 138, 178],  # }
            [255, 127, 80],  # -
            [131, 56, 236],  # +
            [58, 134, 255],  # .
            [255, 190, 11],  # ,
            [139, 201, 38],  # [
            [255, 89, 94],  # ]
        ],
        dtype=np.uint8,
    )
    lut = np.zeros((256, 3), dtype=np.uint8)
    # Non-instruction data bytes: black. Only opcodes get color so structure
    # is immediately visible against the dark background.
    lut[OPCODE_TOKENS] = opcode_palette
    return lut


def render_program_frame(programs: np.ndarray, color_lut: np.ndarray) -> np.ndarray:
    if programs.shape[2] != 64:
        raise ValueError("frame rendering requires tape_size == 64 (8x8 tapes)")

    grid_width, grid_height, _ = programs.shape
    tapes = programs.reshape(grid_width, grid_height, 8, 8)
    colored = color_lut[tapes]
    transposed = colored.transpose(1, 2, 0, 3, 4)

    # Each tape becomes a 9x9 cell: 8x8 pixels of byte content plus a
    # 1-pixel gray border on the right and bottom that visually separates
    # adjacent tapes from each other.
    cell = 9
    canvas = np.full(
        (grid_height * cell, grid_width * cell, 3), 48, dtype=np.uint8
    )
    canvas_view = canvas.reshape(grid_height, cell, grid_width, cell, 3)
    canvas_view[:, :8, :, :8, :] = transposed
    return canvas


@contextmanager
def open_mp4_writer(output_path: Path, width: int, height: int, fps: int):
    """Spawn ffmpeg as a subprocess and yield its stdin so callers can stream
    raw rgb24 frames into it. The pad filter ensures even dimensions for
    libx264's yuv420p output (a 1215-row frame would otherwise be rejected)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        "-movflags", "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")


def apply_background_mutation_precomputed(
    programs_flat: np.ndarray,
    count: int,
    indices: np.ndarray,
    values: np.ndarray,
) -> None:
    """Apply pre-computed mutations — no RNG calls."""
    if count > 0:
        programs_flat.ravel()[indices] = values


def run_epochs(
    programs: np.ndarray,
    nepochs: int,
    mutation_rate: float,
    rng: np.random.Generator,
    frame_every: int,
    mp4_path: Path,
    metrics_path: Path,
    fps: int,
    neighbor_radius: int = 2,
    rng_batch_size: int = 1000,
    op_density_factor: float = 1.0,
    novelty_cap: int = DEFAULT_NOVELTY_CAP,
    spatial_sample_size: int = DEFAULT_SPATIAL_SAMPLE_SIZE,
    spatial_threshold: float = DEFAULT_SPATIAL_THRESHOLD,
    seed: int = 1,
    start_epoch: int = 0,
    first_valid_epoch: int | None = None,
    first_replicator_epoch: int | None = None,
) -> list[dict]:
    grid_width, grid_height, tape_size = programs.shape
    num_programs = grid_width * grid_height
    flat_programs = programs.reshape(num_programs, tape_size)
    neighbors, neighbor_counts = build_neighborhood(
        grid_width, grid_height, radius=neighbor_radius
    )
    rows = np.arange(num_programs, dtype=np.int32)
    valid_rows = rows[neighbor_counts > 0]
    valid_neighbor_counts = neighbor_counts[valid_rows]
    all_rows_are_valid = valid_rows.size == num_programs
    pairs = np.empty((num_programs // 2, 2), dtype=np.int32)
    proposals = np.empty(num_programs, dtype=np.int32)
    taken = np.empty(num_programs, dtype=np.uint8)
    color_lut = build_color_lut()

    cell = 9
    frame_w = grid_width * cell
    frame_h = grid_height * cell

    metrics_log: list[dict] = []
    max_neighbors = (2 * neighbor_radius + 1) ** 2 - 1
    spatial_tracker = SpatialCorrelationTracker(
        neighbors, neighbor_counts, max_neighbors,
        sample_size=spatial_sample_size, seed=seed + 1_000_000,
    )
    novelty_tracker = NoveltyTracker(cap=novelty_cap)
    onset_tracker = OnsetTracker(spatial_threshold=spatial_threshold)
    onset_tracker.first_valid_epoch = first_valid_epoch
    onset_tracker.first_replicator_epoch = first_replicator_epoch
    # RNG double-buffer: background thread pre-generates permutations,
    # neighbor proposals, and mutation data while the main thread runs BFF.
    # Numpy RNG and numba both release the GIL, so they overlap.
    batch_size = min(rng_batch_size, nepochs)
    num_cells = num_programs * tape_size
    rng_buf = RNGDoubleBuffer(
        rng,
        batch_size,
        num_programs,
        num_cells,
        mutation_rate,
        neighbors,
        neighbor_counts,
        valid_rows,
        valid_neighbor_counts,
        all_rows_are_valid,
        op_density_factor,
        OPCODE_TOKENS,
        NON_OPCODE_TOKENS,
    )

    end_epoch = start_epoch + nepochs
    try:
        with open_mp4_writer(mp4_path, frame_w, frame_h, fps) as sink:
            pbar = tqdm(range(start_epoch, end_epoch), initial=start_epoch, total=end_epoch)
            for epoch in pbar:
                order, prop, (mut_count, mut_idx, mut_vals) = rng_buf.get_epoch()
                proposals[:] = prop

                pair_count = select_pairs(order, proposals, pairs, taken)
                run_epoch_pairs(flat_programs, pairs, pair_count)
                apply_background_mutation_precomputed(
                    flat_programs, mut_count, mut_idx, mut_vals
                )

                abs_epoch = epoch + 1
                sample = abs_epoch % frame_every == 0 or abs_epoch == end_epoch or epoch == start_epoch
                if sample:
                    frame = render_program_frame(programs, color_lut)
                    sink.write(frame.tobytes())
                    m = compute_snapshot_metrics(
                        programs,
                        abs_epoch,
                        spatial_tracker,
                        novelty_tracker,
                        onset_tracker,
                        num_programs,
                    )
                    m["epoch"] = abs_epoch
                    metrics_log.append(m)
                    pbar.set_postfix_str(
                        f"H={m['high_order_entropy']:.2f} "
                        f"spatial={m['spatial_structure']:.2f} "
                        f"f_valid={m['f_valid']:.3f}"
                    )
    finally:
        rng_buf.stop()

    save_metrics_csv(metrics_log, metrics_path)
    return metrics_log


def save_checkpoint(path: Path, programs: np.ndarray, epoch: int, seed: int,
                    first_valid_epoch: int | None,
                    first_replicator_epoch: int | None) -> None:
    """Save simulation state to a .npz checkpoint (~2MB)."""
    meta = json.dumps({
        "epoch": epoch,
        "seed": seed,
        "first_valid_epoch": first_valid_epoch,
        "first_replicator_epoch": first_replicator_epoch,
    })
    np.savez_compressed(path, programs=programs, meta=np.array(meta))
    print(f"wrote checkpoint: {path.resolve()} (epoch {epoch})")


def load_checkpoint(path: Path) -> dict:
    """Load simulation state from a .npz checkpoint."""
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return {
        "programs": data["programs"],
        "epoch": meta["epoch"],
        "seed": meta["seed"],
        "first_valid_epoch": meta.get("first_valid_epoch"),
        "first_replicator_epoch": meta.get("first_replicator_epoch"),
    }


if __name__ == "__main__":
    np.seterr(over="ignore", under="ignore")

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-epochs", type=int, default=7_500)
    parser.add_argument("--mutation-rate", type=float, default=0.024 / 100.0)
    parser.add_argument("--tape-size", type=int, default=64)
    parser.add_argument("--num-programs", type=int, default=32_400)
    parser.add_argument("--grid-width", type=int, default=240)
    parser.add_argument("--grid-height", type=int, default=135)
    parser.add_argument("--mp4-path", type=str, default="universe.mp4")
    parser.add_argument(
        "--metrics-path",
        type=str,
        default=None,
        help="CSV path for per-frame metrics; defaults to --mp4-path with .csv suffix",
    )
    parser.add_argument("--frame-every", type=int, default=20)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--neighbor-radius",
        type=int,
        default=2,
        help="Interaction radius (default 2 → 5x5 neighborhood, 24 neighbors)",
    )
    parser.add_argument(
        "--op-density-factor",
        type=float,
        default=1.0,
        help="Multiplier on the natural opcode-to-noop density (10/256). "
             "1.0 = uniform random bytes (default, identical to prior behavior). "
             "0.5 = half as many opcodes; 2.0 = twice as many. "
             "Applied to both initialization and background mutation values, "
             "so opcode sparsity stays controlled across the whole run.",
    )
    parser.add_argument(
        "--rng-batch-size",
        type=int,
        default=1000,
        help="Epochs of RNG data per pre-generated batch (default 1000)",
    )
    parser.add_argument(
        "--novelty-cap",
        type=int,
        default=DEFAULT_NOVELTY_CAP,
        help="FIFO cap on the unique-sequence tracker (default 5M; "
             "~320MB at saturation).",
    )
    parser.add_argument(
        "--spatial-sample-size",
        type=int,
        default=DEFAULT_SPATIAL_SAMPLE_SIZE,
        help="Number of neighbor/global pairs sampled per snapshot for "
             "spatial correlation metrics (default 2000).",
    )
    parser.add_argument(
        "--spatial-threshold",
        type=float,
        default=DEFAULT_SPATIAL_THRESHOLD,
        help="Spatial structure ratio (neighbor/global similarity) above "
             "which time-to-first-replicator fires (default 2.0).",
    )
    parser.add_argument(
        "--save-state",
        type=str,
        default=None,
        help="Save checkpoint (.npz) at end of run. ~2MB: grid + epoch + seed.",
    )
    parser.add_argument(
        "--load-state",
        type=str,
        default=None,
        help="Resume from checkpoint. --num-epochs is additional epochs from "
             "the checkpoint. Grid dimensions must match. novel_count resets.",
    )
    args = parser.parse_args()

    if args.grid_width * args.grid_height != args.num_programs:
        raise ValueError("grid_width * grid_height must equal num_programs")
    if args.frame_every <= 0:
        raise ValueError("--frame-every must be > 0")
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")
    if args.tape_size != 64:
        raise ValueError("--tape-size must be 64 to render each tape as an 8x8 grid")

    start_epoch = 0
    first_valid_epoch = None
    first_replicator_epoch = None

    if args.load_state:
        ckpt = load_checkpoint(Path(args.load_state))
        programs = ckpt["programs"]
        start_epoch = ckpt["epoch"]
        first_valid_epoch = ckpt["first_valid_epoch"]
        first_replicator_epoch = ckpt["first_replicator_epoch"]
        # Derive a deterministic continuation seed from original seed + epoch
        cont_seed = ckpt["seed"] ^ start_epoch
        rng = np.random.default_rng(cont_seed)
        gw, gh, ts = programs.shape
        if gw != args.grid_width or gh != args.grid_height:
            raise ValueError(
                f"checkpoint grid {gw}x{gh} doesn't match "
                f"--grid-width {args.grid_width} --grid-height {args.grid_height}"
            )
        print(f"resumed from checkpoint: epoch {start_epoch}, seed {ckpt['seed']}")
    else:
        rng = np.random.default_rng(args.seed)
        programs = sample_random_bytes(
            rng,
            args.grid_width * args.grid_height * args.tape_size,
            args.op_density_factor,
            OPCODE_TOKENS,
            NON_OPCODE_TOKENS,
        ).reshape(args.grid_width, args.grid_height, args.tape_size)

    mp4_path = Path(args.mp4_path)
    metrics_path = (
        Path(args.metrics_path) if args.metrics_path else mp4_path.with_suffix(".csv")
    )
    metrics_log = run_epochs(
        programs,
        args.num_epochs,
        args.mutation_rate,
        rng,
        frame_every=args.frame_every,
        mp4_path=mp4_path,
        metrics_path=metrics_path,
        fps=args.fps,
        neighbor_radius=args.neighbor_radius,
        rng_batch_size=args.rng_batch_size,
        op_density_factor=args.op_density_factor,
        novelty_cap=args.novelty_cap,
        spatial_sample_size=args.spatial_sample_size,
        spatial_threshold=args.spatial_threshold,
        seed=args.seed if not args.load_state else cont_seed,
        start_epoch=start_epoch,
        first_valid_epoch=first_valid_epoch,
        first_replicator_epoch=first_replicator_epoch,
    )
    print(f"wrote MP4:     {mp4_path.resolve()}")
    print(f"wrote metrics: {metrics_path.resolve()}")

    if args.save_state:
        final_epoch = start_epoch + args.num_epochs
        # Extract onset milestones from the last metrics row
        fve = metrics_log[-1]["first_valid_epoch"] if metrics_log else first_valid_epoch
        fre = metrics_log[-1]["first_replicator_epoch"] if metrics_log else first_replicator_epoch
        save_checkpoint(
            Path(args.save_state), programs, final_epoch,
            args.seed if not args.load_state else ckpt["seed"],
            fve, fre,
        )

    if metrics_log:
        peak = max(metrics_log, key=lambda m: m["high_order_entropy"])
        peak_h = peak["high_order_entropy"]
        peak_epoch = peak["epoch"]
        if peak_h >= TRANSITION_THRESHOLD:
            first_cross = next(
                m for m in metrics_log if m["high_order_entropy"] >= TRANSITION_THRESHOLD
            )
            print(
                f"phase transition: DETECTED — high-order entropy first crossed "
                f"{TRANSITION_THRESHOLD:.1f} at epoch {first_cross['epoch']}, "
                f"peaked at H={peak_h:.2f} at epoch {peak_epoch}"
            )
        else:
            print(
                f"phase transition: not detected — max high-order entropy "
                f"{peak_h:.2f} (threshold {TRANSITION_THRESHOLD:.1f}) at epoch {peak_epoch}"
            )
