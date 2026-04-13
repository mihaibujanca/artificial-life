"""Dashboard metrics for the BFF artificial-life simulation.

Implements the metrics specified in docs/minimal_dashboard_metrics.md.

Replication detection uses spatial correlation: in BFF, the only mechanism for
bytes to move between programs is DOT and COMMA during pair execution. So
positional byte matches between neighbors that exceed the global baseline are
the physical trace of copying — not a proxy, the actual signal. Programs
without DOT/COMMA are filtered out since they can't cause or be products of
replication.

K-mer (substring frequency) statistics are kept as structural diversity
descriptors, not replication metrics.

All work runs at snapshot cadence (every `frame_every` epochs) — none of it
touches the hot path.
"""

import collections
import csv
from pathlib import Path

import brotli
import numpy as np
from numba import njit

# Byte constants — duplicated from main.py to avoid circular import.
# Must stay in sync with main.py:20-23.
LBRACK = ord("[")
RBRACK = ord("]")
DOT = ord(".")
COMMA = ord(",")
OPCODE_TOKENS = np.array(
    [ord(c) for c in "<>{}-+.,[]"], dtype=np.uint8
)

DEFAULT_NOVELTY_CAP = 5_000_000
DEFAULT_SPATIAL_SAMPLE_SIZE = 2000
DEFAULT_SPATIAL_THRESHOLD = 2.0


# ---------------------------------------------------------------------------
# Spatial correlation — replication detection
# ---------------------------------------------------------------------------

class SpatialCorrelationTracker:
    """Detects local replication by comparing neighbor vs global similarity.

    In BFF, DOT and COMMA are the only byte-transfer instructions. Programs
    without either are filtered out — they can't cause or be products of
    replication. Among the remaining "copy-capable" programs, we sample
    neighbor pairs and random global pairs, then compare positional byte
    match rates. A ratio (neighbor / global) significantly above 1.0 means
    local copying is happening.
    """

    def __init__(
        self,
        neighbors: np.ndarray,
        neighbor_counts: np.ndarray,
        max_neighbors: int,
        sample_size: int = DEFAULT_SPATIAL_SAMPLE_SIZE,
        seed: int = 0,
    ):
        self.neighbors = neighbors
        self.neighbor_counts = neighbor_counts
        self.max_neighbors = max_neighbors
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)
        self.prev_neighbor_similarity: float | None = None

    def compute(self, flat_tapes: np.ndarray) -> dict:
        """Compute spatial correlation metrics for one snapshot.

        flat_tapes: shape (num_programs, tape_size), dtype uint8.
        """
        num_programs, tape_size = flat_tapes.shape

        # Copy-capable filter: has DOT or COMMA.
        has_copy = (
            np.any(flat_tapes == DOT, axis=1) | np.any(flat_tapes == COMMA, axis=1)
        )
        cc_indices = np.where(has_copy)[0]
        copy_capable_frac = float(cc_indices.size) / num_programs

        if cc_indices.size < 2:
            result = self._empty_result(copy_capable_frac)
            self.prev_neighbor_similarity = None
            return result

        # --- Neighbor pairs (both copy-capable) ---
        # Sample source programs from copy-capable set, pick random neighbor
        # slot, filter to valid (non -1) copy-capable neighbors.
        oversample = self.sample_size * 4
        src = self.rng.choice(cc_indices, size=oversample)
        nbr_slot = self.rng.integers(0, self.max_neighbors, size=oversample)
        dst = self.neighbors[src, nbr_slot]
        valid = (dst >= 0) & has_copy[dst]
        src_n = src[valid][: self.sample_size]
        dst_n = dst[valid][: self.sample_size]

        if src_n.size < 10:
            result = self._empty_result(copy_capable_frac)
            self.prev_neighbor_similarity = None
            return result

        neighbor_match = (
            (flat_tapes[src_n] == flat_tapes[dst_n]).sum(axis=1).astype(np.float64)
            / tape_size
        )
        neighbor_similarity = float(neighbor_match.mean())

        # Fraction of sampled neighbor pairs with high similarity.
        high_sim_frac = float((neighbor_match > 0.1).mean())

        # --- Global pairs (both copy-capable) ---
        g_src = self.rng.choice(cc_indices, size=self.sample_size)
        g_dst = self.rng.choice(cc_indices, size=self.sample_size)
        global_match = (
            (flat_tapes[g_src] == flat_tapes[g_dst]).sum(axis=1).astype(np.float64)
            / tape_size
        )
        global_similarity = float(global_match.mean())

        # Spatial structure ratio.
        if global_similarity > 0:
            spatial_structure = neighbor_similarity / global_similarity
        else:
            spatial_structure = 1.0

        # Replication rate: change in neighbor similarity since last snapshot.
        if self.prev_neighbor_similarity is not None:
            replication_rate = neighbor_similarity - self.prev_neighbor_similarity
        else:
            replication_rate = 0.0
        self.prev_neighbor_similarity = neighbor_similarity

        return {
            "copy_capable_frac": copy_capable_frac,
            "neighbor_similarity": neighbor_similarity,
            "global_similarity": global_similarity,
            "spatial_structure": spatial_structure,
            "high_sim_neighbor_frac": high_sim_frac,
            "replication_rate": replication_rate,
        }

    @staticmethod
    def _empty_result(copy_capable_frac: float) -> dict:
        return {
            "copy_capable_frac": copy_capable_frac,
            "neighbor_similarity": 0.0,
            "global_similarity": 0.0,
            "spatial_structure": 1.0,
            "high_sim_neighbor_frac": 0.0,
            "replication_rate": 0.0,
        }


# ---------------------------------------------------------------------------
# Novelty tracking
# ---------------------------------------------------------------------------

class NoveltyTracker:
    """Counts unique 64-byte sequences seen for the first time in each snapshot.

    Memory bounded by `cap` via FIFO eviction.
    """

    def __init__(self, cap: int = DEFAULT_NOVELTY_CAP):
        self.cap = cap
        self.seen: set[bytes] = set()
        self.fifo: collections.deque[bytes] = collections.deque()

    def update(self, programs: np.ndarray) -> int:
        flat_tapes = programs.reshape(-1, programs.shape[-1])
        novel = 0
        for row in flat_tapes:
            key = row.tobytes()
            if key in self.seen:
                continue
            novel += 1
            self.seen.add(key)
            self.fifo.append(key)
            if len(self.fifo) > self.cap:
                evicted = self.fifo.popleft()
                self.seen.discard(evicted)
        return novel


# ---------------------------------------------------------------------------
# Onset tracking
# ---------------------------------------------------------------------------

class OnsetTracker:
    """Records the first epoch at which validity and spatial replication fire."""

    def __init__(self, spatial_threshold: float = DEFAULT_SPATIAL_THRESHOLD):
        self.spatial_threshold = spatial_threshold
        self.first_valid_epoch: int | None = None
        self.first_replicator_epoch: int | None = None

    def update(self, epoch: int, valid_count: int, spatial_structure: float) -> None:
        if self.first_valid_epoch is None and valid_count > 0:
            self.first_valid_epoch = epoch
        if self.first_replicator_epoch is None and spatial_structure >= self.spatial_threshold:
            self.first_replicator_epoch = epoch


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------

def compute_fast_validity(programs: np.ndarray) -> int:
    """Count programs with balanced bracket counts AND at least one DOT/COMMA."""
    flat_tapes = programs.reshape(-1, programs.shape[-1])
    lbrack_counts = (flat_tapes == LBRACK).sum(axis=1)
    rbrack_counts = (flat_tapes == RBRACK).sum(axis=1)
    has_copy = ((flat_tapes == DOT) | (flat_tapes == COMMA)).any(axis=1)
    balanced = lbrack_counts == rbrack_counts
    return int((balanced & has_copy).sum())


# ---------------------------------------------------------------------------
# Top-level snapshot
# ---------------------------------------------------------------------------

def compute_snapshot_metrics(
    programs: np.ndarray,
    epoch: int,
    spatial_tracker: SpatialCorrelationTracker,
    novelty_tracker: NoveltyTracker,
    onset_tracker: OnsetTracker,
    num_programs: int,
) -> dict:
    """Compute the full dashboard metrics dict for one snapshot."""
    # --- Paper metrics (unchanged) ---
    flat = programs.ravel()
    n = int(flat.size)
    counts = np.bincount(flat, minlength=256)
    nonzero = counts[counts > 0].astype(np.float64) / n
    shannon = float(-(nonzero * np.log2(nonzero)).sum())

    compressed_bytes = len(brotli.compress(flat.tobytes(), quality=0))
    k_bits_per_byte = compressed_bytes * 8.0 / n
    high_order_entropy = shannon - k_bits_per_byte

    grid_w, grid_h, tape_size = programs.shape
    flat_tapes = programs.reshape(num_programs, tape_size)
    _void = flat_tapes.view(np.dtype((np.void, flat_tapes.shape[1]))).ravel()
    _, seq_counts = np.unique(_void, return_counts=True)
    unique_tapes = int(seq_counts.size)
    seq_probs = seq_counts.astype(np.float64) / num_programs
    raw_seq_entropy = float(-(seq_probs * np.log2(seq_probs)).sum())

    opcode_pct = 100.0 * float(counts[OPCODE_TOKENS].sum()) / n

    # --- Validity ---
    valid_count = compute_fast_validity(programs)
    f_valid = valid_count / num_programs

    # --- Spatial correlation (replication detection) ---
    spatial = spatial_tracker.compute(flat_tapes)

    # --- Novelty ---
    novel_count = novelty_tracker.update(programs)

    # --- Onset triggers ---
    onset_tracker.update(epoch, valid_count, spatial["spatial_structure"])

    return {
        "shannon": shannon,
        "k_bits_per_byte": k_bits_per_byte,
        "high_order_entropy": high_order_entropy,
        "unique_tapes": unique_tapes,
        "opcode_pct": opcode_pct,
        "raw_seq_entropy": raw_seq_entropy,
        "f_valid": f_valid,
        "copy_capable_frac": spatial["copy_capable_frac"],
        "neighbor_similarity": spatial["neighbor_similarity"],
        "global_similarity": spatial["global_similarity"],
        "spatial_structure": spatial["spatial_structure"],
        "high_sim_neighbor_frac": spatial["high_sim_neighbor_frac"],
        "replication_rate": spatial["replication_rate"],
        "novel_count": novel_count,
        "first_valid_epoch": onset_tracker.first_valid_epoch,
        "first_replicator_epoch": onset_tracker.first_replicator_epoch,
    }


def save_metrics_csv(metrics: list[dict], path: Path) -> None:
    if not metrics:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["epoch"] + [k for k in metrics[0] if k != "epoch"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def _make_programs(rows: list[bytes], tape_size: int = 64) -> np.ndarray:
    n = len(rows)
    arr = np.zeros((1, n, tape_size), dtype=np.uint8)
    for i, row in enumerate(rows):
        padded = row + b"\x00" * (tape_size - len(row))
        arr[0, i] = np.frombuffer(padded[:tape_size], dtype=np.uint8)
    return arr


def _smoke_test() -> None:
    print("running metrics.py smoke tests...")

    # Test 1: spatial correlation — a local cluster of identical programs
    # produces spatial_structure > 1. 10x10 grid, left half (x=0..4, 50
    # programs) identical, right half (x=5..9) random. All have DOT so
    # they pass copy-capable filter. The left half's neighbor pairs are
    # perfectly similar, dominating the neighbor signal.
    tape_size = 64
    n_test = 100
    template = bytes([DOT, LBRACK, RBRACK, COMMA]) + b"\x42" * 60
    rng_test = np.random.default_rng(123)
    flat_tapes = np.zeros((n_test, tape_size), dtype=np.uint8)
    for x in range(10):
        for y in range(10):
            idx = x * 10 + y
            if x < 5:
                flat_tapes[idx] = np.frombuffer(template, dtype=np.uint8)
            else:
                row = rng_test.integers(0, 256, size=tape_size, dtype=np.uint8)
                row[0] = DOT
                flat_tapes[idx] = row

    neighbors = np.full((n_test, 8), -1, dtype=np.int32)
    neighbor_counts = np.zeros(n_test, dtype=np.int32)
    for x in range(10):
        for y in range(10):
            idx = x * 10 + y
            c = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 10 and 0 <= ny < 10:
                        neighbors[idx, c] = nx * 10 + ny
                        c += 1
            neighbor_counts[idx] = c

    tracker = SpatialCorrelationTracker(
        neighbors, neighbor_counts, max_neighbors=8, sample_size=500, seed=42
    )
    result = tracker.compute(flat_tapes)
    assert result["spatial_structure"] > 1.0, (
        f"spatial_structure={result['spatial_structure']:.2f} should > 1.0"
    )
    print(f"  test 4 passed: spatial correlation (structure={result['spatial_structure']:.2f})")

    # Test 5: NoveltyTracker FIFO eviction.
    nov = NoveltyTracker(cap=10)
    for batch_id in range(15):
        seq = bytes([batch_id] * 64)
        prog = np.array([[np.frombuffer(seq, dtype=np.uint8)]], dtype=np.uint8)
        novel = nov.update(prog)
        assert novel == 1
    assert len(nov.seen) == 10
    for batch_id in range(5):
        assert bytes([batch_id] * 64) not in nov.seen
    print("  test 5 passed: NoveltyTracker FIFO eviction")

    # Test 6: OnsetTracker — first_valid is idempotent, first_replicator
    # fires on spatial_structure threshold.
    onset = OnsetTracker(spatial_threshold=2.0)
    onset.update(epoch=5, valid_count=1, spatial_structure=1.0)
    assert onset.first_valid_epoch == 5
    assert onset.first_replicator_epoch is None
    onset.update(epoch=10, valid_count=10, spatial_structure=1.5)
    assert onset.first_valid_epoch == 5  # not overwritten
    assert onset.first_replicator_epoch is None  # below threshold
    onset.update(epoch=20, valid_count=10, spatial_structure=2.5)
    assert onset.first_replicator_epoch == 20
    onset.update(epoch=30, valid_count=10, spatial_structure=3.0)
    assert onset.first_replicator_epoch == 20  # not overwritten
    print("  test 6 passed: OnsetTracker thresholds")

    # Test 7: compute_fast_validity.
    rows = [
        bytes([LBRACK, RBRACK, DOT]) + b"\x00" * 61,       # valid
        bytes([LBRACK, DOT]) + b"\x00" * 62,                # unbalanced
        bytes([LBRACK, RBRACK]) + b"\x00" * 62,             # no copy
        bytes([RBRACK, LBRACK, DOT]) + b"\x00" * 61,        # valid (known FP)
    ]
    programs = _make_programs(rows)
    assert compute_fast_validity(programs) == 2
    print("  test 7 passed: fast validity")

    print("all smoke tests passed.")


if __name__ == "__main__":
    _smoke_test()
