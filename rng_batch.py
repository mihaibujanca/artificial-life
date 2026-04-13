"""Double-buffered RNG pre-generation for the BFF simulation.

Generates batches of random numbers (permutations, neighbor choices, mutation
data) in a background thread so the main thread never blocks on RNG calls.
"""

import threading
from dataclasses import dataclass

import numpy as np

# ~13 sigma above mean for binomial(2_073_600, 0.00024) ≈ 498
MAX_MUTATIONS = 800


def sample_random_bytes(
    rng: np.random.Generator,
    n: int,
    op_density_factor: float,
    opcode_tokens: np.ndarray,
    non_opcode_tokens: np.ndarray,
) -> np.ndarray:
    """Sample n bytes with a tunable opcode-to-noop density.

    op_density_factor=1.0 reproduces uniform [0, 256): every byte (opcode or
    non-opcode) has probability 1/256. Larger values raise the per-byte
    probability of an opcode (clipped at 1.0); smaller values lower it.
    Used by both the initial soup and background mutations so the knob
    applies uniformly to every random byte the simulation generates.
    """
    if op_density_factor == 1.0:
        # Fast path: uniform [0, 256) — identical RNG sequence to the
        # original rng.integers() call, preserving seeded reproducibility.
        return rng.integers(0, 256, size=n, dtype=np.uint8)
    p_op = min(1.0, max(0.0, op_density_factor) * len(opcode_tokens) / 256.0)
    is_op = rng.random(n) < p_op
    n_op = int(is_op.sum())
    out = np.empty(n, dtype=np.uint8)
    out[is_op] = opcode_tokens[rng.integers(0, len(opcode_tokens), size=n_op)]
    out[~is_op] = non_opcode_tokens[
        rng.integers(0, len(non_opcode_tokens), size=n - n_op)
    ]
    return out


@dataclass(slots=True)
class RNGBatch:
    """Pre-generated random data for a batch of epochs."""

    orders: np.ndarray       # (batch_size, num_programs) int32
    proposals: np.ndarray    # (batch_size, num_programs) int32
    mut_counts: np.ndarray   # (batch_size,) int32
    mut_indices: np.ndarray  # (batch_size, MAX_MUTATIONS) int32
    mut_values: np.ndarray   # (batch_size, MAX_MUTATIONS) uint8


def generate_batch(
    rng: np.random.Generator,
    batch_size: int,
    num_programs: int,
    num_cells: int,
    mutation_rate: float,
    neighbors: np.ndarray,
    neighbor_counts: np.ndarray,
    valid_rows: np.ndarray,
    valid_neighbor_counts: np.ndarray,
    all_rows_valid: bool,
    op_density_factor: float,
    opcode_tokens: np.ndarray,
    non_opcode_tokens: np.ndarray,
) -> RNGBatch:
    """Fill one batch of pre-generated random data for the BFF main loop."""
    orders = np.empty((batch_size, num_programs), dtype=np.int32)
    proposals = np.empty((batch_size, num_programs), dtype=np.int32)
    mut_counts = np.empty(batch_size, dtype=np.int32)
    mut_indices = np.empty((batch_size, MAX_MUTATIONS), dtype=np.int32)
    mut_values = np.empty((batch_size, MAX_MUTATIONS), dtype=np.uint8)

    rows = np.arange(num_programs, dtype=np.int32)

    for i in range(batch_size):
        orders[i] = rng.permutation(num_programs).astype(np.int32, copy=False)

        if all_rows_valid:
            choices = rng.integers(0, neighbor_counts)
            proposals[i] = neighbors[rows, choices]
        else:
            proposals[i] = -1
            choices = rng.integers(0, valid_neighbor_counts)
            proposals[i, valid_rows] = neighbors[valid_rows, choices]

        if mutation_rate > 0:
            count = rng.binomial(num_cells, mutation_rate)
            count = min(count, MAX_MUTATIONS)
            mut_counts[i] = count
            if count > 0:
                mut_indices[i, :count] = rng.choice(
                    num_cells, size=count, replace=False
                )
                mut_values[i, :count] = sample_random_bytes(
                    rng, count, op_density_factor, opcode_tokens, non_opcode_tokens
                )
        else:
            mut_counts[i] = 0

    return RNGBatch(orders, proposals, mut_counts, mut_indices, mut_values)


class RNGDoubleBuffer:
    """Double-buffered RNG: background thread fills next batch while main consumes current."""

    def __init__(
        self,
        rng: np.random.Generator,
        batch_size: int,
        num_programs: int,
        num_cells: int,
        mutation_rate: float,
        neighbors: np.ndarray,
        neighbor_counts: np.ndarray,
        valid_rows: np.ndarray,
        valid_neighbor_counts: np.ndarray,
        all_rows_valid: bool,
        op_density_factor: float,
        opcode_tokens: np.ndarray,
        non_opcode_tokens: np.ndarray,
    ):
        self._rng = rng
        self._batch_size = batch_size
        self._gen_args = (
            num_programs,
            num_cells,
            mutation_rate,
            neighbors,
            neighbor_counts,
            valid_rows,
            valid_neighbor_counts,
            all_rows_valid,
            op_density_factor,
            opcode_tokens,
            non_opcode_tokens,
        )

        self._current: RNGBatch | None = None
        self._next: RNGBatch | None = None
        self._next_ready = threading.Event()
        self._stop_flag = threading.Event()
        self._epoch_in_batch = 0

        # Generate first batch synchronously so epoch 0 has no wait
        self._current = generate_batch(self._rng, self._batch_size, *self._gen_args)

        # Start background thread for the next batch
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _generate_next(self) -> None:
        self._next = generate_batch(self._rng, self._batch_size, *self._gen_args)
        self._next_ready.set()

    def _worker(self) -> None:
        # Generate first "next" batch immediately
        self._generate_next()

        while not self._stop_flag.is_set():
            # Wait until the main thread swaps and clears the event
            self._stop_flag.wait(timeout=0.001)
            if self._stop_flag.is_set():
                break
            if not self._next_ready.is_set():
                self._generate_next()

    def get_epoch(self) -> tuple[np.ndarray, np.ndarray, tuple[int, np.ndarray, np.ndarray]]:
        """Return (order, proposals, (mut_count, mut_indices, mut_values)) for one epoch."""
        i = self._epoch_in_batch

        if i >= self._batch_size:
            # Swap to next batch
            self._next_ready.wait()
            self._current = self._next
            self._next = None
            self._next_ready.clear()
            # Background thread will pick up and start generating
            self._epoch_in_batch = 0
            i = 0

        batch = self._current
        count = int(batch.mut_counts[i])
        result = (
            batch.orders[i],
            batch.proposals[i],
            (count, batch.mut_indices[i, :count], batch.mut_values[i, :count]),
        )
        self._epoch_in_batch = i + 1
        return result

    def stop(self) -> None:
        self._stop_flag.set()
        self._next_ready.set()  # unblock if waiting
        self._thread.join(timeout=2.0)
