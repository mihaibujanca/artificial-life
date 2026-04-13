"""3D BFF universe with interactive Three.js visualization.

Runs the same BFF interpreter on a 3D grid of programs, served to a browser
via websocket for real-time mouse-interactive exploration.

Usage:
    uv run main_3d.py --seed 1 --grid-size 20
    # then open http://localhost:8765 in a browser
"""

import argparse
import asyncio
import json
import struct
import threading
import time
from pathlib import Path

import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

# Reuse BFF engine from the 2D simulation — it doesn't care about topology
from main import (
    NON_OPCODE_TOKENS,
    OPCODE_TOKENS,
    build_color_lut,
    run_epoch_pairs,
    select_pairs,
)
from rng_batch import sample_random_bytes

# ── 3D neighborhood ────────────────────────────────────────────────────


def build_neighborhood_3d(
    w: int, h: int, d: int, radius: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Build neighbor tables for a 3D grid with Von Neumann-style radius."""
    num_programs = w * h * d
    side = 2 * radius + 1
    max_neighbors = side**3 - 1
    neighbors = np.full((num_programs, max_neighbors), -1, dtype=np.int32)
    neighbor_counts = np.zeros(num_programs, dtype=np.int32)

    for x in range(w):
        x_lo, x_hi = max(0, x - radius), min(w, x + radius + 1)
        for y in range(h):
            y_lo, y_hi = max(0, y - radius), min(h, y + radius + 1)
            for z in range(d):
                z_lo, z_hi = max(0, z - radius), min(d, z + radius + 1)
                idx = (x * h + y) * d + z
                count = 0
                for nx in range(x_lo, x_hi):
                    for ny in range(y_lo, y_hi):
                        for nz in range(z_lo, z_hi):
                            if nx == x and ny == y and nz == z:
                                continue
                            neighbors[idx, count] = (nx * h + ny) * d + nz
                            count += 1
                neighbor_counts[idx] = count

    return neighbors, neighbor_counts


# ── RNG for 3D (simplified — no double buffer for the smaller grid) ─────


class SimpleRNG:
    """Lightweight RNG for the 3D simulation — no double buffering needed
    at 8000 programs since RNG is ~10% of wall time vs BFF execution."""

    def __init__(
        self,
        rng: np.random.Generator,
        num_programs: int,
        neighbors: np.ndarray,
        neighbor_counts: np.ndarray,
        mutation_rate: float,
        tape_size: int,
        op_density_factor: float,
    ):
        self.rng = rng
        self.num_programs = num_programs
        self.neighbors = neighbors
        self.neighbor_counts = neighbor_counts
        self.mutation_rate = mutation_rate
        self.num_cells = num_programs * tape_size
        self.op_density_factor = op_density_factor
        self.rows = np.arange(num_programs, dtype=np.int32)
        self.valid_rows = self.rows[neighbor_counts > 0]
        self.valid_counts = neighbor_counts[self.valid_rows]
        self.all_valid = self.valid_rows.size == num_programs

    def next_epoch(self):
        rng = self.rng
        order = rng.permutation(self.num_programs).astype(np.int32, copy=False)

        proposals = np.full(self.num_programs, -1, dtype=np.int32)
        if self.all_valid:
            choices = rng.integers(0, self.neighbor_counts)
            proposals[:] = self.neighbors[self.rows, choices]
        else:
            choices = rng.integers(0, self.valid_counts)
            proposals[self.valid_rows] = self.neighbors[self.valid_rows, choices]

        # Mutations
        mut_count = 0
        mut_idx = np.empty(0, dtype=np.int32)
        mut_vals = np.empty(0, dtype=np.uint8)
        if self.mutation_rate > 0:
            mut_count = rng.binomial(self.num_cells, self.mutation_rate)
            if mut_count > 0:
                mut_idx = rng.choice(self.num_cells, size=mut_count, replace=False).astype(np.int32)
                mut_vals = sample_random_bytes(
                    rng, mut_count, self.op_density_factor,
                    OPCODE_TOKENS, NON_OPCODE_TOKENS,
                )

        return order, proposals, (mut_count, mut_idx, mut_vals)


# ── Simulation loop (runs in a background thread) ──────────────────────


class Simulation:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.paused = False
        self.epoch = 0
        self.epochs_per_sec = 0.0
        self.lock = threading.Lock()

        s = args.grid_size
        self.grid_w = self.grid_h = self.grid_d = s
        self.num_programs = s * s * s
        self.tape_size = args.tape_size

        rng = np.random.default_rng(args.seed)
        self.programs_flat = sample_random_bytes(
            rng,
            self.num_programs * self.tape_size,
            args.op_density_factor,
            OPCODE_TOKENS,
            NON_OPCODE_TOKENS,
        ).reshape(self.num_programs, self.tape_size)

        neighbors, neighbor_counts = build_neighborhood_3d(
            s, s, s, radius=args.neighbor_radius
        )
        self.rng_source = SimpleRNG(
            rng, self.num_programs, neighbors, neighbor_counts,
            args.mutation_rate, self.tape_size, args.op_density_factor,
        )

        self.color_lut = build_color_lut()  # sent to viewer once on connect
        self.pairs = np.empty((self.num_programs // 2, 2), dtype=np.int32)
        self.taken = np.empty(self.num_programs, dtype=np.uint8)

        # Frame data shared with websocket server (raw tape bytes)
        self._frame_data: bytes = b""
        self._frame_epoch: int = 0
        self._frame_ready = threading.Event()

    def run(self):
        """Main simulation loop — called from a background thread."""
        pairs = self.pairs
        taken = self.taken
        programs = self.programs_flat
        frame_every = self.args.frame_every

        # Pre-warm numba
        self._build_frame()

        t0 = time.monotonic()
        count = 0

        while self.running:
            if self.paused:
                time.sleep(0.05)
                t0 = time.monotonic()
                count = 0
                continue

            order, proposals, (mut_count, mut_idx, mut_vals) = self.rng_source.next_epoch()

            proposals_buf = proposals.copy()
            pair_count = select_pairs(order, proposals_buf, pairs, taken)
            run_epoch_pairs(programs, pairs, pair_count)

            if mut_count > 0:
                programs.ravel()[mut_idx] = mut_vals

            self.epoch += 1
            count += 1

            if count % frame_every == 0:
                self._build_frame()
                elapsed = time.monotonic() - t0
                if elapsed > 0:
                    self.epochs_per_sec = count / elapsed

            # Reset counter periodically to keep eps accurate
            if count >= 500:
                t0 = time.monotonic()
                count = 0

    def _build_frame(self):
        # Send raw tape data — viewer computes colors client-side
        header = struct.pack("<II", self.epoch, self.num_programs)
        with self.lock:
            self._frame_data = header + self.programs_flat.tobytes()
            self._frame_epoch = self.epoch
        self._frame_ready.set()

    def get_frame(self) -> bytes:
        with self.lock:
            return self._frame_data


# ── Websocket + HTTP server ─────────────────────────────────────────────

VIEWER_HTML = Path(__file__).parent / "web" / "viewer_3d.html"


async def ws_handler(websocket: ServerConnection, sim: Simulation):
    """Send config on connect, then stream frames."""
    config = json.dumps({
        "type": "config",
        "gridW": sim.grid_w,
        "gridH": sim.grid_h,
        "gridD": sim.grid_d,
        "numPrograms": sim.num_programs,
        "tapeSize": sim.tape_size,
        "opcodes": OPCODE_TOKENS.tolist(),
        "colorLUT": sim.color_lut.tolist(),  # 256 x [R,G,B]
    })
    await websocket.send(config)

    last_epoch = -1
    try:
        while sim.running:
            # Non-blocking wait: yield to event loop while sim catches up
            await asyncio.sleep(0.033)  # ~30 fps max to browser

            frame = sim.get_frame()
            if not frame:
                continue

            epoch = sim.epoch
            if epoch == last_epoch:
                continue
            last_epoch = epoch

            await websocket.send(frame)

            stats = json.dumps({
                "type": "stats",
                "epoch": sim.epoch,
                "eps": round(sim.epochs_per_sec, 1),
            })
            await websocket.send(stats)

    except Exception:
        pass


def http_handler(connection: ServerConnection, request: Request) -> Response | None:
    """Serve the viewer HTML on regular HTTP GET (skip WebSocket upgrades)."""
    # Don't intercept WebSocket upgrade requests
    if "Upgrade" in request.headers and request.headers["Upgrade"].lower() == "websocket":
        return None
    if request.path in ("/", "/index.html"):
        body = VIEWER_HTML.read_bytes()
        headers = Headers([("Content-Type", "text/html; charset=utf-8")])
        return Response(200, "OK", headers, body)
    return None


async def run_server(sim: Simulation, host: str, port: int):
    async with serve(
        lambda ws: ws_handler(ws, sim),
        host,
        port,
        process_request=http_handler,
        max_size=2**20,  # 1MB — raw tapes are ~512KB
    ) as server:
        print(f"\n  3D BFF Universe — open http://{host}:{port} in your browser\n")
        await asyncio.Future()  # run forever


def main():
    parser = argparse.ArgumentParser(description="3D BFF Universe with Three.js viewer")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--grid-size", type=int, default=20,
                        help="Side length of the cubic grid (default 20 → 8000 programs)")
    parser.add_argument("--tape-size", type=int, default=64)
    parser.add_argument("--mutation-rate", type=float, default=0.024 / 100.0)
    parser.add_argument("--neighbor-radius", type=int, default=2)
    parser.add_argument("--frame-every", type=int, default=5,
                        help="Send a frame to the viewer every N epochs (default 5)")
    parser.add_argument("--op-density-factor", type=float, default=1.0)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    np.seterr(over="ignore", under="ignore")

    print(f"Grid: {args.grid_size}³ = {args.grid_size**3} programs")
    print(f"Building 3D neighborhood (radius {args.neighbor_radius})...")

    sim = Simulation(args)

    # Start simulation in background thread
    sim_thread = threading.Thread(target=sim.run, daemon=True)
    sim_thread.start()

    print("Simulation started. Warming numba JIT...")

    try:
        asyncio.run(run_server(sim, args.host, args.port))
    except KeyboardInterrupt:
        sim.running = False
        print("\nShutting down.")


if __name__ == "__main__":
    main()
