# GPU & Native C Interpreter Investigation

Investigated April 2026. Attempting to speed up the BFF interpreter, which is 88% of epoch time.

## Baseline

Numba `@njit(parallel=True)` with `prange` across 12 CPU cores: **~360 epochs/s** (2.8ms/epoch). The BFF interpreter (`run_epoch_pairs`) accounts for ~1.9ms (67%), numpy RNG for ~0.7ms (24%).

## What helped

**RNG double-buffering** (`rng_batch.py`): background thread pre-generates permutations, neighbor proposals, and mutation data while the main thread runs BFF. Both numpy RNG and numba release the GIL, so they genuinely overlap. Result: **~460 epochs/s** (28% faster). RNG cost drops from 24% to <1%.

## What didn't help

### Metal GPU backend (Apple Silicon)

Built a native Objective-C dylib (`bff_metal_native.m`) called via ctypes to minimize PyObjC bridge overhead. Zero-copy numpy views of Metal shared-memory buffers. Verified byte-equal to numba across 20 seeds + 100-epoch end-to-end test.

**Result: ~146 epochs/s — 2.5x slower than numba.**

Per-epoch breakdown:
- GPU dispatch: 6.0ms (93.8%) — the actual compute, not overhead
- select_pairs: 0.4ms
- ctypes overhead: negligible (~0.01ms)

Root cause: BFF interpretation is branch-heavy sequential code (10 opcodes, `[]` bracket loops up to 8192 steps). The GPU's SIMD model forces all 32 threads in a SIMD group to wait for the slowest thread. With random programs containing `[]` loops, many threads hit the full 8192-step budget, dragging down entire SIMD groups.

Tried SIMD-group ballot early exit (`simd_all(done)`) and a 256-entry OPCODE_ID lookup table to skip non-opcodes faster. Neither measurably helped — the tail latency from long-running threads dominates.

The reference CUDA implementation (cubff at `github.com/paradigms-of-intelligence/cubff`) uses the same approach: one thread per pair, 32 threads per block, same 8192 step budget, no warp-level divergence optimizations. It works on NVIDIA because discrete GPUs have 3,000-7,000 CUDA cores vs Apple Silicon's ~128-1024 GPU ALUs — they mask the inefficiency with brute-force parallelism.

### Native C dylib (GCD parallelism)

Built a C interpreter with `dispatch_apply` (GCD work-stealing), compiled with `-O3 -arch arm64 -mcpu=native`. Used `__builtin_expect` for the NOP fast path, unsigned bounds check trick, OPCODE_ID lookup table, and chunked GCD dispatch.

**Result: ~340 epochs/s — no improvement over numba.**

Numba uses LLVM, same compiler backend as clang. For uint8 arithmetic with simple branches and parallel loops, numba generates essentially identical arm64 machine code. The `__builtin_expect` hints and GCD work-stealing don't improve on numba's existing JIT output and thread pool.

## Conclusion

The BFF interpreter at ~2ms for 16,200 pairs is genuinely compute-bound at the hardware limit for this algorithm. The 8192-step budget with variable-length `[]` loops is the fundamental bottleneck. To go faster would require algorithmic changes (lower step budget, precomputed bracket tables, or a different execution model), not implementation-level optimizations.
