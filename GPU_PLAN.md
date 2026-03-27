# GPU Acceleration Plan — CUDA Visibility Precompute

## Goal

Replace the CPU visibility precompute (106s on 10K buildings) with GPU-accelerated computation targeting **sub-10 seconds** on RTX 4090.

## Architecture

```
CPU: Parse → R-tree → Generate candidates → Build spatial grid
                                                ↓
GPU: Upload edges + candidates + samples + grid → Launch kernel → Download bitset
                                                ↓
CPU: Construct VisibilityTable → Greedy → SA → Output
```

The GPU replaces only the inner loop of `VisibilityTable::build()`. Everything else stays on CPU.

## Approach: `cudarc` + CUDA C kernel

- **cudarc** crate: thin Rust bindings to CUDA driver API. No CUDA runtime needed at build time.
- **CUDA C kernel** (`kernels/visibility.cu`): compiled to PTX by `nvcc` via `build.rs`. Pre-compiled PTX checked into git for machines without `nvcc`.
- **Feature-gated**: `cargo build --features cuda` enables GPU path. `--gpu` CLI flag activates it. CPU fallback is always available.

## Key Design Decisions

### f64 precision
Use f64 throughout the kernel. The RTX 4090 has 1:64 f64:f32 throughput, but correctness requires matching CPU's `EPS = 1e-9` tolerance exactly. Even at reduced throughput, GPU parallelism still wins (estimated 8s vs 106s CPU for 10K buildings).

### Spatial grid instead of R-tree
R-trees don't map to GPU. Build a flat uniform grid (CSR layout) on CPU, upload to GPU. Each thread does O(1) cell lookups to find nearby edges. Grid resolution ~256x256, cell_size = bbox_diag/256.

### Batched processing
Process candidates in batches of 2K to keep VRAM under 2GB. Each batch: allocate output buffer, launch kernel, download results, free buffer.

### Thread mapping
One CUDA thread per (candidate, sample) pair. Early exit on first blocking edge. `atomicOr` to set visibility bits in output buffer.

## File Structure

```
kernels/
  visibility.cu          CUDA C kernel source
  visibility.ptx         Pre-compiled PTX (checked in)
src/
  gpu_precompute.rs      Rust: data marshaling, kernel launch, result conversion
  gpu_grid.rs            Rust: CPU-side flat spatial grid builder
build.rs                 nvcc compilation (optional, falls back to pre-compiled PTX)
```

## CUDA Kernel Summary

For each (candidate, sample) pair:
1. Range check: skip if building centroid beyond max_range
2. Compute sight-line AABB, find overlapping grid cells
3. Phase 1: test all edges in those cells for `segment_crosses_interior`
4. Phase 2: if not blocked, midpoint interior check for self-occlusion
5. Write visibility bit via `atomicOr`

## Implementation Sequence

1. Install CUDA Toolkit (`nvcc`)
2. `src/gpu_grid.rs` — flat spatial grid (pure Rust, no CUDA dep)
3. `kernels/visibility.cu` — CUDA kernel (Phase 1 first, then Phase 2)
4. `src/gpu_precompute.rs` — data upload/download, kernel launch
5. `build.rs` — nvcc compilation with pre-compiled PTX fallback
6. Feature gate + CLI integration (`--gpu`, `cuda` cargo feature)
7. Bit-exact consistency tests (GPU vs CPU on small datasets)
8. Batching + VRAM management
9. Performance tuning (grid cell size, batch size, block size)

## Performance Estimates (RTX 4090)

| Buildings | CPU | GPU (est.) | Speedup |
|-----------|-----|-----------|---------|
| 1K | 26s | ~0.3s | 87x |
| 10K | 106s | ~5s | 21x |
| 100K | 61s (capped) | ~5s | 12x |

The real unlock: GPU precompute is fast enough that we **never skip precompute**, so SA always gets O(1) bitset lookups even on 100K buildings.

## Risk Mitigation

- **Competition machine has no NVIDIA GPU**: CPU fallback is default, GPU is opt-in
- **f64 precision mismatch**: disable `--use_fast_math` for f64, validate bit-exact against CPU
- **VRAM overflow**: batched processing, auto-detect VRAM via device query
