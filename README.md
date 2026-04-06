# GIS Cup 2026 — Antenna Placement Optimization

Solution for the [ACM SIGSPATIAL 2026 GIS Cup](https://sigspatial2026.sigspatial.org/giscup/).

## Problem

Place **k** antennas on building perimeters to maximize the number of buildings where **≥ τ** fraction of their perimeter has line-of-sight visibility from at least one antenna. Nine sub-problems: τ ∈ {0.3, 0.5, 0.7} × k ∈ {50, 100, 200}.

Visibility: a point is visible from an antenna if the straight line between them doesn't pass through the **interior** of any building. Boundary touches (vertex grazes, edge tangents) do not block.

## Quick Start

```bash
# Build
cargo build --release

# Run all 9 sub-problems with auto-tuning
RUST_LOG=info cargo run --release -- \
  --input data/buildings.json --output submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200 \
  --time-budget 16200 --auto

# Verify submission
cargo run --release --bin verify -- \
  --input data/buildings.json --submission submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200
```

### Watch the Search Live

Generate a realistic dataset with concave buildings and watch the solver explore in your browser:

```bash
# Generate 1500 buildings (40% concave L/T/U shapes, 8 clusters)
cargo run --release --bin gen_dataset -- \
  -n 1500 --area 2000 --min-size 8 --max-size 40 \
  --rotate --clusters 8 --seed 2026 -o data/demo.json

# Solve with live visualization (open http://localhost:9876)
RUST_LOG=info cargo run --release -- \
  --input data/demo.json --output /dev/null \
  --tau 0.7 --k 100 --time-budget 300 --live-viz
```

The dashboard shows: antenna map with movement trails, convergence chart with phase labels, move acceptance rates, coverage distribution, building heatmap, move delta scatter, and antenna uniqueness.

### GPU Acceleration

With an NVIDIA GPU (CUDA Toolkit + driver ≥ 595):

```bash
cargo build --release --features cuda

RUST_LOG=info cargo run --release --features cuda -- \
  --input data/buildings.json --output submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200 \
  --time-budget 16200 --auto --gpu
```

GPU batch SA evaluates 64 candidate moves per step (~95K moves/sec vs ~2K on CPU). Falls back to CPU automatically if GPU unavailable.

## Architecture

```
Input → Parse + R-tree → Generate candidates → Precompute visibility table
  │
  ├─ Phase 1: Greedy (lazy CELF, snapshots at each k)
  ├─ Phase 2: GRASP multi-start + backtracking
  ├─ Phase 3: SA refinement (7 move types + LNS)
  ├─ Phase 3a: Cross-pollination (larger-k → smaller-k)
  ├─ Phase 3b: Corridor refinement
  ├─ Phase 4: Verification rescue (exact verify + antenna adjustment)
  ├─ Phase 5: Parallel SA improvement (multi-worker, GPU worker 0)
  └─ Output (pad to exactly k, monotonicity enforcement)
```

**< 5K buildings**: monolithic solver with full precompute.
**≥ 5K buildings**: spatial tile partitioning (~300 buildings/tile), parallel per-tile solve, DP antenna allocation, cross-tile boundary optimization.

### Key Optimizations

- **Sparse delta evaluation**: SA only scans ~100 affected buildings per move (not all 1500)
- **GPU batch SA**: evaluates 64 candidate moves in parallel per step (46× throughput)
- **Packed u64 bitsets**: visibility stored as 1 bit/sample for O(1) lookups
- **Coverage from counts**: eliminates per-move `Vec<bool>` mask allocation

## Building

**Prerequisites**: Rust 1.70+. Windows needs MSYS2 MinGW64 on PATH.

```bash
cargo build --release          # CPU only
cargo build --release --features cuda  # with GPU support
cargo test                     # 111 tests
```

## Input/Output Format

**Input**: JSON array of building polygons (planar coordinates, meters):
```json
[{"id": 0, "coordinates": [[x0,y0], [x1,y1], ...]}, ...]
```

**Output**: 3 lines per sub-problem:
```
(τ, k)
(x1,y1),(x2,y2),...,(xk,yk)
building_id1,building_id2,...
```

## Project Structure

```
src/
  main.rs          CLI + orchestration (auto-tune, tiled/monolithic dispatch)
  geometry.rs      Point, Segment, Polygon, R-tree wrappers
  visibility.rs    Two-phase line-of-sight (edge crossing + interior check)
  coverage.rs      Incremental union coverage tracking
  precompute.rs    Packed u64 visibility bitsets (exact is_visible per pair)
  optimizer.rs     Greedy, GRASP, SA (7 moves + LNS), corridor, verification rescue
  scheduler.rs     Dynamic parallel SA worker coordination
  tiling.rs        Spatial tile partitioning for large datasets
  gpu_sa.rs        GPU batch SA (64 moves/step, CUDA)
  gpu_precompute.rs  GPU visibility precompute
  live_viz.rs      Real-time SSE browser dashboard
  io.rs            Input parsing, submission output
  tests.rs         111 tests (geometry, visibility, coverage, spec compliance)
  bin/
    gen_dataset.rs   Synthetic dataset generator (concave L/T/U shapes)
    verify.rs        Independent submission verifier
    visualize.rs     SVG renderer
kernels/
  sa_delta.cu      CUDA kernels (single + batch delta, apply, reduce)
  visibility.cu    CUDA visibility precompute kernel
```

## Competition Day

```bash
# 1. Download dataset → data/competition.json
# 2. cargo test
# 3. Full run with GPU + auto-tuning
RUST_LOG=info cargo run --release --features cuda -- \
  --input data/competition.json --output submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200 \
  --time-budget 16200 --auto --gpu
# 4. Verify
cargo run --release --bin verify -- \
  --input data/competition.json --submission submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200
# 5. Submit: source + instructions + submission.txt
```
