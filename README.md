# GIS Cup 2026 — Antenna Placement Optimization

Solution for the [ACM SIGSPATIAL 2026 GIS Cup](https://sigspatial2026.sigspatial.org/giscup/).

## The Problem in Plain English

Imagine looking at a city from directly above — a bird's-eye view where every building is a flat shape (its footprint). You need to place a limited number of wireless antennas on the edges of these buildings so that as many buildings as possible have good "line-of-sight" coverage.

**What counts as coverage?** Picture drawing a straight line from an antenna to a point on the wall of a building. If that line doesn't pass through the inside of any building along the way, the antenna can "see" that point. It's fine if the line grazes a building corner or slides along a wall — only lines that cut through a building's interior are blocked.

**What counts as "serviced"?** Walk around the entire perimeter of a building and check which portions can be seen by at least one antenna (different antennas can cover different parts). If the total visible wall length is at least some threshold fraction (τ) of the building's full perimeter, that building is considered serviced. For example, with τ = 0.3, a building is serviced if at least 30% of its perimeter has line-of-sight to some antenna.

**What's the goal?** Maximize the number of serviced buildings. You get a fixed budget of k antennas, and each antenna must be placed exactly on the edge of some building (any building — it doesn't have to be the one you're trying to service).

**The competition twist:** You solve the same city layout 9 times with different difficulty settings — three coverage thresholds (τ = 0.3, 0.5, 0.7) crossed with three antenna budgets (k = 50, 100, 200). Lower thresholds and more antennas are easier; higher thresholds with fewer antennas are harder. Your score for each setting is compared against the best team's score for that setting, and the ratios are summed for a final ranking.

**Why is this hard?** Finding the optimal antenna placement is computationally intractable (NP-hard). With thousands of buildings, millions of possible antenna locations, and expensive visibility calculations for each one, teams must design clever approximation algorithms that find good-enough solutions within a 24-hour competition window.

## Formal Problem Statement

Given a set of 2D building footprints (polygons), place **k antennas** on building perimeters to maximize the number of buildings that are "serviced." A building is serviced when at least **τ fraction** of its perimeter is visible (line-of-sight) from at least one antenna. The line-of-sight test checks that the straight line between two points does not intersect the **interior** of any building — boundary touches (tangent edges, vertex grazes) do not block visibility.

The competition defines **9 sub-problems**: all combinations of τ ∈ {0.3, 0.5, 0.7} × k ∈ {50, 100, 200}.

### Visibility Rule

A point P on a building boundary is visible from antenna A if and only if the **open** line segment (A, P) does not pass through the **interior** of any building. This means:

- Lines that graze a building corner or travel along a shared boundary are **not blocked**
- Only lines passing through the interior of a building are blocked
- An antenna placed on building X can see portions of building X's own boundary (where the sight line doesn't reenter the building)

## Solution Approach

### 1. Geometry Engine (`src/geometry.rs`)

Core types: `Point`, `Segment`, `Polygon`. All arithmetic uses IEEE 754 `f64`.

Key operation: `segment_crosses_interior(a, b, c, d)` — returns true only when segments strictly cross (both at interior parameter values t ∈ (EPS, 1-EPS)), so boundary grazes return false.

### 2. Visibility Computation (`src/visibility.rs`)

`is_visible(antenna, target, target_building_id, buildings, rtree)` runs in two phases:

**Phase 1 — Edge crossing:** Use the R-tree to find candidate buildings whose bounding boxes intersect the sight line, then test each edge of those buildings for a strict interior crossing.

**Phase 2 — Midpoint interior check:** Catches a subtle case: when both endpoints of a sight line lie on the boundary of the same convex building, both edge crossings occur at t ≈ 0 and t ≈ 1 (excluded by the strict test), yet the segment's interior passes through the building. Fixed by checking whether the midpoint of the sight line lies inside the target building. A collinearity guard skips this check when the segment lies along one of the building's own edges (the midpoint would be on the boundary, making `contains` unreliable).

### 3. Coverage Tracking (`src/coverage.rs`)

`CoverageState` precomputes a fixed grid of sample points on every building's perimeter. Each sample carries a perimeter weight equal to the arc length it represents.

As antennas are placed:
- `marginal_gain(antenna, τ)` — reads the current visibility bitmask and computes how many new buildings would cross the τ threshold if this antenna were added. Read-only; safe to evaluate in parallel.
- `place_antenna(antenna, τ)` — marks newly-visible samples and updates per-building coverage fractions.

This correctly implements **union coverage**: a sample is visible once it can be seen from *any* placed antenna.

### 4. Greedy Placement (`src/optimizer.rs`)

Classic greedy maximization of a submodular function:

1. Generate candidate positions: every vertex, edge midpoint, and additional samples at `--spacing` intervals. Edges immediately adjacent to other buildings get half-density sampling (lower coverage potential). Near-duplicate candidates are deduplicated.
2. Each round: evaluate all candidates in parallel (Rayon), pick the one with the highest marginal gain, place it, update state.
3. For a fixed τ, run greedy once up to `k_max` and snapshot intermediate solutions at smaller k values — so k=50 and k=100 solutions come for free from a single k=200 run.

**Approximation guarantee:** Greedy on a monotone submodular function achieves at least (1 − 1/e) ≈ 63% of optimal.

### 5. Precomputed Visibility Table (`src/precompute.rs`)

Before solving any sub-problem, we precompute visibility between every candidate antenna position and every building sample point using exact `is_visible()` calls for every candidate-sample pair (parallelized with Rayon). Results are stored as packed `u64` bitsets, giving O(1) lookups during greedy, GRASP, and SA.

### 6. Simulated Annealing Refinement (`src/optimizer.rs`)

Enabled by default. Temperature-adaptive mix of 7 move types:

| Move | Frequency | Description |
|------|-----------|-------------|
| Slide | 10% | Reposition on same building's perimeter |
| Gradient | 20→60% (increases as temp drops) | Pull toward uncovered perimeter of a random near-threshold building, find nearest candidate via spatial grid |
| Gap analysis | 5% | Move to the building with the largest `τ - coverage` gap |
| Swap | 5% | Exchange positions of two antennas simultaneously |
| Targeted | 20% | Move to a random near-threshold building's perimeter |
| Levy flight | remainder | Exponential distance distribution (temperature-adaptive scale) |
| Chain relocation | 10% of accepts | After accepting a move, also relocate the most overlapping antenna |

Additionally, every 5000 iterations: **Large Neighborhood Search (LNS)** — remove all antennas in a local region (2-6), re-place via mini greedy, accept if improved.

**Levy flight** (`--levy-scale`): Move distance follows an exponential distribution scaled by temperature. Hot = explore far, cold = refine locally. Default scale = 10% of bounding box diagonal.

Uses precomputed visibility table for O(1) lookups. Spatial hash grid (`CandidateGrid`) for O(1) nearest-candidate queries in gradient/gap moves.

**Time-based mode** (`--time-budget`): SA runs continuously until the deadline with auto-calibrated cooling rate. Configurable restart strategy (`--sa-restart`).

### 8. Spatial Tile Partitioning (`src/tiling.rs`)

For datasets with 5,000+ buildings, the solver automatically partitions the map into spatial tiles (~300 buildings each). Each tile gets its own candidates, precomputed visibility table, greedy optimization, and SA refinement on imperfect tiles -- all processed in parallel via Rayon. This makes 100,000-building datasets tractable within a 5-minute budget.

| Buildings | Tiles | Time (6 sub-problems) | τ=0.7 k=200 |
|-----------|-------|----------------------|-------------|
| 10,000 | 36 | 122-133s | 99.5-99.9% |
| 50,000 | 169 | 154-158s | 99.6% |
| 100,000 | 361 | 225-253s | 98.5-98.6% |

### 7. Dynamic Scheduler (`src/scheduler.rs`)

When `--time-budget` is set, a scheduler coordinates parallel SA workers across all 9 sub-problems. After greedy produces baseline solutions, workers grab the highest-priority sub-problem (based on score gap, τ difficulty, and staleness) and run SA restart phases until the global deadline.

## Project Structure

```
src/
  main.rs         CLI, orchestration, auto-tune, solves all 9 sub-problems
  lib.rs          Library crate re-exports for benchmarks and integration tests
  geometry.rs     Point, Segment, Polygon, intersection tests, R-tree wrappers
  visibility.rs   Line-of-sight computation with convex-building fix
  coverage.rs     Incremental union coverage tracking (CoverageState)
  precompute.rs   Precomputed visibility bitsets (exact is_visible per candidate-sample pair)
  shadowmap.rs    1D depth buffer (unused in solver pipeline; retained for unit tests)
  optimizer.rs    Candidate generation, greedy, GRASP, SA, restart loop, cross-pollination
  scheduler.rs    Dynamic scheduler for parallel SA workers across sub-problems
  live_viz.rs     Real-time SSE browser dashboard for solver state (--live-viz)
  io.rs           Input parsing (JSON/CSV), submission output formatting
  svg.rs          SVG rendering with edge illumination, coverage labels, sight lines
  tests.rs        92 edge-case tests covering geometry, visibility, and coverage
  bin/
    gen_dataset.rs  Synthetic dataset generator (reproducible, SAT collision detection)
    visualize.rs    SVG renderer for buildings and solver results
    animate.rs      HTML convergence animation with interactive playback
    verify.rs       Submission verifier: checks perimeter placement, computes exact coverage
```

## Quick Start: 5-Minute Search with Visualization

Build and run the full solver on a large dataset with a 5-minute time budget, generating per-sub-problem SVG visualizations:

```bash
# 1. Build
cargo build --release

# 2. Generate a large synthetic dataset (500 buildings across a 2000m area)
cargo run --release --bin gen_dataset -- \
  --num-buildings 500 --area 2000 --output data/large.json

# 3. Solve all 9 sub-problems with a 5-minute search window + SVG output
./target/release/giscup-2026 \
  --input data/large.json \
  --output submission.txt \
  --tau 0.3,0.5,0.7 \
  --k 5,10,25 \
  --spacing 5.0 \
  --time-budget 300 \
  --visualize-dir vis_output/ \
  --profile

# 4. Open the SVGs to inspect results (one per sub-problem)
#    vis_output/tau0.3_k5.svg, vis_output/tau0.5_k10.svg, etc.
```

> **Tip:** Add `RUST_LOG=info` before the command (bash) or run `$env:RUST_LOG="info"` first (PowerShell) to see progress logs.

The solver runs a quick greedy+SA pass (~30s per sub-problem), then spends the remaining time running parallel SA workers that continuously improve the hardest sub-problems. Progress is printed every 60s, and `submission.txt` is updated periodically for crash safety.

### GPU Acceleration (optional)

With an NVIDIA GPU and CUDA Toolkit installed, the visibility precompute runs ~9x faster:

```bash
# Build with CUDA support
cargo build --release --features cuda

# Run with GPU precompute
RUST_LOG=info ./target/release/giscup-2026 \
  --input data/test.json --output submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200 --spacing 5.0 \
  --time-budget 3600 --gpu
```

Requires: NVIDIA driver + CUDA Toolkit. Falls back to CPU automatically if GPU fails.

## Building and Running

**Prerequisites:** Rust 1.70+, MSYS2/MinGW64 on Windows (for the GNU toolchain linker).

```bash
# Build (release)
cargo build --release

# Quick demo with live visualization dashboard
# (open http://127.0.0.1:9876/ in a browser to watch SA in real-time)
cargo run --release -- \
  --input data/benchmarks/very_large.json \
  --output submission.txt \
  --tau 0.7 --k 25 --spacing 5.0 \
  --time-budget 300 --live-viz

# Solve all 9 sub-problems (competition mode)
RUST_LOG=info ./target/release/giscup-2026 \
  --input data/test.json \
  --output submission.txt \
  --tau 0.3,0.5,0.7 \
  --k 50,100,200 \
  --spacing 5.0 \
  --time-budget 3600 \
  --profile

# Visualize dataset and results
cargo run --release --bin visualize -- \
  --input data/test.json \
  --output data/test.svg

cargo run --release --bin visualize -- \
  --input data/test.json \
  --submission submission.txt \
  --tau 0.3 --k 50 \
  --output data/result_tau0.3_k50.svg

# Generate convergence animation (interactive HTML)
cargo run --release --bin animate -- \
  --input data/test.json \
  --output animation.html \
  --tau 0.5 --k 100 --spacing 5.0 --step 5

# Verify a submission (independently computes exact coverage)
cargo run --release --bin verify -- \
  --input data/test.json \
  --submission submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200

# Run tests
cargo test
```

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | *(required)* | Path to building footprints (JSON or CSV) |
| `-o, --output` | `submission.txt` | Path for submission output |
| `-t, --tau` | *(required)* | Visibility threshold(s), comma-separated (e.g. `0.3,0.5,0.7`) |
| `-k, --k` | *(required)* | Number of antennas, comma-separated (e.g. `50,100,200`) |
| `--spacing` | `5.0` | Candidate sampling interval (meters). Smaller = more candidates, slower, better |
| `--greedy-spu` | `3.0` | Coverage samples per unit length for greedy ranking |
| `--anneal` | `true` | Enable simulated annealing refinement |
| `--sa-iters` | `300000` | SA iteration count (scaled 3x for τ ≥ 0.6) |
| `--sa-temp` | `5.0` | SA initial temperature (scaled 2x for τ ≥ 0.6) |
| `--sa-cooling` | `0.9999` | SA cooling rate (used only when `--time-budget` is not set) |
| `--sa-restart` | `never` | Restart strategy: `never`, `adaptive`, `reheat`, `always` |
| `--sa-stagnation` | `2` | Failed restarts before adaptive switches to reheat |
| `--levy-scale` | `0.1` | Levy flight scale as fraction of bbox diagonal. 0 = uniform random |
| `--time-budget` | `0` | Total time budget in seconds. 0 = use fixed `--sa-iters` |
| `--sequential` | `false` | Force sequential SA (no parallel workers). Auto-enabled with `--live-viz` |
| `--profile` | `false` | Print detailed phase timing breakdown |
| `--visualize-dir` | *(none)* | Directory for SVG visualizations (created automatically) |
| `--live-viz` | *(none)* | Start real-time browser dashboard on localhost (optional port, default 9876) |
| `--gpu` | `false` | Use GPU (CUDA) for visibility precompute. Build with `--features cuda` |
| `--adaptive` | `false` | Adaptive parallel search: runs multiple SA instances with evolutionary parameter tuning |
| `--auto` | `false` | Auto-tune all parameters based on dataset size, density, tau, and k |

## Input Format

JSON array of building records:

```json
[
  { "id": 0, "coordinates": [[x0, y0], [x1, y1], [x2, y2], ...] },
  { "id": 1, "coordinates": [[x0, y0], ...] }
]
```

The `id` field is optional (0-indexed if omitted). Coordinates are in a planar projected system (meters).

## Output Format

For each of the 9 sub-problems, three lines:

```
(τ, k)
(x1,y1),(x2,y2),...,(xk,yk)
id0,id1,id2,...
```

## Competition Timeline

| Date | Event |
|------|-------|
| March 31, 2026 | Sample dataset released |
| August 15–16, 2026 | Competition — 24-hour window to submit |

## Key Technical Decisions

**Sampling vs exact intervals.** Coverage is computed by sampling building edges rather than computing exact visibility intervals analytically. Sampling is simpler to implement correctly and fast enough for competition scale. The `--spacing` parameter trades accuracy for speed.

**Strict interior crossing.** The `segment_crosses_interior` function uses `t ∈ (EPS, 1-EPS)` for both the sight line and the building edge. This correctly handles boundary grazes (which do not block per the spec) without special-casing vertices.

**Convex building self-occlusion fix.** Without Phase 2 of `is_visible`, an antenna on one face of a convex building incorrectly "sees" the opposite face. The midpoint check catches this case; the collinearity guard prevents false positives when the antenna and target are on the same edge.

**Union coverage, not max.** The old approach took `max(coverage_from_antenna_1, coverage_from_antenna_2, ...)`. The correct formulation tracks which individual perimeter samples are visible from *any* antenna and sums only those. This matters significantly when k is large and antennas collectively cover different parts of the same building.
