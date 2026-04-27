# GIS Cup 2026 — Antenna Placement Optimization

Solution for the [ACM SIGSPATIAL 2026 GIS Cup](https://sigspatial2026.sigspatial.org/giscup/).

## Problem

Place **k** antennas on building perimeters to maximize the number of
buildings where **≥ τ** fraction of the perimeter has line-of-sight visibility
from at least one antenna. Nine sub-problems:
**τ ∈ {0.25, 0.5, 0.75}** × **k ∈ {50, 500, 1000}**.

Visibility (Definition 1 in the spec): the open line segment between an
antenna and a boundary sample point must not pass through the **interior**
of any building. Boundary touches (vertex grazes, edge tangents) do not
block — strict interior crossing only.

## Quick Start

```bash
# Build (release)
cargo build --release

# Recommended: hybrid runner (tiled + mono, take per-cell max)
bash scripts/hybrid_run.sh \
  --input data/competition/sample.geojson --output submission.txt \
  --time-budget 1800 --seed 42

# Or, plain single-pass solver
./target/release/giscup-2026 \
  --input data/competition/sample.geojson --output submission.txt \
  --tau 0.25,0.5,0.75 --k 50,500,1000 \
  --time-budget 1800 --auto

# Or, the canonical benchmark script (also runs the standalone verifier)
bash scripts/benchmark.sh --name comp --budget 1800

# Verify any submission against the dataset (independent re-computation)
./target/release/verify \
  --input data/competition/sample.geojson --submission submission.txt \
  --tau 0.25,0.5,0.75 --k 50,500,1000
```

**Best score on the official sample dataset (12,860 buildings, 1800s budget):**

| Mode | 13-seed mean | vs plain |
|---|---:|---:|
| **Hybrid runner** | **~46,490** | **+365** |
| Plain solver | ~46,125 | baseline |

The hybrid runs the tiled path for k≥500 cells (where per-tile parallel SA
dominates) and the monolithic path for k=50 cells (where global SA + GRASP
multi-start dominates). 13/13 seeds win, 95% CI [+350, +379]. See
[docs/hybrid_validation.md](docs/hybrid_validation.md).

## Watch the Search Live

```bash
# Solve with live SSE dashboard (open http://localhost:9876)
RUST_LOG=info ./target/release/giscup-2026 \
  --input data/competition/sample.geojson --output /dev/null \
  --tau 0.5 --k 500 --time-budget 300 --live-viz
```

The dashboard shows: antenna map with movement trails, convergence chart
with phase labels, move acceptance rates, coverage distribution, building
heatmap, move delta scatter, and antenna uniqueness.

## GPU Acceleration

With an NVIDIA GPU (CUDA Toolkit + driver ≥ 595):

```bash
cargo build --release --features cuda
./target/release/giscup-2026 \
  --input data/competition/sample.geojson --output submission.txt \
  --tau 0.25,0.5,0.75 --k 50,500,1000 \
  --time-budget 1800 --auto --gpu
```

GPU batch SA evaluates 64 candidate moves per step (~95K moves/sec vs ~2K
on CPU). Falls back to CPU automatically if GPU unavailable. The CPU path
is what's used and validated for the competition; GPU is opt-in.

## Architecture

```
Input → Parse + R-tree → Generate candidates → Precompute visibility table
  │
  ├─ Tiled path (n ≥ 5000, default for competition):
  │   • Partition into ~300-building tiles
  │   • Parallel per-tile precompute (vis_table)
  │   • Per (τ, k) sub-problem:
  │       1. Per-tile greedy with shared menus (one greedy per τ, all ks)
  │       2. DP knapsack allocation across tiles
  │       3. Iterative parallel per-tile SA refinement
  │       4. Plateau detection + reheat between rounds
  │   • Final borderline-aware exact-rescue + verification
  │
  └─ Monolithic path (n < 5000):
      • Greedy + GRASP multi-start + SA refinement + corridor pass
      • Used for sub-competition-scale benchmarks only
```

**Per-cell time allocation**: defaults to a dynamic allocator
(`--dynamic-budget=true`) that observes SA gain rate from completed cells
and reallocates remaining budget to high-velocity cells. Falls back to a
static τ × k weight prior when data is thin. Override with
`--dynamic-budget=false` for the static allocator (small expected
regression on average; lower variance per single trial). See
[docs/dynamic_allocator_validation.md](docs/dynamic_allocator_validation.md).

### Key optimizations

- **Sparse delta evaluation** — SA only scans buildings affected by the
  move, not all n. Backed by a packed u64 visibility table.
- **Tile-spaced candidates** — moderate-density tiles use 25m spacing
  (was 5m); freed precompute time funds SA. +14% on 12K sample
  (apr20 sweep). See [memory note](https://github.com/kilick/giscup-2026/blob/master/docs/scalability_robustness.md).
- **Range-capped verification** — `min(bbox_diag/4, 1800m)` keeps final
  rescue O(antennas-per-building) bounded across dataset shapes.
- **Cheap rescue path for n ≥ 100K** — sampled-only rescue populates
  serviced-IDs without quadratic verification cost.
- **Submodular upper bound + early-exit** (non-tiled path) — `OPT ≤ greedy
  × e/(e-1)`; cells within 3% of bound exit early to donate time.
- **Plateau detection with reheat** — SA rounds with no improvement
  trigger temperature reheat then plateau exit.
- **Sample-density-adaptive precompute** — SPU and candidate caps
  scale with n (validated 5K → 200K).

## Building

**Prerequisites**: Rust ≥ 1.75 stable. Windows needs MSYS2 MinGW64 on PATH
for the GNU linker:

```bash
export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"
```

```bash
cargo build --release                      # CPU only
cargo build --release --features cuda      # with GPU support
cargo test --release --lib                 # 23 lib tests (geometry, visibility, coverage, …)
```

## Input/Output Format

**Input**: GeoJSON FeatureCollection (or legacy flat-JSON `[{id, coordinates}]`):
```json
{"type":"FeatureCollection","features":[
  {"type":"Feature","properties":{"id":0},
   "geometry":{"type":"Polygon","coordinates":[[[x0,y0],[x1,y1],...]]}},
  ...
]}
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
  main.rs          CLI + orchestration (auto-tune, tiled/monolithic dispatch,
                                        dynamic-budget allocator)
  geometry.rs      Point, Segment, Polygon, R-tree wrappers
  visibility.rs    Two-phase line-of-sight (edge crossing + interior check)
  coverage.rs      Incremental union coverage tracking + sampled coverage
  precompute.rs    Packed u64 visibility bitsets (exact is_visible per pair)
  optimizer.rs     Greedy, GRASP, SA (multi-move + LNS), borderline-aware rescue
  scheduler.rs     Dynamic parallel SA worker coordination (non-tiled path)
  tiling.rs        Spatial tile partitioning + cross-tile boundary optimization
  upper_bound.rs   LP relaxation upper bound (--features lp; small-n only)
  live_viz.rs      Real-time SSE browser dashboard
  io.rs            GeoJSON parsing, submission output, CCW normalization
  gpu_*.rs         CUDA-backed precompute and SA (--features cuda)
  tests.rs         86+ correctness tests (visibility edge cases, coverage union)
  bin/
    gen_dataset_fast.rs  Sample-mimicking synthetic generator
    verify.rs            Independent submission verifier (used by judge)
    visualize.rs         SVG renderer
kernels/
  sa_delta.cu      CUDA kernels for SA delta + apply
  visibility.cu    CUDA precompute kernel
scripts/
  hybrid_run.sh            Recommended runner (tiled + mono, take per-cell max)
  merge_submissions.py     Per-cell take-max merger
  benchmark.sh             Canonical single-pass benchmark (1800s sweep + verify)
  package_submission.sh    Builds the contest-submission zip
  multi_seed_validation.sh Multi-seed A/B harness for tuning experiments
  multi_seed_hybrid.sh     Same, for the hybrid runner
  ab_tiled_vs_mono.sh      Monolithic-vs-tiled head-to-head harness
docs/
  hybrid_validation.md            13-seed validation: hybrid +365 (95% CI [+350, +379])
  monolithic_at_competition_scale.md  Per-cell mono vs tiled finding
  monolithic_vs_tiled.md          Threshold validation at n=4500
  scalability_robustness.md       Cross-size validation (12K/25K/50K/200K)
  tau075_k1000_analysis.md        Per-cell SA dynamics
  dynamic_allocator_validation.md 13-seed --dynamic-budget validation
```

## Competition Day

See [SUBMISSION.md](SUBMISSION.md) for build/run instructions that ship
inside the submission zip, and the **Competition Day Checklist** in
[PLAN.md](PLAN.md). Short version:

```bash
# 1. Download dataset → data/competition/competition.geojson
# 2. cargo test --release --lib                # all green
# 3. cargo build --release
# 4. Hybrid run (recommended; ~50 min wall, +365 buildings vs single-pass):
bash scripts/hybrid_run.sh \
  --input data/competition/competition.geojson \
  --output submission.txt \
  --time-budget 1800 \
  --seed 42
# 5. Independent verify:
./target/release/verify \
  --input data/competition/competition.geojson \
  --submission submission.txt \
  --tau 0.25,0.5,0.75 --k 50,500,1000
# 6. Package:
bash scripts/package_submission.sh submission.txt giscup_2026_submission.zip
# 7. unzip -l giscup_2026_submission.zip      # confirm layout
# 9. Submit.
```

## Documentation

- **[SOLUTION.md](SOLUTION.md)** — full algorithm analysis: theoretical
  bounds, quality results, latency breakdown, optimization impact,
  correctness invariants.
- **[PLAN.md](PLAN.md)** — implementation status, future ideas,
  tried-and-discarded approaches, competition-day checklist.
- **[BENCHMARKS.md](BENCHMARKS.md)** — full autoresearch progress log.
- **[SUBMISSION.md](SUBMISSION.md)** — build/run instructions for the
  submission zip.
- **docs/** — focused write-ups (scalability, allocator validation,
  cell-level analyses).

## License

Code is for the GIS Cup 2026 competition. See repo for details.
