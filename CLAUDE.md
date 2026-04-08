# CLAUDE.md — GIS Cup 2026

## Project Overview

Rust solution for ACM SIGSPATIAL GIS Cup 2026: place k antennas on building perimeters to maximize buildings with ≥ τ fraction of perimeter visible from at least one antenna. Nine sub-problems: **τ ∈ {0.25, 0.5, 0.75}** × **k ∈ {50, 500, 1000}** (per the official sample dataset announcement at https://sigspatial2026.sigspatial.org/giscup.html). The official sample dataset is at `data/competition/sample.geojson` (12,860 buildings, EPSG:32611, ~4.6 km × 4.6 km urban area).

## Build & Test

```bash
# Build
cargo build --release

# Run all tests (must stay green before any commit)
cargo test

# Run the canonical benchmark on the official sample dataset
bash scripts/benchmark.sh                                  # 30 min full sweep
bash scripts/benchmark.sh --quick                          # 60s smoke test
bash scripts/benchmark.sh --name v3 --taus 0.5 --ks 50     # focused single-cell run

# Or directly:
RUST_LOG=info cargo run --release -- \
    --input data/competition/sample.geojson \
    --output submission.txt \
    --tau 0.25,0.5,0.75 --k 50,500,1000 \
    --time-budget 1800 --auto

# Live visualization on the sample dataset
bash scripts/liveviz_sample.sh                             # τ=0.5 k=500 default
```

**Windows note:** requires MSYS2 MinGW64 on PATH for the GNU linker.
```bash
export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"
```

## Module Map

| File | Responsibility |
|------|---------------|
| `src/geometry.rs` | `Point`, `Segment`, `Polygon`, `PolygonEnvelope`; `segment_crosses_interior` |
| `src/visibility.rs` | `is_visible` (two-phase: edge-crossing + midpoint interior check); `compute_coverage_from_set`; `compute_edge_visibility` for SVG |
| `src/coverage.rs` | `SampledBuilding`, `CoverageState` — incremental union coverage tracking; `marginal_gain_from_table` |
| `src/precompute.rs` | `VisibilityTable` — precomputed visibility bitsets for all candidate-building pairs (exact `is_visible` per pair) |
| `src/gpu_precompute.rs` | GPU-accelerated visibility precompute via CUDA (`--gpu`, `--features cuda`) |
| `src/gpu_grid.rs` | Flat spatial grid (CSR format) for GPU edge lookup; `FlatEdges`, `FlatSamples`, `FlatAABBs` |
| `kernels/visibility.cu` | CUDA kernel: parallel (candidate, sample) visibility testing with spatial grid |
| `kernels/sa_delta.cu` | CUDA kernels for SA delta evaluation and state update (parallel over buildings) |
| `src/gpu_sa.rs` | GPU-accelerated SA: `GpuSaState` (vis_table + SA state on GPU), `simulated_annealing_timed_gpu` |
| `src/optimizer.rs` | `generate_candidates`, `greedy_placement_with_snapshots_spu`, `grasp_construction`, `backtracking_refinement`, `simulated_annealing`, `simulated_annealing_timed`, `sa_restart_loop`, `perturb_solution`, `extract_subset`, `corridor_refinement`, `compute_serviced_buildings` |
| `src/scheduler.rs` | `Scheduler`, `SubProblemState` — dynamic parallel SA worker coordination across sub-problems |
| `src/live_viz.rs` | Real-time SSE visualization dashboard (`--live-viz`); streams solver state to browser via `std::net` |
| `src/io.rs` | JSON/CSV input parsing (with CCW normalization); submission output formatting |
| `src/svg.rs` | SVG rendering library with edge illumination, coverage labels, sight lines |
| `src/main.rs` | CLI (`clap`), two-pass orchestration: quick pass → parallel improvement with scheduler; tiled solve with Phase 4 cross-tile boundary optimization |
| `src/tiling.rs` | Spatial tile partitioning for large datasets (5K+ buildings); `Tile`, `TileConfig`, `build_tiles`, `allocate_k`; `BoundaryRegion`, `find_boundary_regions` for cross-tile boundary optimization |
| `src/adaptive.rs` | Adaptive parallel search with evolutionary parameter tuning (`--adaptive`) |
| `src/tests.rs` | 86 edge-case + scaling tests — run these before committing anything |
| `src/bin/gen_dataset.rs` | Synthetic dataset generator (`cargo run --bin gen_dataset`) |
| `src/bin/visualize.rs` | Standalone SVG renderer for buildings and results (`cargo run --bin visualize`) |
| `src/bin/animate.rs` | HTML convergence animation with interactive playback |
| `src/bin/verify.rs` | Submission verifier: parses output, checks perimeter placement, independently computes coverage (`cargo run --bin verify`) |

## Critical Correctness Invariants

These are easy to break and hard to detect without targeted tests:

### 1. Visibility: strict interior crossing only
`segment_crosses_interior` returns true only when both `t` and `u` are in `(EPS, 1-EPS)`. Boundary grazes (vertex touches, collinear overlaps) return false per the competition spec (Definition 1). Do not relax these bounds.

### 2. Building self-occlusion
`is_visible` runs a two-phase check:
- Phase 1: edge crossing against all buildings in the R-tree AABB query
- Phase 2: midpoint interior check against the **target building only**

Phase 2 catches the case where both endpoints are on opposite faces of the same building (both crossings fall at t≈0/t≈1, excluded by Phase 1). The collinearity guard skips Phase 2 when the segment lies along one of the building's edges.

**Do not remove Phase 2.** Tests `coverage_state_incremental_update_is_union` and `two_antennas_covering_opposite_sides` will catch regressions.

### 3. Union coverage (not max-single-antenna)
`CoverageState` tracks per-sample visibility. A sample is visible once it's seen from *any* placed antenna. `marginal_gain` is read-only (safe for Rayon parallelism); `place_antenna` mutates state.

### 4. CCW winding order
All input polygons are normalized to CCW in `io.rs` (via `signed_area` check). The outward normal computation, cross products, and candidate generation all depend on this. Do not bypass normalization.

## Key Data Flow

```
parse_input() → buildings: Vec<Polygon>  (CCW normalized)
                   ↓
RTree::bulk_load(PolygonEnvelope) → rtree
                   ↓
generate_candidates(&buildings, spacing, &rtree) → candidates: Vec<Candidate>
                   ↓
VisibilityTable::build(candidates, buildings, ...) → vis_table  (exact is_visible per pair)
                   ↓
Quick pass — for each τ:
  greedy_placement_with_snapshots_spu(k_max, tau, ...) → Vec<Solution>
                   ↓
  For each k:
    [if k ≤ 25] grasp_construction × N starts + backtracking → best Solution
    [if score < 100%] simulated_annealing(solution, ..., &vis_table) → Solution
    verification pass → verified coverage (SA regression guard: keep better of pre-SA / SA)
                   ↓
[if --time-budget] Parallel improvement pass:
  Scheduler coordinates workers → pick highest-priority sub-problem → SA restart phase
  Cross-pollination: extract_subset from larger-k solutions → seed smaller-k sub-problems
  Periodic file writes (every 60s) for crash safety
                   ↓
[if n >= 5000] Tiled solver path (solve_tiled):
  Phase 1: Parallel greedy per tile → per-tile "menus" of antennas ranked by marginal gain
  Phase 2: DP knapsack allocation across tiles → select globally optimal k antennas
  Phase 3: Iterative per-tile SA refinement on imperfect tiles
  Phase 4: Cross-tile boundary optimization — find_boundary_regions between adjacent tiles,
           run short SA on boundary antennas to improve cross-tile coverage
  Verification: per-tile check + cross-tile boundary check for buildings served by neighbor antennas
                   ↓
write_submission_file(path, &results)
```

## Geometry Conventions

- Polygons are CCW (counter-clockwise), enforced at parse time
- `cross(self, a, b)` = signed area: `(a-self) × (b-self)`. Positive = CCW
- Outward normal for a CCW polygon edge (dx, dy): rotate right → `(dy, -dx)` normalized
- `EPS = 1e-9` for floating-point comparisons; `1e-6` for collinearity in the midpoint guard

## Documentation

- **`PLAN.md`** — current status, completed work, remaining items, competition timeline.
- **`SOLUTION.md`** — analysis of solution quality and latency. **Must be kept up to date** when algorithms, optimizations, or benchmark results change. Covers: architecture, theoretical bounds, quality results tables, latency breakdown, optimization impact, correctness guarantees.
- When completing work that affects performance or solution quality, update both `PLAN.md` and `SOLUTION.md`.
- **`README.md`** — explanation of repo, approach, how to run. **Must be kept up to date** when we commit new code to master branch.

## Branch / PR Workflow

- Any new significant component must be on its own branch, pushed to remote, and merged to master via PR.
- Branch from the latest merged state (`master` or latest feature branch if PRs are pending)
- After squash-merge, rebase dependent branches: `git rebase origin/master`
- All tests must pass before creating a PR: `cargo test`
- Use `gh pr create` and `gh pr merge --squash --delete-branch` via `"/c/Program Files/GitHub CLI/gh.exe"`

## Benchmarks

The canonical benchmark is `bash scripts/benchmark.sh`, which runs the full
9-cell (τ, k) grid against `data/competition/sample.geojson` and verifies
each sub-problem with the standalone `verify` binary.  Outputs go to
`data/competition/results/<name>.{txt,log,_verify.txt,_summary.tsv}`.

Use `--name <label>` to differentiate runs (e.g. `--name v3`) so they don't
overwrite each other, `--quick` for a 60s smoke test, or `--taus`/`--ks` to
focus on a single sub-problem cell.

The baseline for "did I improve?" comparisons is `data/competition/BENCHMARK_RESULTS.md`
(captured from the `sample_run3` baseline).  The sample dataset profile and
edge cases are in `data/competition/SAMPLE_FINDINGS.md`.

## Competition Day Checklist (August 15–16, 2026)

The competition uses **τ ∈ {0.25, 0.5, 0.75}** and **k ∈ {50, 500, 1000}** (per https://sigspatial2026.sigspatial.org/giscup.html). Submission is a zip containing the text file + source code folder with compilation instructions.

1. Download dataset → `data/competition/competition.geojson`
2. `cargo test` — all green
3. `cargo build --release`
4. Quick test: `bash scripts/benchmark.sh --input data/competition/competition.geojson --quick`
5. Full sweep: `bash scripts/benchmark.sh --input data/competition/competition.geojson --budget 3600`
6. Verify: `cargo run --release --bin verify -- --input data/competition/competition.geojson --submission data/competition/results/sample.txt --tau 0.25,0.5,0.75 --k 50,500,1000`
7. Visually spot-check results with `--visualize-dir`
8. Zip source + instructions + `submission.txt` → submit
