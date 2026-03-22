# CLAUDE.md — GIS Cup 2026

## Project Overview

Rust solution for ACM SIGSPATIAL GIS Cup 2026: place k antennas on building perimeters to maximize buildings with ≥ τ fraction of perimeter visible from at least one antenna. Nine sub-problems: τ ∈ {0.3, 0.5, 0.7} × k ∈ {50, 100, 200}.

## Build & Test

```bash
# Build
cargo build --release

# Run all tests (must stay green before any commit)
cargo test

# Run with logging
RUST_LOG=info cargo run --release -- --input data/test.json --output out.txt --tau 0.3,0.5,0.7 --k 50,100,200 --spacing 5.0
```

**Windows note:** requires MSYS2 MinGW64 on PATH for the GNU linker.
```bash
export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"
```

## Module Map

| File | Responsibility |
|------|---------------|
| `src/geometry.rs` | `Point`, `Segment`, `Polygon`, `PolygonEnvelope`; `segment_crosses_interior` |
| `src/visibility.rs` | `is_visible` (two-phase: edge-crossing + midpoint interior check); `compute_coverage` |
| `src/coverage.rs` | `SampledBuilding`, `CoverageState` — incremental union coverage tracking |
| `src/optimizer.rs` | `generate_candidates`, `greedy_placement_with_snapshots`, `simulated_annealing` |
| `src/io.rs` | JSON/CSV input parsing; submission output formatting |
| `src/main.rs` | CLI (`clap`), orchestration of all 9 sub-problems |
| `src/tests.rs` | 38 edge-case tests — run these before committing anything |
| `src/bin/gen_dataset.rs` | Synthetic dataset generator (`cargo run --bin gen_dataset`) |
| `src/bin/visualize.rs` | SVG renderer for buildings and results (`cargo run --bin visualize`) |

## Critical Correctness Invariants

These are easy to break and hard to detect without targeted tests:

### 1. Visibility: strict interior crossing only
`segment_crosses_interior` returns true only when both `t` and `u` are in `(EPS, 1-EPS)`. Boundary grazes (vertex touches, collinear overlaps) return false per the competition spec. Do not relax these bounds.

### 2. Convex building self-occlusion
`is_visible` runs a two-phase check:
- Phase 1: edge crossing against all buildings in the R-tree AABB query
- Phase 2: midpoint interior check against the **target building only**

Phase 2 catches the case where both endpoints are on opposite faces of the same convex building (both crossings fall at t≈0/t≈1, excluded by Phase 1). The collinearity guard (`e.a.cross(e.b, antenna).abs() < 1e-6`) skips Phase 2 when the segment lies along one of the building's edges — otherwise `contains` is unreliable for boundary points.

**Do not remove Phase 2.** Tests `coverage_state_incremental_update_is_union` and `two_antennas_covering_opposite_sides` will catch regressions.

### 3. Union coverage (not max-single-antenna)
`CoverageState` in `coverage.rs` tracks per-sample visibility bitmasks. A sample is visible once it's seen from *any* placed antenna. The old approach (`best = best.max(cov)`) is wrong when different antennas cover different parts of the same building.

- `marginal_gain` is read-only — safe to call from multiple threads via Rayon
- `place_antenna` mutates state — call only from the greedy main loop, after selecting the best candidate

### 4. Solution reuse across k values
`greedy_placement_with_snapshots` runs greedy once up to `k_max` and captures sub-solutions at specified `snapshot_ks`. The first k antennas of a k_max run are exactly the greedy k-antenna solution. Do not call the old `greedy_placement` separately for each k — it discards the free intermediate solutions.

## Key Data Flow

```
parse_input() → buildings: Vec<Polygon>
                   ↓
RTree::bulk_load(PolygonEnvelope) → rtree
                   ↓
generate_candidates(&buildings, spacing, &rtree) → candidates: Vec<Candidate>
                   ↓
greedy_placement_with_snapshots(k_max, tau, ..., &[k1, k2]) → Vec<Solution>
                   ↓
[optional] simulated_annealing(solution, tau, ...) → Solution
                   ↓
write_submission_file(path, &results)
```

## Geometry Conventions

- Polygons are CCW (counter-clockwise) by convention; `contains` uses ray-casting
- `cross(self, a, b)` = signed area: `(a-self) × (b-self)`. Positive = CCW
- Outward normal for a CCW polygon edge (dx, dy): rotate right → `(dy, -dx)` normalized
- `EPS = 1e-9` for floating-point comparisons; `1e-6` for collinearity in the midpoint guard

## Plan Tracking

- Always keep `plan.md` in the project root up to date with current status, priorities, and next steps.
- When completing work, update `plan.md` to reflect what was done and what remains.
- When starting new work, check `plan.md` first for context and priorities.

## Branch / PR Workflow

- Any new significant component must be on its own branch, pushed to remote, and merged to master via PR.
- Branch from the latest merged state (`master` or latest feature branch if PRs are pending)
- After squash-merge, rebase dependent branches: `git rebase origin/master` (git will skip already-applied commits)
- All tests must pass before creating a PR: `cargo test`
- Use `gh pr create` and `gh pr merge --squash --delete-branch` via `"/c/Program Files/GitHub CLI/gh.exe"`

## Pending Work (in priority order)

1. **Test with sample dataset** (available March 31, 2026) — verify I/O format, calibrate spacing
2. **Adaptive sampling** — binary search for visibility transition points on edges where coverage changes rapidly
3. **Performance profiling** — target: all 9 sub-problems within the 24h competition window
4. **SA warm-start from greedy** — SA currently restarts cold; seeding from greedy snapshot should help

## Competition Day Checklist (August 15–16, 2026)

1. Download dataset → `data/`
2. `cargo test` — all green
3. `cargo build --release`
4. Run greedy on all 9 sub-problems (`RUST_LOG=info`)
5. Run SA refinement if time permits
6. Visually spot-check one result with `cargo run --bin visualize`
7. Verify output format: 3 lines per sub-problem, antenna coords on building boundaries
8. Zip source + instructions + `submission.txt` → submit
