# GIS Cup 2026 Submission — Build & Run Instructions

## Problem

Place **k** antennas on building perimeters to maximize the number of
buildings where ≥ **τ** fraction of the perimeter has line-of-sight
visibility from at least one antenna. Nine sub-problems:
**τ ∈ {0.25, 0.5, 0.75}** × **k ∈ {50, 500, 1000}**.

Visibility (Definition 1 in the spec): the open line segment between an
antenna and a boundary sample point must not pass through the **interior**
of any building. Boundary touches (vertex grazes, edge tangents) do not
block — strict interior crossing only.

## Toolchain

- **Rust ≥ 1.75** (stable)
- On Windows: MSYS2 MinGW64 GNU toolchain (GNU linker required)

```bash
# Windows MSYS2:
export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

# Linux/macOS: standard cargo toolchain
rustup toolchain install stable
```

## Build

```bash
cargo build --release
```

Produces `target/release/giscup-2026` (single binary, no runtime
dependencies besides libc) and `target/release/verify`.

## Run — recommended (hybrid)

```bash
bash scripts/hybrid_run.sh \
    --input  path/to/competition.geojson \
    --output submission.txt \
    --time-budget 1800 \
    --seed 42
```

This runs **two passes** and merges per-cell:
1. Tiled solver across all 9 (τ, k) sub-problems with the full budget.
2. Monolithic solver on k=50 cells only with 1/3 of the budget.
3. Per-cell take-max of the two submissions.

**Why hybrid**: at k=50 the tiled solver allocates ~1 antenna per tile
across 43 tiles, leaving SA degenerate within each tile. The monolithic
path uses global SA + GRASP multi-start and dramatically outperforms
tiled on sparse-k. Validated across 13 seeds on the official sample
dataset:
- Mean **+365 buildings** vs tiled-only (95% CI [+350, +379])
- **13/13 seeds win**; standard deviation only 27
- All gain comes from the 3 k=50 cells; k≥500 cells are unchanged
- Wall time **~50 min** (1.4× a single tiled run) for budget=1800

See `docs/hybrid_validation.md` for the full breakdown.

Requires `bash`, `python` (`py` launcher on Windows), and the two scripts
in this zip: `scripts/hybrid_run.sh` and `scripts/merge_submissions.py`.

## Run — fallback (single-pass)

If `bash`/`python` aren't available, the plain solver also works:

```bash
./target/release/giscup-2026 \
    --input  path/to/competition.geojson \
    --output submission.txt \
    --tau 0.25,0.5,0.75 \
    --k   50,500,1000 \
    --time-budget 1800 \
    --auto
```

Produces a valid submission ~365 buildings (~0.79%) below the hybrid
mean.

- `--time-budget` is the total wallclock budget across all 9 sub-problems
  (1800 = 30 min).
- `--auto` enables dataset-adaptive parameter selection.
- `--dynamic-budget=true` (default) reallocates time per cell based on
  observed SA velocity. Use `--dynamic-budget=false` for the static
  allocator if needed.

## Output format

`submission.txt` is plain text, 3 lines per sub-problem:

```
(τ, k)
(x1,y1),(x2,y2),...,(xk,yk)
building_id1,building_id2,...
```

Example:
```
(0.25, 50)
(481550.23,3766029.05),(482563.58,3766204.30),...
1085,1091,1092,...
(0.25, 500)
...
```

9 sub-problems × 3 lines = 27 lines total.

## Verify

```bash
./target/release/verify \
    --input      path/to/competition.geojson \
    --submission submission.txt \
    --tau 0.25,0.5,0.75 \
    --k   50,500,1000
```

Independently recomputes exact coverage per building and reports per-
sub-problem counts. Useful as a sanity check against the solver's own
claims.

## What's in this zip

```
submission.txt              — the actual answer (top of zip)
giscup-2026/
  src/                      — Rust source (solver, visibility, tiling, SA, rescue)
  Cargo.toml                — dependencies (all public crates on crates.io)
  Cargo.lock                — locked versions for reproducibility
  kernels/                  — CUDA kernels (optional, see GPU section below)
  benches/                  — benchmark harnesses
  scripts/
    hybrid_run.sh           — recommended runner (used to produce submission.txt)
    merge_submissions.py    — per-cell merger
  SUBMISSION.md             — this file
```

## GPU (optional)

CUDA support is available via `--features cuda`. Not used for our
reported scores — the CPU path produces the validated submission.

```bash
cargo build --release --features cuda
./target/release/giscup-2026 ... --gpu
```

If the CUDA toolchain isn't installed, omit the feature flag.

## Expected runtime

On a 16-core workstation with the official sample dataset (12,860
buildings, urban area):

| Mode | Wall time | Score (vs hybrid mean) |
|---|---|---|
| Hybrid `--time-budget 1800` | ~50 min | baseline |
| Plain solver `--time-budget 1800` | ~35 min | −365 buildings |
| Plain solver `--time-budget 300` | ~6 min | ~−2,000 (rough) |

Both modes are anytime — any budget produces a valid submission.
