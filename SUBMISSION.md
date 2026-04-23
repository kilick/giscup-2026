# GIS Cup 2026 Submission — Build & Run Instructions

## Problem

Place **k** antennas on building perimeters to maximize the number of
buildings where ≥ **τ** fraction of the perimeter has line-of-sight
visibility from at least one antenna. Nine sub-problems:
**τ ∈ {0.25, 0.5, 0.75}** × **k ∈ {50, 500, 1000}**.

Visibility: the open line segment between an antenna and a boundary
sample point must not pass through the **interior** of any building
(tangent touches at vertices/edges do not block — strict interior
crossing only).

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
dependencies besides libc).

## Run

```bash
./target/release/giscup-2026 \
    --input  path/to/competition.geojson \
    --output submission.txt \
    --tau 0.25,0.5,0.75 \
    --k   50,500,1000 \
    --time-budget 1800 \
    --auto
```

- `--time-budget` is the total wallclock budget in seconds across all 9
  sub-problems (1800 = 30 min).
- `--auto` enables dataset-adaptive parameter selection (tiling
  threshold, SA temperature, per-tile candidate spacing, etc.).

### Output format

`submission.txt` is plain text, one block per sub-problem:

```
tau=0.25 k=50
<antenna_1_x> <antenna_1_y>
<antenna_2_x> <antenna_2_y>
...
<serviced_building_id_1>
<serviced_building_id_2>
...
```

Antennas are listed first (each on a line: `x y`), then a blank line,
then the list of serviced building IDs (one per line).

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
src/               — Rust source (solver, visibility, tiling, SA, rescue)
Cargo.toml         — dependencies (all public crates on crates.io)
Cargo.lock         — locked versions for reproducibility
kernels/           — CUDA kernels (optional, see below)
SUBMISSION.md      — this file
```

## GPU (optional)

CUDA support is available via `--features cuda`. Not required — the
CPU path produces equivalent results. If building without a CUDA
toolchain, omit the feature flag (default build works).

## Expected runtime

On a 16-core workstation with the official sample dataset
(12,860 buildings, urban area):

- `--time-budget 300` (5 min): ~65-70% of full-budget score
- `--time-budget 1800` (30 min): used for our reported scores

The solver is anytime — any budget produces a valid submission.
