# Monolithic vs tiled at competition scale

## Setup

`--tile-threshold=usize::MAX` was used to force the monolithic path on
`data/competition/sample.geojson` (n=12,860). 1800s budget, single seed
(42), default `--dynamic-budget=true`.

## Result

| cell | mono | tiled (13-seed mean) | Δ (mono − tiled) |
|---|---:|---:|---:|
| τ=0.25 **k=50** | **2,011** | 1,864 | **+147** |
| τ=0.25 k=500 | 9,291 | 9,551 | −260 |
| τ=0.25 k=1000 | 12,041 | 12,264 | −223 |
| τ=0.5 **k=50** | **738** | 644 | **+94** |
| τ=0.5 k=500 | 5,236 | 5,402 | −166 |
| τ=0.5 k=1000 | 8,575 | 9,067 | −492 |
| τ=0.75 **k=50** | **259** | 158 | **+101** |
| τ=0.75 k=500 | 2,169 | 2,437 | −268 |
| τ=0.75 k=1000 | 4,112 | 4,736 | −624 |
| **total** | **44,432** | **46,125** | **−1,693** |

Wall time: mono 2,143s vs tiled ~1,900s. Mono fit a 1800s sweep budget.

## Pattern: split by k

**Mono wins on all 3 k=50 cells (combined +342 buildings).**
**Tiled wins on all 6 k≥500 cells (combined −2,033 buildings).**

τ=0.75 k=50 was the most dramatic: 258 (mono) vs 158 (tiled). Mono's
greedy + GRASP multi-start + scheduler-based parallel SA found a 64%
better solution. Restart count for that cell was 42 (mono) — sparse-k
cells benefit massively from diverse restarts.

## Why tiled loses at k=50

50 antennas allocated across ~43 tiles via DP allocation gives ~1.16
antennas per tile. After DP truncation:
- Many tiles get 0 antennas (useless)
- Most get 1 (degenerate for SA — most move types need k≥2 within a tile)
- A few get 2-3

Per-tile SA on a tile with 1 antenna can only "slide" — no swap, no LNS,
no swap-with-other-antenna. Mono's global SA can swap antenna 7 with
antenna 23 freely.

## Why tiled wins at k≥500

500-1000 antennas / ~43 tiles = 12-23 per tile. Each tile's local SA
runs many rounds with all move types. Per-tile parallelism via Rayon
× 16 cores produces more total SA iterations than mono's scheduler.

## Potential gains

A hybrid that uses mono for k=50 and tiled for k≥500 could capture
**+342 buildings (~0.7% score)** on the competition sample.

Alternative paths to investigate:
- **Adaptive tile_target by k**: bigger tiles when k is small (so each
  gets enough antennas for meaningful SA). Tile rebuild per cell needed.
- **Force-all-allocation**: ensure no tile has 0 antennas at low k by
  altering DP. May help.
- **Mono fallback for low-k cells only**: dispatch per-cell. Requires
  both precompute paths to coexist (~250MB memory at sample scale).
- **Increase overlap_fraction**: currently 0.3. Larger overlap could
  let per-tile greedy see more options. Cheap to try.

## Engineering cost

Hybrid path: ~250-400 LOC. Needs both precomputes built (mono full
vis_table + per-tile vis_tables); per-(τ,k) dispatch; result
aggregation. Memory ~250MB at competition scale. Time ~25s extra
precompute upfront.

Adaptive tile_target by k: requires per-cell tile rebuild (currently
tiles built once). Smaller change but nontrivial.

## Verdict

The tiled-vs-mono cliff isn't a "tiled is broken" finding — both paths
are correct, just better at different parts of the (τ, k) grid. Tiled
has been our default because **its losses at k=50 are smaller in
absolute building count than its gains at k=1000**.

Worth pursuing the hybrid if score-tuning energy is available.
Estimated 0.7% gain is comparable to the apr20 tile-spacing sweep.
