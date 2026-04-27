# Hybrid runner — 13-seed validation

## Setup

13 seeds × `scripts/hybrid_run.sh` on the official competition sample
(n=12,860). Pipeline:
1. Tiled run — full 1800s budget across all 9 (τ, k) cells
2. Mono run — 600s budget, k=50 only (3 cells), `--tile-threshold=MAX`
3. Merge — per-cell take-max via `scripts/merge_submissions.py`

## Per-seed totals

| seed | tiled | hybrid | Δ (hybrid − tiled) |
|---:|---:|---:|---:|
| 1 | 46,117 | 46,491 | **+374** |
| 2 | 46,007 | 46,338 | **+331** |
| 3 | 45,993 | 46,368 | **+375** |
| 7 | 46,017 | 46,389 | **+372** |
| 42 | 46,238 | 46,595 | **+357** |
| 100 | 46,017 | 46,339 | **+322** |
| 200 | 46,116 | 46,478 | **+362** |
| 500 | 46,149 | 46,517 | **+368** |
| 999 | 46,093 | 46,497 | **+404** |
| 1234 | 46,288 | 46,681 | **+393** |
| 2024 | 46,204 | 46,526 | **+322** |
| 5000 | 46,190 | 46,555 | **+365** |
| 9999 | 46,196 | 46,594 | **+398** |

## Aggregate

- **Mean delta: +364.8 buildings (+0.79% score)**
- **Median: +368**
- Std (paired): 26.7
- Standard error of mean: 7.4
- **95% CI: [+350, +379]** — well above zero
- **Wins: 13 / 13 seeds (100%)**
- Worst seed gain: +322; best: +404

This is the cleanest score improvement shipped to date. For comparison:
- Dynamic allocator (PR #88-92): mean +36, std 133, 8/13 wins, 95% CI includes 0
- This (hybrid runner): mean +365, std 27, 13/13 wins, 95% CI [+350, +379]

The hybrid is **10× larger effect with 6× tighter variance**.

## Per-cell mean deltas

| cell | tiled | hybrid | Δ |
|---|---:|---:|---:|
| τ=0.25 k=50 | 1,864 | **2,018** | **+154** |
| τ=0.25 k=500 | 9,551 | 9,551 | 0 |
| τ=0.25 k=1000 | 12,264 | 12,264 | 0 |
| τ=0.5 k=50 | 644 | **745** | **+101** |
| τ=0.5 k=500 | 5,402 | 5,402 | 0 |
| τ=0.5 k=1000 | 9,067 | 9,067 | 0 |
| τ=0.75 k=50 | 158 | **269** | **+110** (+70%) |
| τ=0.75 k=500 | 2,437 | 2,437 | 0 |
| τ=0.75 k=1000 | 4,736 | 4,736 | 0 |

All gain comes from k=50. All k≥500 cells are exactly the tiled values
(merge picked tiled side on every k≥500 sub-problem across all 13 seeds).

τ=0.75 k=50 went from 158 → 269 (+70%) — the largest relative gain of any
cell in our codebase's history.

## Why it works

At k=50 across n=12,860 buildings split into ~43 tiles, the DP allocator
gives ~1.16 antennas per tile. Most tiles get exactly 1 antenna. Per-tile
SA on 1 antenna is degenerate — most move types (swap, gradient,
intra-tile LNS) require k≥2 within the tile.

Mono's path uses global SA over all 50 antennas. It can swap antenna 7
with antenna 23 anywhere on the map, run GRASP multi-start with diverse
seeds (42 restarts observed on τ=0.75 k=50 in earlier tests), and
generally outpace tiled on sparse-k.

## Cost

- Wall time: ~50 min (~1.4× a single tiled run at 1800s)
- Tiled gets 1800s budget; mono gets 600s for 3 cells (~200s/cell)
- Memory: independent peaks, not concurrent

## Recommendation

**Use the hybrid for competition day.** Add to SUBMISSION.md as the
recommended invocation:

```bash
bash scripts/hybrid_run.sh \
    --input data/competition/competition.geojson \
    --output submission.txt \
    --time-budget 1800 \
    --seed 42
```

Backout: plain `./target/release/giscup-2026 ... --time-budget 1800 --auto`
still works and produces an unmodified tiled-only submission.

## Future work

- Could mono win on k=500 too if given a longer budget? Worth a one-off
  test (mono with budget=1800s, 3 k=500 cells only).
- The hybrid could be extended to "any cell where mono > tiled" rather
  than fixed k=50 partition. Requires both paths to compute all cells —
  expensive.
- For datasets very different from the sample, the k threshold for hybrid
  may shift. Document but don't pre-optimize.
