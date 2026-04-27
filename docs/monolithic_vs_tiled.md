# Monolithic vs Tiled — head-to-head A/B

## Question

The solver picks monolithic when `n < 5000`, tiled otherwise. We've never
directly measured the score gap between paths on the *same* dataset.

## Setup

- Dataset: `data/scalability/abtest_4500.geojson` (4,500 buildings,
  sample-density, generated with `--mimic-sample`).
- 3 seeds × 2 paths × 600s budget (forced via the new `--tile-threshold`
  flag: 0 = always tiled, usize::MAX = always monolithic).
- Same other tuning (auto-tune, dynamic budget on, etc.).

## Results

| seed | monolithic | tiled | Δ (tiled − mono) |
|---:|---:|---:|---:|
| 1 | 23,266 | 23,121 | **−145** |
| 42 | 23,249 | 23,139 | **−110** |
| 1234 | 23,311 | 23,171 | **−140** |
| **mean** | **23,275** | **23,144** | **−131** |
| std | 32 | 25 | (paired) |

**Tiled is consistently 110–145 buildings worse than monolithic at
n=4500.** Effect is ~0.57% of total score and consistent across all
3 seeds (no overlap with seed noise).

## Per-cell breakdown (tiled − mono, mean across seeds)

| cell | mono | tiled | Δ |
|---|---:|---:|---:|
| τ=0.25 k=50 | 910 | 872 | **−39** |
| τ=0.25 k=500 | 4,386 | 4,368 | −18 |
| τ=0.25 k=1000 | 4,428 | 4,414 | −14 |
| τ=0.5 k=50 | 387 | 388 | +1 |
| τ=0.5 k=500 | 3,394 | 3,360 | **−34** |
| τ=0.5 k=1000 | 4,339 | 4,299 | **−40** |
| τ=0.75 k=50 | 179 | 175 | −4 |
| τ=0.75 k=500 | 1,805 | 1,816 | +10 |
| τ=0.75 k=1000 | 3,447 | 3,452 | +5 |

Pattern:
- **Tiled clearly worse** on easy/medium cells (τ=0.25, τ=0.5 k=500/1000).
  Per-tile greedy misses cross-tile coverage opportunities; cross-tile
  bonus estimation only partially compensates.
- **Tiled slightly better** on the hardest cells (τ=0.75 k=500/1000).
  Per-tile parallelism + iterative SA refinement helps where the global
  problem is too large for one SA loop to escape local optima.

## Wallclock cost

| path | mono | tiled |
|---|---:|---:|
| solver+verify wall (mean of 3) | 1,102s | 417s |
| ratio | 2.6× tiled | 1× |

Mono is ~2.6× slower wall, mostly in final verification (no antenna
range cap because n < 5000). Solver time itself is ~600s for both
(matches budget).

## Verdict

**The current `n >= 5000` threshold is sound.** Below 5000, monolithic
is meaningfully more accurate (+131 buildings on n=4500). At sample
scale (n=12,860) monolithic would not fit a 1800s budget at all, so
tiled is the only feasible option there.

## Caveats

- Only tested at n=4500 with sample-mimicking density. Different
  density profiles (sparse, very dense) might shift the crossover.
- Tested with `--dynamic-budget=true` on both paths (the new default).
  Earlier static-allocator results may differ.
- 600s budget. Longer budgets give monolithic more SA time, possibly
  widening the gap. Worth a follow-up.

## Reproduction

```bash
bash scripts/ab_tiled_vs_mono.sh
```

Override dataset/budget via env: `DATASET=... BUDGET=... bash scripts/ab_tiled_vs_mono.sh`.
