# Dynamic budget allocator — multi-seed validation

## Setup

3 seeds × 2 variants × 1800s budget on `data/competition/sample.geojson`.
Variants: static (current default, cell_weight=tau_w × k_factor) vs
dynamic (--dynamic-budget enabled, observed-velocity-based reallocation
with 45s warmup floor and submodular-bound early-exit on non-tiled paths).

## Per-seed totals

| seed | static | dynamic | Δ (dynamic − static) |
|---:|---:|---:|---:|
| 1 | 46,258 | 46,117 | **−141** |
| 42 | 46,083 | 46,238 | **+155** |
| 1234 | 46,133 | 46,288 | **+155** |

**Mean static: 46,158** (std 90)
**Mean dynamic: 46,214** (std 88)
**Mean delta: +56 buildings (+0.12%)**

2 of 3 seeds favored dynamic. Effect size (~56) is smaller than the
intra-variant standard deviation (~90), so a single trial cannot
reliably distinguish the two. Mean across seeds is the right comparison.

## Per-cell mean deltas (dynamic − static)

| cell | static | dynamic | Δ |
|---|---:|---:|---:|
| τ=0.25 k=50 | 1,865 | 1,860 | −4 |
| τ=0.25 k=500 | 9,564 | 9,570 | +6 |
| τ=0.25 k=1000 | 12,279 | 12,291 | +12 |
| τ=0.5 k=50 | 645 | 644 | 0 |
| τ=0.5 k=500 | 5,406 | 5,413 | +7 |
| τ=0.5 k=1000 | 9,079 | 9,084 | +5 |
| τ=0.75 k=50 | 156 | 161 | +5 |
| τ=0.75 k=500 | 2,428 | 2,445 | **+17** |
| τ=0.75 k=1000 | 4,736 | 4,745 | +9 |

Hard τ=0.75 cells consistently positive. Easy cells near-flat. Pattern
matches the design intent (funnel time toward high-velocity cells).

## Decision

Per pre-stated criterion ("default-on if dynamic wins ≥2/3 seeds AND
mean delta > 0"), both conditions met. Defaulting `--dynamic-budget=true`.

Use `--dynamic-budget=false` to revert to the static allocator.

## Caveats

- One seed (seed=1) regressed by 141 buildings. The mechanism CAN hurt
  in single trials.
- The competition sample is over-tuned for static weights. The real
  expected value of dynamic is on datasets with different difficulty
  profiles than the sample. Not yet measured at scale.
- Static weights remain reasonable as a fallback. The flag preserves
  full backward compatibility.

## Future work

- Run multi-seed on the 25k/50k synthetic datasets (where static weights
  may mis-predict more) to test the cross-dataset generalization.
- Consider adapting warmup floor based on remaining budget (e.g. 45s
  for 1800s, 15s for 300s).
