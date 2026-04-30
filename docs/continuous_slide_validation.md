# Continuous antenna slide — validated, but cost-benefit doesn't pencil

## Idea

After the per-cell SA + rescue pipeline picks the final antennas at
discrete 5m-spaced candidate positions, slide each antenna along its
building edge by ±0.5m looking for a sub-grid improvement. Accept if
the rescued (borderline-aware exact) count goes up.

## Implementation (branch `continuous-slide-apr29`, not merged)

- `src/antenna_refine.rs::slide_antennas_continuous` — per-antenna 1D
  line search. Pre-computes per-antenna `sees[a] = Vec<(b, s)>` via
  R-tree query (range capped at 500m). Maintains `vis_count[b][s]`
  (number of antennas seeing each sample). For each antenna, removes
  its contribution, evaluates 3 trial positions (−0.5m, current,
  +0.5m), picks the best.
- Wired into `solve_tiled` between Phase-4-winner-selection and the
  CELL_SUMMARY. 20s deadline cap per cell.
- **Paired rescue gating**: when slide moves any antennas, run
  `rescue_with_borderline_exact` on BOTH the original and the slid
  set, take the higher. This is necessary for correctness — slide's
  internal sampled count uses RESCUE_SPU which differs from SA's
  per-tile-sampled SPU, so direct comparisons are unsafe.

## Validation (seed=42, sample dataset, 1800s budget)

| cell | baseline | with slide | Δ | slide outcome |
|---|---:|---:|---:|---|
| τ=0.25 k=50    |  1,869 |  1,869 |    0 | saturated, 0 moved |
| τ=0.25 k=500   |  9,578 |  9,549 |  −29 | accepted (+1), but SA variance −30 |
| τ=0.25 k=1000  | 12,320 | 12,266 |  −54 | rejected (tied), pure variance |
| τ=0.5 k=50     |    646 |    645 |   −1 | saturated, 0 moved |
| τ=0.5 k=500    |  5,394 |  5,385 |   −9 | rejected (tied), pure variance |
| τ=0.5 k=1000   |  9,068 |  9,100 |  +32 | rejected (tied), variance favorable |
| τ=0.75 k=50    |    160 |    156 |   −4 | accepted (+1), variance −5 |
| τ=0.75 k=500   |  2,455 |  2,402 |  −53 | accepted (+1), variance −54 |
| τ=0.75 k=1000  |  4,748 |  2,438 | **−2,310** | budget exhausted, cell cut short |
| **total**      | **46,238** | **43,810** | **−2,428** | overall regression dominated by cell 9 |

Excluding the budget-exhausted cell 9: 8-cell Δ = **−118**.

## Diagnosis

1. **Slide DOES find genuine sub-grid improvements**: cells 2, 7, 8 had
   slide accepted with +1 to the rescued count each, validated by the
   paired-rescue comparison. So the mechanism works.

2. **Paired rescue is too expensive**: each per-cell rescue takes ~2-3
   minutes on a 12K-building dataset. With 4 paired rescues firing
   per run (cells 2, 3, 5, 6, 7, 8 — 6 actually), total rescue
   overhead ~12-18 minutes on a 30-minute budget.

3. **Budget exhaustion knocks out the last cell**: the rescue overhead
   eats into the dynamic-allocator budget for later cells. Cell 9
   (τ=0.75 k=1000, hardest cell) hit the global deadline mid-SA and
   produced a partial result, costing 2,310 buildings.

4. **The per-cell gain (+1) is buried in SA variance (~30-50 per
   cell)**. Even when slide is genuinely accepted with +1, the SA's
   own RNG-trajectory variance dwarfs the slide gain on a
   per-cell-per-seed basis.

## Why naïve gating won't work

I tried gating on slide's internal sampled count (`slid_count >
pre_count`) but the metrics use different SPU (slide uses RESCUE_SPU,
the cell pipeline uses SA's per-tile-sampled at lower SPU). The
comparison is meaningless and triggered "Slide accepted" on cells
where slide moved 0 antennas. Paired rescue against the canonical
metric (rescue_with_borderline_exact) is the correct gating, but it's
too expensive to run twice per cell.

## Possible salvage paths

1. **Skip paired rescue, always accept slid_antennas** when positions
   changed. Risk: ~−1 per accepted cell (rare). Cost: 0. Net expected:
   +1 to +2 per seed. Marginal but positive.

2. **Move slide after the global final verification**: run slide on
   already-rescued antennas, then re-verify only those that moved.
   Avoids the per-cell rescue overhead since global verify happens
   once at the end. Requires restructuring the pipeline output.

3. **Trust the global final verify**: run slide per-cell with no
   gating, hand the slid antennas to the global verify, accept
   whatever score it gives. Simplest; risk is small if slide's
   internal metric is well-correlated with rescued metric.

4. **Cache rescue(orig) once per cell**: requires running rescue at
   end of every cell (currently only happens via Phase 4 which is
   off). Overhead would be N rescues per run instead of N+M.

Of these, (1) or (3) would salvage the design. (2) is the cleanest
architectural fix but requires more code changes.

## Decision

Closing branch `continuous-slide-apr29` unmerged. The mechanism works
but the gating overhead at single-seed scale outweighs the gain.
Module is preserved on the branch for future revisit.

## Future work

Combined with the **dynamic granularity** idea (progressively refine
candidate set during SA, not just at end), continuous slide could be
restructured as part of a multi-resolution search:
- Start coarse (10m candidates), let SA converge
- Add 5m candidates near current antennas, continue SA
- Add 1m candidates near current antennas, continue SA
- Final 0.25m slide pass (the current `slide_antennas_continuous`)

This avoids the per-cell rescue overhead because SA's incremental
machinery handles the candidate-set extension natively. Larger
architectural change but more aligned with how the solver already
works.
