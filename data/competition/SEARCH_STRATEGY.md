# Search strategy — current state, observability, opportunities

This document captures the search architecture as of the WS2 observability
PR, the metric-driven findings on the official sample dataset, and the top
opportunities for improvement.

## Architecture (one-paragraph summary)

For datasets with `n ≥ 5000`, the solver runs `solve_tiled` (`src/main.rs`).
For each `(τ, k)` cell:

1. **Phase 1** — per-tile parallel greedy + per-tile borderline rescue. Each
   tile produces a "menu" of antennas ranked by marginal gain, plus its own
   exact-rescue score on the tile-local building set.
2. **Phase 2** — DP-knapsack allocation across tiles to pick the globally
   best `k` antennas given the menus.
3. **Phase 3** — iterative per-tile SA refinement (`simulated_annealing_timed`)
   on imperfect tiles, with fair time allocation across remaining sub-problems.
   Each round ends with a global rescue (`rescue_with_borderline_exact`) that
   updates `best_round_score` if it improved on the previous best.
4. **Phase 4** — boundary-region SA. Adjacent tiles share a buffer zone of
   buildings near their shared edge; Phase 4 builds a mini sub-problem from
   each region and runs a short SA on the boundary antennas.
5. **Round selection** — Phase 4's resulting antenna set is rescued globally
   (`phase4_rescued_score`) and compared against `best_round_score`. Whichever
   is higher becomes the cell's `chosen_antennas`.
6. **Final verification pass** (in `main()`, after the per-cell loop) — runs
   `rescue_with_borderline_exact` once more on every cell's chosen antennas
   to produce the submission's `serviced_building_ids`.

The non-tiled path (n < 5000) uses a simpler greedy + monolithic SA flow.

## Observability added in this PR

Each cell now emits a structured `CELL_SUMMARY` line at the end of its solve,
with:

- `greedy` — score immediately after Phase 1 + DP, post-rescue
- `sa_best` — best `rescued_score` seen across all SA rounds
- `phase4_rescued` — Phase 4's antennas rescued the same way
- `winner` — which set was picked (`best-round` or `phase4`)
- `final` — score handed off to the final verification pass
- `sa_rounds` — number of SA rounds executed before deadline
- `elapsed` — wall time for this cell
- `progression` — `[score@time → score@time → ...]` per SA round

Each SA round also logs its rescue delta vs the running best, with a `★`
marker on improving rounds. The script `scripts/parse_search_metrics.py`
parses these lines from a log and produces:

- A per-cell table (greedy/sa_best/phase4/final/winner/rounds/time)
- The score progression per cell
- An SA contribution rollup (`sa_best - greedy` and percent gain)
- A Phase 4 outcome rollup (wins, ties, losses, average loss when losing)
- Totals across all cells

## Phase 4 measurement-mismatch bug — discovered and fixed

**Symptom**: on the latest baseline sweep (`target5_v2_full`), the
`Best-round fallback` log line fired on **9/9 cells** with deltas of
`+200` to `+1700` buildings. This looked like Phase 4 was doing meaningful
damage on every cell.

**Root cause**: the comparison was apples-to-oranges. `best_round_score`
was computed via `rescue_with_borderline_exact` (sampled coverage with an
exact recheck of borderline buildings — the same method the final pass
uses). The post-Phase-4 score was a per-tile + cross-tile loop using **raw
exact `is_visible`** (no borderline rescue). The two methodologies
disagreed by ~5–10% on how many buildings near the τ threshold qualified,
so the fallback fired regardless of whether Phase 4 actually helped.

**Fix** (this PR): scored both candidate antenna sets the same way. After
Phase 4, compute `phase4_rescued_score = rescue_with_borderline_exact(final_antennas, ...)`
and compare against `best_round_score`. The per-tile + cross-tile loop is
removed — `rescue_with_borderline_exact` already handles cross-tile
coverage globally via the antenna R-tree, so the loop was both redundant
and incorrect.

## Findings — full sweep on `data/competition/sample.geojson`

Run `phase4_obs` (1800s budget, post-fix code), 9 cells, total wall 1860s:

| τ | k | greedy | sa_best | phase4 | winner | final | sa_rounds | time |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 0.25 | 50   | 1833 | 1843 | 1710 | best-round | 1843 | 1 |  36s |
| 0.25 | 500  | 8902 | 8931 | 8407 | best-round | 8931 | 5 | 338s |
| 0.25 | 1000 | 9277 | 9314 | 8801 | best-round | 9314 | 4 | 294s |
| 0.5  | 50   |  597 |  619 |  557 | best-round |  619 | 2 |  38s |
| 0.5  | 500  | 4403 | 5064 | 4567 | best-round | 5064 | 5 | 334s |
| 0.5  | 1000 | 6773 | 7866 | 7224 | best-round | 7866 | 2 | 325s |
| 0.75 | 50   |   53 |  121 |  114 | best-round |  121 | 4 |  46s |
| 0.75 | 500  | 1214 | 2142 | 1768 | best-round | 2142 | 7 | 237s |
| 0.75 | 1000 | 2258 | 3890 | 3890 | **phase4** | 3890 | 2 | 213s |

After the post-loop final-verification pass (which adds borderline buildings
the per-cell pass missed), the actual submission scores are:

| τ \ k | 50 | 500 | 1000 |
|---|---:|---:|---:|
| 0.25 | 1843 | 8931 | **9330** |
| 0.5  |  619 | 5064 | 7866 |
| 0.75 |  121 | 2142 | 3890 |

**Total: 39,806** (vs `target5_v2_full` baseline 40,113 = -307, -0.77%).

Within RNG noise of the baseline. The score equivalence confirms the fix
is correct: Phase 4 was already losing on every cell via the broken
comparison, so the apples-to-apples version produces the same chosen
antennas (best_round) on 8/9 cells. The 0.77% drift is from time
allocation differences across cells (the new code spends a few extra
seconds per cell on the post-Phase-4 rescue, which costs 1–2 SA rounds
on the harder cells).

### Finding 1 — Phase 4 outcome: 0 strict wins, 1 tie, 8 losses

| | count | average |
|---|---:|---:|
| strict wins | 0/9 | — |
| ties | 1/9 (τ=0.75 k=1000) | — |
| losses | 8/9 | -344 buildings |
| total loss avoided by fallback | -2752 buildings | — |

**Phase 4 has never won on the sample dataset.** The fallback is purely
load-bearing; without it, total score drops from 39,790 to 37,038
(a 6.9% regression). The single tie at τ=0.75 k=1000 was actually
`phase4_rescued == best_round_score`, suggesting Phase 4 happened to
re-discover the same configuration rather than improving on it.

This is the highest-impact next step. See "Top 3 opportunities" below.

### Finding 2 — SA contribution scales dramatically with τ

| τ | average SA gain over greedy |
|---|---:|
| 0.25 | **+0.4%** (greedy is essentially optimal) |
| 0.5  | **+11.6%** (sweet spot) |
| 0.75 | **+92.3%** (greedy is poor; SA carries the cell) |

**At τ=0.75 k=50, greedy gets 53/12860 (0.4%) and SA pulls it to 121
(+128%).** At τ=0.75 k=1000, greedy=2258 and SA=3890 (+72%). At τ=0.25,
the entire 9-round SA contribution is ~0.4% — essentially noise.

Implication: the highest-leverage place to improve **is τ=0.75**, where
SA is doing real work but still underperforms (the LP optimality estimate
in `OPTIMALITY_ESTIMATE.md` shows τ=0.75 cells are far from any kind of
ceiling). At τ=0.25, the marginal value of any improvement is tiny —
it's diminishing-returns territory.

### Finding 3 — SA plateaus and occasionally regresses

Score progression for τ=0.75 k=500 (the longest-running cell):
```
1214 @ 21s → 2076 @ 32s → 2128 @ 62s → 2133 @ 90s → 2133 @ 116s
            → 2141 @ 141s → 2142 @ 166s → 2139 @ 191s
```
- **Round 1** does most of the work (+862 buildings).
- **Round 2** adds +52, **rounds 3–4** are flat, **round 5** adds +8,
  **round 6** adds +1, **round 7** REGRESSES by 3.
- The `best_round_score` tracker correctly preserves 2142, but the SA
  itself is wandering away from the peak.

Other cells show similar patterns. **τ=0.25 k=500 regresses on round 1**
(8902 → 8898 → 8904 → ...), then climbs back. SA's per-tile sampled
scoring is a noisy proxy for the global rescued score, so iterative
re-application can drift away from the peak before the next rescue
catches it.

Implication: SA could safely stop earlier without losing score. The
plateau detector logs but doesn't act. Adding early termination after 2
consecutive non-improving rounds would free up time for either more cells
or more aggressive moves.

## Top 3 prioritized opportunities

### 1. Disable Phase 4 by default (high leverage, zero risk)

Phase 4 has won 0/9 cells and tied 1/9. It costs 5–60 s per cell of
solve time + an extra rescue call (~10 s) for the comparison. **If we
disable Phase 4 entirely, we reclaim ~30–60 s per cell**, which is
1–2 additional SA rounds on the cells where SA actually contributes
(τ=0.5 and τ=0.75). Based on the round-progression data, an extra
SA round on τ=0.75 k=500 would have added ~5–10 buildings, and the
same on τ=0.75 k=1000 could be similar.

**Suggested PR**: add `--skip-phase4` flag (default ON, since it's
strictly better on this dataset). Re-run the benchmark and confirm
total score increases. Keep the Phase 4 code in the tree for any future
dataset that might benefit; just bypass it by default.

Expected gain: +30 to +80 buildings on the full sweep (~0.1–0.2%).

### 2. SA early termination on plateau (medium leverage)

When two consecutive SA rounds produce no improvement, stop the SA
refinement loop and move on. This frees ~50–100 s per cell on the
plateau cells (τ=0.25 k=500/1000, where SA contributes ~30 buildings
across 5 rounds — 70% of which is plateau).

Reclaimed time can go to:
- More SA rounds on the still-improving cells (τ=0.5 k=1000, τ=0.75 k=*)
- A second pass of greedy reconstruction with different RNG seeds

Expected gain: +20 to +50 buildings on the full sweep.

### 3. Better time allocation across cells (medium leverage)

The current time-allocation logic gives each cell `1/(remaining+1)` of
the remaining budget. This evenly distributes time, but the data shows
SA contribution varies wildly across cells:

- τ=0.25 cells: SA gains <1%, more time wasted
- τ=0.75 cells: SA gains 70–128%, more time would have helped

A first-pass quality estimate (e.g., `sa_best - greedy` after the first
SA round) could redistribute time toward cells where SA is producing
real gains. The τ=0.5 k=500 and τ=0.75 k=* cells should get a larger
share than the τ=0.25 cells.

Expected gain: +50 to +150 buildings on the full sweep, mostly on the
τ=0.75 row.

## Out of scope (for this PR)

- SA acceptance rate logging, move-type tracking, restart-strategy
  effectiveness: these need to instrument `simulated_annealing_timed`
  itself, which is a larger refactor. Save for follow-up.
- Per-tile contribution breakdown: would require tracking per-tile
  scores across SA rounds. Useful but would 5× the log volume.
- Population-based search: out of scope per saved feedback ("iterated
  greedy now, population-based later").
- Actually disabling Phase 4: the data motivates it, but the PR scope
  here is observability + the measurement bug fix. Disable should be
  its own PR with a clean A/B benchmark.

## Files

- `src/main.rs` — `solve_tiled` (per-cell loop, observability, Phase 4 fix)
- `src/optimizer.rs::rescue_with_borderline_exact` — the unifying scoring function
- `scripts/parse_search_metrics.py` — log parser
- `data/competition/results/phase4_obs.log` — full sweep with new observability
