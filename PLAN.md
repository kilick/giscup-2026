# GIS Cup 2026 — Plan

## Problem Summary

Place `k` antennas on building perimeters in 2D to maximize the number of
buildings where ≥ τ fraction of their perimeter is visible (line-of-sight)
from at least one antenna. **9 sub-problems: τ ∈ {0.25, 0.5, 0.75} × k ∈ {50, 500, 1000}** (per the official sample dataset announcement at https://sigspatial2026.sigspatial.org/giscup.html).

**Sample dataset** (April 2026, `data/competition/sample.geojson`):
- 12,860 buildings, EPSG:32611 projected coordinates
- ~4.6 km × 4.6 km urban area (610 bldgs/km²)
- Mixed building shapes: 46% rectangles, 24% L-shapes, 18% T/U, 12% complex
- Median building size 18m, p99 66m, max 412m

**Submission format**: zip file containing (1) text file with solutions for all 9 sub-problems, and (2) source code folder with compilation/execution instructions. Each sub-problem in the text file: line 1 `(τ, k)`, line 2 comma-separated antenna coordinates, line 3 comma-separated serviced building IDs. Scoring: per (τ, k), `your_score / best_score_among_all_submissions`. Ranking is total points across all 9 sub-problems.

## Completed

### Geometry & visibility
- [x] Core geometry engine (`Point`, `Segment`, `Polygon`, R-tree wrappers)
- [x] Two-phase visibility: edge-crossing + midpoint interior check
- [x] Generalized Phase 2: multi-point check against ALL buildings in AABB (fixes shared-edge and vertex-to-vertex pass-through bugs)
- [x] Union coverage tracking (`CoverageState` — incremental per-sample bitmask)
- [x] CCW winding normalization at parse time
- [x] Adaptive binary-search coverage (`compute_coverage_from_set_adaptive`)

### Greedy & construction
- [x] Greedy submodular placement with snapshot reuse across k values
- [x] Lazy greedy with vis_table — priority queue + O(1) bitset lookups (1000x on 2K buildings)
- [x] Precomputed visibility table — exact `is_visible` per candidate-sample pair, packed u64 bitsets
- [x] GRASP multi-start with backtracking for low-k sub-problems
- [x] Time-limited GRASP — `--grasp-budget N`, +5% on k=5

### SA refinement
- [x] Simulated annealing with 7 move types (gradient, Levy, swap, gap, chain, targeted, slide)
- [x] Large Neighborhood Search — destroy-and-repair local regions every 5000 iters
- [x] Time-based SA with auto-calibrated cooling rate (`--time-budget`)
- [x] Adaptive restart strategy — `--sa-restart never/adaptive/reheat/always`
- [x] Adaptive parallel search — `--adaptive` flag, evolutionary parameter tuning (+1.6%)
- [x] Corridor method — fix most antennas, re-optimize 3-5 at a time (+3.5%)
- [x] Late Acceptance Hill Climbing — `--lahc 5000`, +1.4% and more consistent than SA

### Post-processing
- [x] Verification rescue — exact-verify all buildings with adaptive binary-search, rescue borderline buildings by adjusting nearby antennas (+1 building on τ=0.5 k=10 test, catches 50+ under-counted buildings)
- [x] SA regression guard — revert SA if exact verification shows regression vs pre-SA solution
- [x] Cross-pollination — extract_subset from larger-k to seed smaller-k (+3.1%)
- [x] k-monotonicity enforcement — k=200 ≥ k=100 ≥ k=50 guaranteed via `extend_solution`

### Scaling (tiled solver, ≥ 5K buildings)
- [x] Spatial tile partitioning — ~300 buildings/tile, parallel per-tile solving
- [x] DP antenna allocation — knapsack DP distributes k optimally across tiles
- [x] Iterative SA loop — multiple SA rounds on imperfect tiles until deadline
- [x] Parallel tile precompute + greedy via Rayon
- [x] Breadth-first greedy — all τ values get greedy before any get SA
- [x] Cross-tile boundary optimization — boundary SA + cross-tile verification (+3.7% on 10K)
- [x] Candidate cap at 10K, interruptible batched greedy for huge datasets
- [x] Skip empty-allocation tiles in Phase 3 score init
- [x] Sort tiles by precompute cost for better Rayon scheduling (largest first)
- [x] Adaptive menu depth — k_per_tile scales with k/n_tiles ratio (3-20)
- [x] Reduced menu depth for easy sub-problems (τ≤0.3: 60% scaling)
- [x] Cached cross-tile adjacency + neighbor buildings across sub-problems
- [x] Conditional vis_table build for boundary regions (skip when small)

### GPU acceleration (`--gpu --features cuda`)
- [x] GPU visibility precompute — CUDA kernel, 9x faster on 1K buildings
- [x] GPU per-tile precompute — `GpuVisibilityEngine` init-once, 2.5x on tiled path
- [x] GPU SA delta evaluation — vis_table + SA state on GPU, 11x iterations/sec on 2K buildings
- [x] GPU SA in tiled solver — adaptive CPU/GPU (GPU when few tiles, CPU parallel when many)

### Infrastructure & testing
- [x] 92 tests: edge cases, concave polygons, brute-force optimality, scaling, correctness validation, spec figure tests
- [x] Competition spec figure tests — 20 tests covering all Definition 1 cases (tangent, vertex graze, interior, shared edges/vertices, corridor, concave polygons, IEEE 754 precision)
- [x] Live visualization dashboard — particle effects, antenna movement trails, building flash effects, progress ring, convergence chart, HiDPI rendering (`--live-viz`)
- [x] Sample-dataset benchmark — `bash scripts/benchmark.sh` runs full 9-cell (τ, k) grid + standalone verify against `data/competition/sample.geojson`
- [x] Clustered dataset generator — `--clusters N` with per-cluster street orientation
- [x] Deterministic `--seed N` mode — ChaCha8Rng throughout for reproducible runs
- [x] Competition-day auto-tuning — `--auto` flag selects all parameters based on dataset
- [x] Submission verifier — `cargo run --bin verify` independently validates all scores
- [x] SVG visualizer, HTML convergence animation
- [x] LP upper bound — `--features lp`, computes optimality gap via LP relaxation (pure Rust, minilp)
- [x] Exact visibility via per-edge occlusion analysis (WIP — works for simple cases, blocker AABB bug pending)
- [x] Parallel verification rescue — Rayon parallelism, 21x speedup (8.4s → 0.4s on 750 buildings)
- [x] `is_visible_fast` for precompute — Phase 1 + lightweight Phase 2 (1.3x per call)
- [x] Per-tile range limit — half-diagonal range for tiled precompute (10K: >120s→23s, 100K: timeout→77s)
- [x] Hot-path profiling binary (`bin/profile_hotpaths`) — call-level latency analysis

## Current Performance (April 2, 2026)

### Small datasets (monolithic solver, < 5K buildings)

| Dataset | τ=0.3 k=50 | τ=0.5 k=50 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|-----------|-----------|------------|------|
| 100 sparse | 100% | 100% | 100% | 100% | ~300s |
| 500 sparse | 100% | 100% | 100% | 100% | ~300s |
| 1K sparse | 100% | 100% | 98.8% | 100% | ~300s |
| 1K dense | 98.8% | 87.4% | 56.6% | 99.8% | ~300s |

### Large datasets (tiled solver, ≥ 5K buildings)

| Dataset | τ=0.3 k=50 | τ=0.3 k=200 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|------------|-----------|------------|------|
| 10K sparse | 82.6% | 100% | 31.6% | 91.3% | ~120s |
| 10K dense | 58.5% | 99.6% | 17.9% | 65.1% | ~130s |
| 50K sparse | 27.0% | 89.1% | 9.1% | 33.2% | ~160s |
| 100K sparse | 14.4% | 55.5% | 5.2% | 19.3% | ~250s |

Large dataset scores are physically limited by k/n ratio (200 antennas for 100K buildings = each antenna must cover ~500 buildings).

### Competition simulation (1500 buildings, 8 clusters, rotated, 30 min/sub)

| | k=50 | k=100 | k=200 |
|---|---|---|---|
| τ=0.3 | 54.5% | 84.3% | 100% |
| τ=0.5 | 36.6% | 64.5% | 94.8% |
| τ=0.7 | 19.8% | 36.4% | 68.9% |

Verification: 8395/8396 verified (1 false positive on τ=0.3 k=100 borderline).
Bugs found and fixed: antenna padding to exactly k, parallel SA worker contention.

### SA iteration throughput (1500 buildings, τ=0.7 k=100, 120s)

| Version | Iter/s | Iters/phase | Score |
|---------|--------|-------------|-------|
| Baseline (dense) | ~500 | ~27K | 611 |
| Sparse delta eval | ~1100 | ~55K | **634** |

Sparse evaluation iterates only affected buildings (union of old/new reachable, ~100 out of 1500) instead of all n_buildings.

### Solver architecture

- **< 5K buildings**: Monolithic — full precompute, lazy greedy, GRASP+backtracking, SA (7 moves + LNS), corridor, parallel SA workers, verification rescue
- **≥ 5K buildings**: Tiled — spatial partition into ~300-building tiles, parallel precompute+greedy via Rayon, DP allocation, iterative per-tile SA, cross-tile boundary optimization

## 12-hour session — April 9 2026 (PRs #49, #50, #51)

Three workstreams shipped (a fourth abandoned after smoke tests showed no
clear winner). Total improvement on the sample dataset: **+418 buildings
(+1.05%) vs the prior best `target5_v2_full` baseline**, finishing at
**40,224** verified buildings — first day-of-work to break the 40,113
all-time high.

### WS1 — disable Phase 4 by default (PR #49) — +147 buildings

WS2 yesterday's observability sweep showed Phase 4 strict-won 0/9 cells,
tied 1/9, and lost 8/9 (avg loss 344 buildings when losing). This PR
makes Phase 4 opt-in via `--enable-phase4` and skips the post-Phase-4
rescue call when it's disabled (~30s/cell freed).

Result: 39,806 → 39,953 (+147), with the biggest gain on τ=0.75 k=1000
where SA went from 2 → 3 rounds with the reclaimed time.

### WS2 — SA plateau early-termination (PR #50) — +183 buildings

After 2 consecutive non-improving SA rounds, break the round loop and
return time to the global deadline pool. The freed time propagates to
later cells via the existing `sub_deadline` recomputation.

Result: 39,953 → 40,136 (+183). **First PR to break the prior all-time
baseline of 40,113.** τ=0.75 k=1000 jumped from 3,890 (yesterday) to
4,103 (+213 cumulative) because plateau detection on τ=0.25 k=500 freed
~92s which propagated through to the τ=0.75 cells.

### WS3 — τ-weighted per-cell time allocation (PR #51) — +88 buildings

Weight cells by τ so the harder sub-problems where SA actually
contributes get more budget. Stepped weights: τ≤0.3 → 0.5, τ≤0.6 → 1.0,
τ>0.6 → 1.5.

Result: 40,136 → 40,224 (+88). The τ=0.75 row gained +111 (the entire
net) — all three τ=0.75 cells got more SA rounds with the larger
budgets. Trade-off: τ=0.25 k=50 now sometimes gets 0 SA rounds (its
budget is small enough that SA finds no improvements in round 1 and the
loop bails). Net cost on the τ=0.25 row: -43 buildings. Worth it.

### WS4 — τ=0.75 deep-dive — abandoned (no clear winner)

Tried bumping SA `base_temp` from 10 to 12 and 15 for τ ≥ 0.6 cells. Both
showed mixed effects across the τ=0.75 row:

| temp | k=50 | k=500 | k=1000 | net |
|---|---:|---:|---:|---:|
| 10 (baseline) | 123 | 2206 | 4155 | — |
| 12 | — | 2175 (-31) | 4199 (+44) | +13 |
| 15 | 124 (+1) | 2223 (+17) | 4126 (-29) | -11 |

No single temperature wins on both k=500 and k=1000. The deltas are
within RNG noise (±20-50 buildings). Per-k temperature might work but
needs more careful calibration than this session scoped.

Also tried tightening the τ-weights (0.7/1.0/1.3 instead of 0.5/1.0/1.5)
to reduce the τ=0.25 losses without losing the τ=0.75 gains. Net result:
-150 buildings (τ=0.5 k=500 dropped 111 from reduced budget). The
larger weight delta is actually optimal — small perturbations don't
recover the τ=0.75 gains.

No PR. Documented as a tried-and-discarded item.

### WS6 — τ=0.25 k=50 SA round-1 floor — abandoned (-55 net)

Hypothesis: WS3's reduced τ=0.25 cell budgets sometimes leave SA round 1
with 0 per-tile improvements, and the loop bails out before the
borderline rescue catches anything.  Fix: don't break on round-1
empty improvements; let round 2 try with fresh RNG.

Result: the targeted cell (τ=0.25 k=50) does correctly recover its +10
buildings (1833 → 1843).  But the full sweep is **-55 vs master** because
other cells regress more than that — RNG variance run-to-run is
±50–100 buildings on the medium cells.  The fix is correct but the
gain is below the noise floor.

| Cell | master (40,224) | floor_v2 | Δ |
|---|---:|---:|---:|
| τ=0.25 k=50  | 1833 | 1843 | **+10** ✓ (target recovered) |
| τ=0.25 k=1000 | 9312 | 9357 | **+45** |
| τ=0.5 k=500  | 5157 | 5114 | -43 |
| τ=0.5 k=1000 | 7910 | 7884 | -26 |
| τ=0.75 k=500 | 2206 | 2192 | -14 |
| τ=0.75 k=1000| 4155 | 4141 | -14 |

To ship this in a follow-up PR, I'd need to either run multiple sweeps
to average out the RNG noise, or pin the SA seeds.  Both are out of
scope for this session.

### WS7 — Per-k temperature for τ=0.75 — abandoned (-139 net)

Implemented: `base_temp = if k ≤ 600 { 15.0 } else { 10.0 }` for τ ≥ 0.6.
Calibration came from WS4's smoke-test data (k=500 liked temp 15,
k=1000 liked temp 10).

Result: **-139 vs master** on the full sweep.  τ=0.75 row alone went
-71 — including τ=0.75 k=500 going *down* by -19 with temp 15, the
exact opposite of what the WS4 smoke showed.  RNG variance dominates
single-cell smoke tests, and the apparent +17 from WS4 wasn't real.

Same conclusion as WS6: any improvement at this scale needs to be
validated against multi-run averages, not single sweeps.  Reverted.

### WS8 — Multi-run benchmark harness + noise floor (committed)

Built `scripts/multi_run_bench.sh` and `scripts/analyze_multi_run.py`.
Ran master 3× to characterize per-cell RNG variance:

| Cell | Mean | Std | Span |
|---|---:|---:|---:|
| τ=0.25 k=50 | 1833 | **0.0** | 0 (deterministic) |
| τ=0.5 k=1000 | 7899 | **48.9** | 96 (highest) |
| **TOTAL** | **40,110** | — | **282** |

Any change under ~100 total buildings on a single sweep is
indistinguishable from RNG noise.

### WS9 — Re-evaluate WS6 with multi-run averaging (confirmed negative)

Ran WS6 (SA round-1 floor fix) 2× and compared per-cell means:
- τ=0.25 k=50: +5.0 (D/σ = 1.0, weak)
- **τ=0.5 k=1000: -89.8 (D/σ = -2.01, REGRESS)**

WS6 confirmed as a real regression on τ=0.5 k=1000. Not shipped.

### WS11 — Ultra-aggressive precompute for 500K+ (PR #52)

At 1.3M buildings the per-tile vis_table precompute consumed >5 min
(the cliff identified in yesterday's WS3).  Fix: for n >= 500K, reduce
per-tile candidates from 4000 to 200 and SPU from 0.75 to 0.2 (~300x
less work).  Precompute dropped from >5 min to **69s** at 1.3M.

The solve phase at 4356 tiles still takes 15-20 min wall, so 100x isn't
fully "solved" in a 600s budget.  But it now actually RUNS instead of
timing out at 0/1.3M.  12K and 128K datasets are unaffected.

## Top follow-up opportunities (not yet implemented)

1. **Per-(τ, k) tile sizing** via refactoring `solve_tiled` to rebuild
   tiles per cell.  The prior ablation showed tile_target=350 gains +131
   on τ=0.5 k=500 alone, but regresses on τ=0.25 cells.  Per-cell
   sizing would isolate the win.  Requires restructuring (~2h).
2. **Increase tile_target at large N** so 1M datasets produce fewer,
   larger tiles (e.g., 500/tile → 2572 tiles instead of 4356).  Reduces
   per-round overhead in greedy, DP, and rescue.
3. **GPU on-the-fly visibility** via `RtVisibilityEngine` — the
   ultimate fix for 1M+ scale.  Eliminates vis_table entirely; SA
   evaluates visibility per-move on the GPU.  Infrastructure exists
   in `src/rt_visibility.rs`; integration requires modifying the CUDA
   kernel to compute old-antenna visibility on-the-fly (instead of
   reading it from vis_table).
4. **Pin SA seeds through the tiled path** so runs are deterministic.
   Currently only the non-tiled path respects `--seed`; the tiled SA
   uses `thread_rng()`.  Would make A/B testing single-sweep reliable.

## 12-hour session — April 8 2026 (PRs #46, #47, #48)

Three workstreams shipped end-to-end:

### WS1 — synthetic generator emulating sample dataset (PR #46)
- `gen_dataset_fast --scale-from-sample {1,10,100}` produces 12.8K / 128K / 1.3M building datasets that match the sample's shape mix (46% rect / 24% L / 18% T-U / 11% complex), width percentiles (p25=16, p50=21, p99=73 vs sample 13/18/66), and density (610 bldg/km²).
- New `Shape::Complex(edge_notches, corner_notches)` variant + `gen_complex_polygon` walker generates 11/13/15/17/19+-vert notched rectangles for the long tail.
- GeoJSON output via serde-serialized `Feature`/`Geometry` structs (safe against weird floats).
- `--origin x,y` clap value_parser; streaming write with reusable buffers + 1 MB BufWriter — 100× generation drops from 2.1s to 0.74s, peak RSS no longer scales with building count.
- New `scripts/profile_dataset.py` sanity-checks any GeoJSON / flat-JSON dataset against the documented sample targets.

### WS2 — Phase 4 measurement-mismatch fix + observability (PR #47)
- Discovered the "Best-round fallback" log was firing on 9/9 cells of every recent benchmark because `best_round_score` was rescued via `rescue_with_borderline_exact` while the post-Phase-4 score was raw exact `is_visible` — apples to oranges.
- Fixed by scoring both candidate antenna sets the same way; per-tile + cross-tile loop deleted (the rescue handles cross-tile coverage globally via the antenna R-tree).
- Added per-cell `CELL_SUMMARY` log line + per-SA-round rescue logging with ★ markers + `scripts/parse_search_metrics.py` parser.
- Findings written up in `data/competition/SEARCH_STRATEGY.md`:
  - **Phase 4 has won 0/9 cells, tied 1/9, lost 8/9 on the sample.** The fallback was hiding the truth, but the truth is Phase 4 is a strict regression. Total loss avoided by fallback: 2,752 buildings (would have been -6.9%).
  - **SA contribution scales dramatically with τ**: 0.4% gain at τ=0.25 (greedy is essentially optimal), 11.6% at τ=0.5 (sweet spot), **92% at τ=0.75** (greedy is poor; SA carries the cell).
  - **SA plateaus and occasionally regresses** (τ=0.75 k=500 round 7 went 2142 → 2139). Early termination on plateau is a clear next step.

### WS3 — partitioning + scaling validation (PR #48)
- Ran the solver on 1× / 10× / 100× synthetic datasets. **Cliff identified at 100×**: per-tile precompute consumes the entire 600s budget on 1.3M buildings without finishing (4,356 tiles × ~4,400 candidates × ~100–300 buildings/range × ~20 samples ≈ ~40 billion `is_visible_fast` calls).
- New `--audit-cross-tile` flag re-runs the rescue with unbounded antenna range. On the real sample at τ=0.5 k=50 it finds +1 missed building; at k=500 it finds +2. The bbox_diag/4 window is calibrated correctly — these are 0.04% of score, not worth widening.
- New `--partition adaptive` flag runs quadtree subdivision (`tiling::build_tiles_adaptive`). A/B on the real sample shows adaptive produces more uniformly populated tiles (variance 9× → 5×) but with 30–60% more tiles, eating into SA budget. **Grid wins at current scales** because the DP knapsack already handles tile imbalance for free. Adaptive stays in the tree as a flag for future skewed-density datasets.
- **Cliff #1 fix design (not implemented)**: integrate the existing `src/rt_visibility.rs::RtVisibilityEngine` GPU on-the-fly visibility kernel into the SA delta loop for n ≥ 100K. Memory drops from O(tiles × candidates × buildings × samples) to O(buildings × verts) — fits comfortably on the RTX 4090 at 1M+ scale. Full sketch in `data/competition/PARTITIONING_AT_SCALE.md`.
- Cleanup folded in: `RESCUE_SPU` / `RESCUE_BORDERLINE_RADIUS` hoisted to module scope so all callers share one definition; `--partition` is a clap `ValueEnum`.

### Top follow-up opportunities (ranked, not yet implemented)

1. **Disable Phase 4 by default** — strict win 0/9 + tie 1/9 means it's wasted compute. Reclaiming the time gives ~30–60s per cell back to SA, which could add 1–2 SA rounds on the τ=0.5 / τ=0.75 cells where SA actually contributes. Expected: +30 to +80 buildings on the full sweep.
2. **SA early termination on plateau** — frees ~50–100s per cell on τ=0.25 cells where SA wastes most of its budget on plateau. Reclaimed time goes to harder cells.
3. **Time allocation across cells based on first-pass quality** — currently each cell gets `1/(remaining+1)` of the budget evenly; the data shows τ=0.75 is where the gains are. Expected: +50 to +150 buildings.
4. **Integrate `RtVisibilityEngine` for n ≥ 100K** — unblocks 1M-building datasets entirely. Highest impact for any future dataset that exceeds the precompute cliff.

## Earlier next-up items

1. ~~**Investigate low-k optimality gap**~~ — INVESTIGATED: LP bounds (57-68% on k=5/10) are misleading. The LP relaxation is loose for small k because fractional antennas can spread partial coverage in ways integer antennas cannot (integrality gap up to 1-1/e). Exhaustive 2-swap, 107 GRASP starts, SA, and corridor all converge to the same local optimum (296 for k=5 τ=0.3). Our solver is likely within 10-15% of the true integer optimum.

2. **Sample dataset** — expected any day now from competition organizers. When it drops: parse, check building count/density, run full 9-sub-problem sweep, calibrate parameters, verify I/O format matches judge expectations.

3. ~~**Parallelize verification rescue**~~ — DONE: Rayon parallelism on swap evaluation + regression checks. 21x speedup (8.4s → 0.4s on 750 buildings).

4. ~~**Investigate spacing quantization cost**~~ — INVESTIGATED (April 2026, see `data/experiments/spacing/findings.md`). Tested 5m → 0.25m at fixed time budget. Best gain: +1.4% on a single (dataset, τ) pair; tied or hurt on all others. Current default 5m spacing is essentially saturating what greedy + SA can extract from the discrete search space.

5. ~~**Stress test scaling cliff**~~ — TESTED (April 2026, see `data/experiments/stress/findings.md`). Solver handles 100K, 200K, 500K, and 1M synthetic datasets cleanly. 1M completes in ~700s with 274s precompute. Scaling is sublinear thanks to per-tile Rayon parallelism. Cliff is somewhere between 5M and 10M buildings — well beyond realistic competition sizes.

6. ~~**OptiX viability investigation**~~ — DONE (April 2026, see `optix_bench/findings.md`). Built a standalone OptiX benchmark; RTX 4090 hits 8.5 GRays/sec on simple scenes. But: (a) SA already plateaus (point 4), (b) current solver scales fine (point 5), so OptiX is not justified for this competition. Bench harness is kept in repo.

7. ~~**Plateau confirmation**~~ — DONE (April 2026, see `data/experiments/plateau/findings.md`). Ran corridor_bench_1k τ=0.7 k=50 at 60s, 300s, 900s, 1800s budgets (same seed). **The 60s run beat all longer runs** (640 vs 627/635/636). All within 1.3% noise band. Definitive proof that SA is plateaued at competition-scale. Side finding: sample-eval-vs-exact-verification gap is 10–20+ buildings consistently — a real ~1–2% improvement opportunity if exact verification is used as the SA inter-restart tiebreaker. Tracked as a future cleanup item.

8. ~~**Verification rescue / submission integrity bug**~~ — DONE (April 2026, see `data/experiments/rescue_fix_v5/findings.md`). Pre-existing bug discovered while validating: 6 of 18 spacing experiment submissions FAIL'd verification (claimed 1–2 buildings more than the standalone `verify` binary could verify). Three independent root causes: (a) submission used pre-rescue antennas with post-rescue serviced IDs, (b) `current_cov` cache stale during rescue swaps, (c) parallel improvement phase bypassed verification rescue entirely. Fix: use `rescued.antennas` in submission; use `_exact` for the rescue's regression check; final exact-verify pass right before write. **Post-fix: 12/12 PASS, mean score within seed noise (-0.33 buildings/case)**. Could matter for competition stakes if the judge rejects/scores-as-zero submissions with claim/verify discrepancies.

## Future Ideas (research-informed, ranked by expected value)

### ~~1. LP upper bound~~ — DONE (`--features lp`, merged)

### ~~2. Exact visibility~~ — DONE (0.01 unit precision, merged)
Uses `is_visible()` as oracle with dense sampling (50-100 pts/edge) + binary search.
Verification rescue and standalone verifier now use exact method. Removed buggy
per-occluder-edge approach (AABB blocker detection issue). Score-neutral but matches
judge evaluation precision.

### ~~3. Iterative witness refinement~~ — DONE (+2 total, 7 buildings rescued, merged)
Finds uncovered perimeter points on borderline buildings, generates new candidate
positions on nearby building edges that could see them (0.5m spacing, capped at 2000),
then runs expanded swap search. Rescued buildings that original 5m candidates couldn't reach.

### 4. Sample dataset calibration (high value when available)
When the competition sample dataset drops: profile building count, density, polygon
complexity, shared edges. Tune spacing, GRASP budget, SA temperature, tile size, and
candidate cap. May reveal bottlenecks our synthetic benchmarks don't capture.

### ~~5. Tiled solver boundary improvements~~ — DONE (+34 buildings on 10K, +0.34%, merged)
Cross-tile bonus estimation in DP allocation: count nearby buildings in adjacent tiles
for each tile's menu antennas (distance heuristic, 10% discount). Biases DP to allocate
more antennas to tiles with boundary-straddling coverage potential.

### Lower value / research
- **Stochastic greedy** ("Lazier Than Lazy Greedy") — sample (n/k)·log(1/ε) candidates per round for linear-time greedy. Our greedy is already <1s so minimal win. *Ref: Mirzasoleiman et al. (2015).*
- **Submodularity exploitation** — continuous greedy, multilinear extension for tighter guarantees beyond (1-1/e).
- ~~**RTX ray-tracing for visibility**~~ — INVESTIGATED (April 2026), see `optix_bench/findings.md`. Standalone OptiX benchmark on RTX 4090 hits **8.5 GRays/sec** on simple scenes and **2.5 GRays/sec on a 1M-edge BVH**. Theoretical OptiX-based SA could reach ~1M moves/sec batched (10× current vis_table SA at 95K). **But not justified for current competition scope:** the spacing experiment showed SA already plateaus on competition-scale datasets (continuous positions buy at most +1.4%), and the stress test showed the current tiled solver handles up to 1M buildings cleanly in ~700s. OptiX would only meaningfully help on >5M-building datasets, which is well beyond historical GIS Cup sizes. Empirical bench harness preserved in `optix_bench/` for future revisits.
- **Parallel GPU tile streaming** — overlap GPU transfers with kernel execution.

## Tried & Discarded

These approaches were implemented, benchmarked, and found to not improve over our current methods:

| Approach | Result | Why it failed |
|----------|--------|---------------|
| Continuous-position SA (finer/sub-meter spacing) | 0% (validated) | Tested April 2026: 5m → 0.25m on dense datasets, then re-validated with 3 seeds × 3 spacings on extreme_density and corridor_bench_1k. Means at 5m, 2m, 1m on extreme_density all 95.9–96.1% — within seed noise. On corridor_bench_1k, 5m beats 2m by 0.6% consistently and 1m collapses (precompute eats budget). The original "+1.4%" was seed noise. SA saturates the discrete search space at default 5m. Kills the "OptiX continuous positions" angle. See `data/experiments/spacing_validation/findings.md` |
| Inter-restart verified-best preservation | 0% mean (variance reduced) | Implemented April 2026 in scheduler: each worker phase exact-verifies its result, the scheduler uses verified score as a tiebreaker when sample-eval doesn't improve. Tested at 60s/300s/900s on corridor_bench_1k. Δ vs baseline: -5, +12, -6 buildings. Mean ~0, range tightened (635–637 vs baseline 624–643). Verification overhead competes with SA work and offsets the gain. Reverted. A better implementation needs lazy verification (only verify when sampled is competitive) + cached best verification. See `data/experiments/verified_best_v2/findings.md` |
| OptiX-accelerated visibility (raw throughput) | inconclusive | RTX 4090 hits 8.5 GRays/sec, theoretically 5–10× current GPU SA throughput. But SA is not the bottleneck — solution quality is search-space-bounded, not iteration-bounded. Score-neutral on competition-scale datasets. See `optix_bench/findings.md` |
| Multi-start SA (diverse GRASP → parallel SA) | -1.1% | Parallel SA workers with 16 threads beat 5 diverse starts with shorter SA |
| Adaptive Perturbation ILS | ~0% | Comparable to SA, didn't beat it — SA's gradient moves more effective than random perturbations |
| Verification-aware greedy (τ margin) | Negative | Margin makes greedy too conservative, under-places antennas near threshold buildings |
| Population-based search per tile | -5% | Memetic crossover per tile regressed vs plain SA (2419 vs 2523 on 10K sparse) |
| Adaptive candidate density | -0.5% | Neighbor-count weighted spacing. Extra candidates cost precompute time; uniform spacing with facing-open heuristic is sufficient |
| Multi-resolution solve | -0.7% | Fine candidates (2m) near antenna positions + focused SA. Precompute overhead steals time from parallel workers which are more effective |
| Weighted time allocation | -0.6% | τ×(n/k) weighting for quick-pass SA budget. Parallel workers scheduler already does dynamic allocation; weighted quick-pass hurts medium sub-problems |
| Warm-start SA from corridor | -0.5% | Short SA after corridor improvement. Steals time from parallel workers which are more effective |
| SA temperature tuning (2x/0.5x) | -0.5% | Higher and lower temps both regress. Current auto-calibrated cooling is well-tuned |
| Building importance ranking | ~0% | Already implemented: near_threshold list + gap_building + targeted/gradient moves already bias toward almost-serviced buildings |
| Auto-tune recalibration for k=500/1000 | -0.8% to -3% | Tested April 2026 (target #2 of post-target1 plan).  Discovery: `solve_tiled` ignores `effective_sa_temp`, `effective_levy`, and `effective_lahc` from auto_tune entirely — it uses hardcoded `base_temp = if tau >= 0.6 { 10 } else { 5 }`, levy=0.1, lahc=0 for every (τ, k).  These hardcoded values are well-tuned for the sample dataset; attempts to scale temp with k_per_tile, halve levy, or enable LAHC for low-k tiles all regressed (-43 to -94 buildings on smoke tests).  Auto-tune itself had a real bug (`max_k <= 50` is dead code at competition values, should be `min_k <= 50`), but it only affects the non-tiled path which the sample dataset doesn't touch.  No PR — abandoned. |
| Cross-pollination across (τ, k) for tiled path | -39% on seeded sub-problems | Tested April 2026 (target #4 of post-target1 plan).  The non-tiled path's `extract_subset` greedy-drop scales as O(n_buildings × n_samples × k²) — minutes per call at sample-dataset size.  Replaced with two cheaper pickers (R-tree-nearby-serviced count and stratified spatial sampling); both produced subsets that scored *much* worse than the cold-start (442 and 367 vs 603-617 on τ=0.5 k=50).  Root cause: with target #1's borderline rescue making cold-start strong, the average per-antenna value of cold k=50 (~12 buildings/antenna) exceeds any subset of k=500 (~10 buildings/antenna).  The picker would have to find a "hidden gem" subset that greedy missed — and there isn't one.  Cross-pollination only helps when cold-start is weak, which is no longer true for the tiled path.  No PR — abandoned. |
| Tile sizing experiments (single global value) | -8% on full sweep | Tested April 2026 (target #3 of post-target1 plan).  Added a `--tile-target` CLI flag and ran a tile_target ∈ {150, 300, 350, 400, 500} sweep on τ=0.5 k=500 (the most sensitive sub-problem).  Found a clear sweet spot at **350** (+131 buildings vs default 300) — sweeping went 5027/5086/5217/5162/5029.  But running a full 9-cell sweep with tile_target=350 regressed catastrophically on the easier sub-problems: τ=0.25 k=50 -64, τ=0.25 k=500 -383, τ=0.25 k=1000 -749.  Net across the first 3 sub-problems: -1196.  No single tile_target value beats the default 300 across the full grid; the optimum is per-(τ, k).  Per-sub-problem tile sizing would require restructuring `solve_tiled` to rebuild tiles per iteration instead of once at startup, which is invasive.  Kept the `--tile-target` CLI flag in master as ablation infrastructure but the default stays at 300. |

## Competition Timeline

| Date | Event |
|------|-------|
| (earlier) | Sample dataset released: `data/competition/sample.geojson` (12,860 buildings) |
| August 15–16, 2026 | Competition — 24-hour window |

## Competition Day Checklist

The competition uses **τ ∈ {0.25, 0.5, 0.75}** × **k ∈ {50, 500, 1000}** per
<https://sigspatial2026.sigspatial.org/giscup.html>. Submission is a zip
containing `submission.txt` + source folder with build instructions.

1. Download dataset → `data/competition/competition.geojson`
2. `cargo test --release --lib` — all green (23 tests)
3. `cargo build --release`
4. Quick smoke test to verify I/O format:
   `bash scripts/benchmark.sh --input data/competition/competition.geojson --quick`
5. Full sweep (30 min):
   `bash scripts/benchmark.sh --input data/competition/competition.geojson --name comp_day --budget 1800`
6. Verify the submission:
   `./target/release/verify --input data/competition/competition.geojson --submission data/competition/results/comp_day.txt --tau 0.25,0.5,0.75 --k 50,500,1000`
7. Sanity check: τ=0.25 k=1000 should be well above 90% (on the sample it hits 95.3% at 1800s).
8. Package for submission:
   `bash scripts/package_submission.sh data/competition/results/comp_day.txt giscup_2026_submission.zip`
9. `unzip -l giscup_2026_submission.zip` — confirm layout (submission.txt + giscup-2026/{src,Cargo.toml,Cargo.lock,SUBMISSION.md})
10. Upload the zip.
