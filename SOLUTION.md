# Solution Analysis — GIS Cup 2026

## Problem

Place k antennas on building perimeters in 2D to maximize the number of buildings with ≥τ fraction of perimeter visible (line-of-sight) from at least one antenna. Nine sub-problems: 3 threshold values × 3 antenna counts.

## Architecture

The solver uses two paths depending on dataset size:

### Small datasets (< 5,000 buildings) — Monolithic solver

```
Input (buildings JSON)
  │
  ├─ Parse + normalize (CCW winding, strip closing vertex)
  ├─ Build R-tree (spatial index for visibility queries)
  ├─ Generate candidate antenna positions on building perimeters
  ├─ Precompute visibility table (GPU or CPU, exact is_visible per pair)
  │
  ├─ Breadth-first greedy for ALL τ values (lazy eval + vis_table)
  │   └─ Per (τ, k): GRASP multi-start + backtracking + SA refinement
  │
  ├─ [if --time-budget] Parallel SA improvement:
  │   └─ Workers grab highest-priority sub-problem, run SA restart phases
  │
  ├─ Monotonicity enforcement (k=200 ≥ k=100 ≥ k=50)
  └─ Output submission
```

### Large datasets (≥ 5,000 buildings) — Spatial tile partitioning

```
Input (buildings JSON)
  │
  ├─ Parse + normalize + Build global R-tree
  ├─ Partition buildings into spatial tiles (~300 buildings each)
  │
  ├─ PARALLEL per tile (Rayon):
  │   ├─ Build local R-tree (global buildings for occlusion)
  │   ├─ Generate local candidates
  │   └─ Build local vis_table (fast: ~300 buildings)
  │
  ├─ For each τ value:
  │   ├─ PARALLEL per tile: run greedy with tile's k budget
  │   ├─ Per-tile SA refinement on imperfect tiles (parallel)
  │   ├─ Merge all tile antennas → global solution
  │   └─ Deduplicate near-overlapping antennas
  │
  ├─ Global verification + monotonicity enforcement
  └─ Output submission
```

**Why tiling works:** Visibility is local — an antenna can only see nearby buildings.
A 100K-building dataset splits into ~330 tiles of ~300 buildings each. Each tile gets
its own precomputed visibility table (built in parallel), making the problem tractable.
The per-tile greedy places antennas optimally within each local region, per-tile SA
refines imperfect tiles, and the global merge combines them into a coherent solution.

**Scaling:** 10K in 122-133s, 50K in 154-158s, 100K in 225-253s — all within a 5-minute budget.

## Optimality

### Theoretical bounds

The antenna placement problem is a variant of the maximum k-coverage art gallery problem, which is NP-hard and APX-hard. The greedy algorithm for submodular maximization with cardinality constraint achieves a (1 - 1/e) ≈ 0.632 approximation ratio (Nemhauser, Wolsey & Fisher, 1978). This is the best achievable in polynomial time unless P=NP.

### Our approach

We combine three complementary strategies:

**1. Greedy with hybrid marginal gain** — O(k × C) where C = candidates

The greedy picks the candidate that maximizes a hybrid metric: `(binary_gain, weighted_fractional_gain)`. Binary gain counts buildings newly crossing the τ threshold. Fractional gain measures total coverage improvement weighted by proximity to τ (1x at 0% → 4x at threshold). This handles all τ values:
- For τ=0.3: binary gain dominates, greedy converges in ~5-25 antennas
- For τ=0.7: fractional gain drives placement since no single antenna crosses 70%

Lazy evaluation with a priority queue reduces evaluations from O(k × C) to O(k × log C) in practice (50-500x fewer).

**2. GRASP multi-start** — for k ≤ 25

At low k, every antenna placement is critical. GRASP (Greedy Randomized Adaptive Search Procedure) randomizes the greedy by picking from a Restricted Candidate List (RCL) of near-best candidates (α=0.3, admitting candidates within 30% of best gain). We run 10-20 starts and apply backtracking refinement (try removing and re-placing each antenna) to each.

**3. Simulated annealing** — gradient-guided with Levy flight

SA refines the best solution with a temperature-adaptive mix of intelligent move types:

- **Gradient pull** (20-60%, increases as temp drops): picks a random near-threshold building, computes the centroid of its uncovered perimeter samples, and moves the antenna toward that centroid using a spatial hash grid (`CandidateGrid`) for O(1) nearest-candidate lookup.
- **Levy flight** (variable %): exponential distance distribution scaled by temperature. Hot = explore far, cold = refine locally. `--levy-scale` controls the base scale (default 10% of bbox diagonal).
- **Gap analysis** (5%): targets the building with the largest `τ - coverage` gap.
- **Swap** (5%): exchanges positions of two antennas simultaneously.
- **Targeted** (20%): moves to a random near-threshold building's perimeter.
- **Slide** (10%): repositions on the same building.
- **Chain relocation** (10% of accepted moves): after accepting a move, also relocates the most-overlapping antenna.
- **Large Neighborhood Search** (every 5000 iters): removes all antennas in a local region (2-6), re-places via mini greedy, accepts if improved.

Warm-started from greedy/GRASP. Uses precomputed visibility table for O(1) lookups.

**GPU-accelerated SA** (`--gpu --features cuda`): For datasets with 500+ buildings, the SA delta evaluation (the hot path) runs on GPU. The vis_table is uploaded to GPU memory in CSR format alongside the SA mutable state (vis_count, coverage, serviced). Each iteration: GPU kernel computes per-building deltas in parallel (one thread per building), then reduces to a scalar (binary_delta, frac_delta). On accept, a second GPU kernel updates vis_count/coverage/serviced. CPU state is kept in sync for move selection. This yields ~11x more iterations/sec on 2K buildings (11,000 vs 1,000 iters/sec).

**4. SA restart strategies** — configurable via `--sa-restart`

- `never` (default): single continuous SA run with auto-calibrated cooling rate.
- `adaptive`: perturb/GRASP restarts, switching to reheat after stagnation.
- `reheat`: always restart from global best with fresh temperature.
- `always`: always perturb/GRASP (never reheat).

**5. Parallel / sequential modes**

- Default (`--time-budget` without `--sequential`): parallel SA workers via `Scheduler`, each grabbing the highest-priority sub-problem.
- Sequential (`--sequential` or `--live-viz`): single-threaded SA restart loop per sub-problem, useful for debugging and benchmarking.

### Quality results (synthetic benchmarks, k=5,10,25)

| Dataset | τ=0.3 k=5 | τ=0.3 k=25 | τ=0.5 k=10 | τ=0.7 k=5 | τ=0.7 k=25 |
|---------|-----------|------------|------------|-----------|------------|
| 50 buildings (sparse) | 100% | — | 100% | 70% | 100% |
| 200 buildings (dense) | 63% | 100% | 76% | 21% | 88% |
| 500 buildings (sparse) | 54% | 100% | 68% | 15% | 77% |
| 750 buildings | 41% | 98% | 48% | 9% | 62% |

SA move improvement progression (τ=0.7 k=25, 750 buildings, 5 min):

| Configuration | Score | Change |
|--------------|-------|--------|
| Uniform random (old) | 446 | baseline |
| + Levy flight 0.1 | 454 | +8 |
| + Gradient-guided moves | 460 | +14 |
| + Swap, gap, chain, LNS | 463 | +17 |

The hardest sub-problems are high τ + low k + dense layouts.

## Latency

### Pipeline phases (500 buildings, spacing=5.0, k=5,10,25)

| Phase | Time | Technique |
|-------|------|-----------|
| Parse + R-tree | <0.1s | serde + rstar bulk load |
| Generate candidates | <0.1s | ~10K candidates at spacing=5.0 |
| Precompute visibility table | **~20s** | Exact `is_visible()` per candidate-sample pair, parallel (Rayon) |
| Greedy (all τ) | <30s | Lazy eval, range-limited, tau-aware early termination |
| GRASP + backtracking (per k≤25) | 5-10s | Uses precomputed table, 10-20 randomized starts |
| SA (per sub-problem) | 35-70s | 300K iters with precomputed table O(1) lookups |
| Verification | <1s | Adaptive binary-search coverage per building |
| **Total (9 sub-problems)** | **~3-5 min** | Fixed-iteration mode |

With `--time-budget`, total runtime is exactly the budget. The SA restart loop fills remaining time with progressively diminishing-return restarts.

### Scaling

Large-scale results (6 sub-problems: τ=0.3,0.5,0.7 x k=50,200, 300s budget):

| Dataset | τ=0.3 k=50 | τ=0.3 k=200 | τ=0.5 k=50 | τ=0.5 k=200 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|------------|-----------|------------|-----------|------------|------|
| 10K sparse | 100.0% | 100.0% | 100.0% | 100.0% | 98.5% | 99.9% | 122s |
| 10K dense | 100.0% | 100.0% | 99.8% | 100.0% | 96.4% | 99.5% | 133s |
| 50K sparse | 100.0% | 100.0% | 100.0% | 100.0% | 97.5% | 99.6% | 158s |
| 50K dense | 100.0% | 100.0% | 99.9% | 100.0% | 97.4% | 99.6% | 154s |
| 100K sparse | 100.0% | 100.0% | 99.9% | 100.0% | 96.3% | 98.5% | 253s |
| 100K dense | 100.0% | 100.0% | 99.9% | 100.0% | 96.0% | 98.6% | 225s |

The tiled solver partitions the map into ~300-building spatial tiles, builds per-tile
visibility tables in parallel (Rayon), runs per-tile greedy, then per-tile SA
refinement on imperfect tiles (also parallel). This makes 100K buildings tractable
within a 5-minute budget.

For small datasets (< 5K), the monolithic solver with full precompute + SA refinement
achieves near-optimal results.

### Key optimizations and their impact

| Optimization | Speedup | PR |
|-------------|---------|-----|
| Lazy greedy (priority queue) | 50-500x fewer marginal_gain evals | #14 |
| Tau-aware early termination | 3-10x per marginal_gain call | #16 |
| Range-limited evaluation | 3x on greedy round 1 | #21 |
| Precomputed visibility table | **43x** on SA (45 min → 62s) | #25 |
| Shadow map pre-filter | 2x on precompute (removed in #34 for accuracy) | #30 |
| Skip SA at 100% score | Eliminates unnecessary SA runs | #22 |
| Time-based SA restarts | Anytime algorithm, fills available time | #31 |
| Dynamic scheduler | Prioritizes highest-gap sub-problems | #31 |
| SA regression guard | Verifies both pre-SA and SA solutions, keeps better | #33 |
| Gradient-guided moves | +14 buildings on hardest benchmark | #35+ |
| Levy flight distance | Temperature-adaptive move radius | #35+ |
| Spatial hash grid | O(1) nearest-candidate for gradient | #35+ |
| Swap + gap + chain moves | Structured multi-antenna moves | #35+ |
| Large Neighborhood Search | Destroy-and-repair for escaping local optima | #35+ |
| Lazy greedy with vis_table | Priority queue + O(1) bitset eval, 1000x on 2K | — |
| Adaptive precompute | AABB filter, shadow map, pilot skip, adaptive SPU | — |
| Candidate cap at 10K | Subsample for datasets > 10K buildings | — |
| Global deadline | All phases bail early when time budget exhausted | — |
| Interruptible batched greedy | Deadline checks between 2K-candidate chunks | — |
| GPU visibility precompute | CUDA kernel, 9x faster on 1K buildings (26s→2.9s) | — |
| Consistent SPU | Greedy/SA/vis_table all use same samples_per_unit | #33 |
| Exact vis_table | Removed shadow map false negatives (~40% in dense envs) | #34 |
| Cross-pollination | Greedy-drop subsets from larger-k seed smaller-k | #32 |
| Per-tile SA refinement | SA on imperfect tiles after greedy, parallel via Rayon | — |
| DP antenna allocation | Knapsack DP distributes k optimally across tiles | — |
| Iterative SA loop | Multiple SA rounds on imperfect tiles until deadline | — |
| Adaptive parallel search | Evolutionary parameter tuning across parallel SA runs (+1.6%) | — |
| GPU SA delta evaluation | CUDA parallel delta eval, ~11x iterations/sec on 2K buildings | — |
| Auto-tune (`--auto`) | Dataset-adaptive parameter selection (tiling/SA/LAHC/GRASP) | — |

### Visibility computation

Each `is_visible(antenna, target)` call:
1. R-tree AABB query → ~5-15 candidate occluder buildings
2. Per occluder: test all edges for interior crossing (strict (EPS, 1-EPS) on both t and u)
3. Phase 2: midpoint interior check for self-occlusion on the target building
4. Collinearity guard: skip interior check when sight line lies along a building edge

The precomputed visibility table eliminates these calls during SA and GRASP. Each candidate's visibility is computed once during the precompute phase using exact `is_visible()` for every candidate-sample pair (no shadow map pre-filter — this was removed in #34 because the 1D depth buffer caused ~40% false negatives in dense environments). Results are stored as packed u64 bitsets.

### SA regression guard

SA can regress solution quality due to approximate scoring via sampled coverage versus exact verification. The solver saves the pre-SA solution, then verifies both with exact `compute_coverage_from_set()` after SA completes, keeping whichever scores higher. This is especially important for small k (5-25) where every antenna matters.

## Investigations & dead-ends (April 2026)

These three investigations were closed-loop experiments with empirical results — kept here so that the same questions don't get re-asked later.

### Discrete spacing quantization cost

**Question:** Are we losing optimality by gridding antenna positions at 5m spacing? Would continuous positions (or finer discretization) improve scores?

**Method:** Ran the solver at spacings 5.0, 2.0, 1.0, 0.5, 0.25 across small_dense, medium_dense, extreme_density, large_dense at fixed time budget (45s, seed=42, k=50, τ ∈ {0.5, 0.7}). The hardcoded 10K candidate cap was lifted via a new `--max-candidates` flag for this test.

**Findings (single seed, full data: `data/experiments/spacing/findings.md`):**

| Dataset | n | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|---|
| extreme_density (τ=0.7) | 300 | 95.3% | 96.7% | 96.7% | 95.3% | 95.0% |
| large_dense (τ=0.7) | 500 | 95.2% | 95.2% | 54.8% ⚠ | 0% ⚠ | — |

⚠ = precompute eats SA time, score collapses

The "+1.4% on extreme_density at 2m" result looked suspicious, so I re-ran it with 3 seeds (full data: `data/experiments/spacing_validation/findings.md`):

| Spacing | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| 5.0m | 96.0% | 96.3% | 96.0% | **96.1%** |
| 2.0m | 95.0% | 97.0% | 96.3% | **96.1%** |
| 1.0m | 95.3% | 96.3% | 96.0% | **95.9%** |

The means are within 0.2 percentage points and the differences are smaller than the within-spacing seed-to-seed variance. **The original "+1.4%" was seed noise.** On the harder corridor_bench_1k (1000 buildings), 5m actually *beats* 2m by a consistent 0.6% across all seeds.

**Conclusion:** At fixed time budgets, finer spacing tied or hurt. The current default (3-10m, auto-scaled) is essentially saturating what greedy + SA can extract from this search space.

**Implication:** Continuous-position SA via OptiX (or any other mechanism) would gain at most ~1.4% on dense datasets and 0% on sparse. Not justified.

### Large-dataset stress test

**Question:** Where does the current architecture fall over? At what dataset size does precompute or memory become infeasible?

**Method:** Generated synthetic datasets at 200K, 500K, and 1M buildings using a new fast grid-based generator (`src/bin/gen_dataset_fast.rs`, replaces O(n²) rejection sampling with O(n) cell placement). Ran the solver with `--auto --profile` on each, plus the existing 100K datasets as baselines.

**Findings (full data: `data/experiments/stress/findings.md`):**

| Dataset | n | Precompute | Total | Result |
|---|---|---|---|---|
| sparse_100k | 100K | 40s | 262s | OK |
| sweep_100k_dense | 100K | 48s | 184s | OK |
| stress_200k | 200K | 54s | 361s | OK |
| stress_500k | 500K | 131s | 522s | OK |
| **stress_1m** | **1M** | **274s** | **700s** | **OK** |

Scaling is sublinear: 10× the data is only 6.85× the precompute and 3.8× the total time. Per-tile vis_table is ~0.4 MB regardless of dataset size; total vis_table memory at 1M is ~1.3 GB. Comfortable on a 4090 host.

**Conclusion:** Current solver scales gracefully to 1M buildings. The cliff is somewhere between 5M and 10M, well beyond historical GIS Cup dataset sizes. No emergency rescue needed.

### OptiX viability benchmark

**Question:** Could hardware ray tracing (RTX cores via OptiX) accelerate the SA hot loop enough to either beat current SOTA on competition-scale problems or rescue us at very large scales?

**Method:** Built a self-contained OptiX 9.1 benchmark (`optix_bench/optix_bench.cpp` + `optix_bench.cu`, compiled with nvcc + cl.exe directly, no cmake). Synthetic grid-placed building scene, edges extruded to triangle pairs, BVH built once, N rays traced per launch with anyhit + `TERMINATE_ON_FIRST_HIT` semantics matching "is line of sight blocked".

**Findings (full data: `optix_bench/findings.md`):**

| Buildings | Triangles | GAS build | Rays/sec (large batch) |
|---|---|---|---|
| 10K | 80K | 2.3 ms | **8.5 GRays/sec** |
| 100K | 800K | 7.0 ms | 6.3 GRays/sec |
| 1M | 8M | 64 ms | 2.5 GRays/sec |

Launch overhead floor is **17–25 μs**. GAS memory is comparable to per-tile vis_tables.

Translated to SA throughput: theoretical ~1.0M moves/sec with batched 64-move launches at 100K, ~478K at 1M. **5–10× the current GPU vis_table SA at 95K moves/sec.**

**Conclusion (despite the impressive raw throughput): do not integrate.** Two reasons:

1. **SA is not the bottleneck.** The spacing experiment (above) showed solution quality is search-space-bounded, not iteration-bounded. A 10× faster SA loop would not appreciably improve scores on competition-scale problems because SA already plateaus within seconds.
2. **Current solver scales fine.** The stress test (above) showed 1M is handled cleanly. OptiX's "scaling reach" only kicks in at 5M+ buildings — unrealistic for the competition.

The bench harness in `optix_bench/` is preserved as a calibrated reference for any future revisit.

### Plateau confirmation

**Question:** The spacing experiment showed continuous positions don't help because SA already plateaus. But does SA really plateau, or would more time eventually find improvements?

**Method:** Single dataset (corridor_bench_1k τ=0.7 k=50, seed=42), four time budgets.

| Budget | Verified score |
|---|---|
| **60s** | **640/1000 (64.0%)** |
| 300s | 627/1000 (62.7%) |
| 900s | 635/1000 (63.5%) |
| 1800s | 636/1000 (63.6%) |

**The 60-second run beat the 30-minute run.** All four are within a 13-building (1.3%) noise band. Confirmed: the SA loop is plateaued at competition-scale.

### Side finding: sample-eval vs verification gap (~1–2%)

The plateau test surfaced a separate, real, addressable issue. The SA optimizes against sampled coverage; the final score is exact verification. These two metrics are not perfectly aligned — solutions that sample-eval-best may verify lower than alternatives. The 60s run got "lucky" landing in a basin where sample-eval said 623 but verification said 640 (a 17-building gap). The 300s run wandered away from that basin into one where verification said 624.

**Possible fix (not implemented):** track exact-verification scores across SA restarts and pick the verification-best across all of them, not the sampled-best. Estimated 50 lines of code + careful regression testing. Worth ~1–2% on competition-scale datasets. Future cleanup item — see `data/experiments/plateau/findings.md` "option 4".

## Correctness

### Spec compliance

- **Definition 1** (visibility): Interior crossing only — tangent touches at vertices/edges do not block. Our `segment_crosses_interior` uses strict `t > EPS && t < 1-EPS && u > EPS && u < 1-EPS`.
- **Definition 3** (coverage): Ratio of visible boundary length to total perimeter. Union across all antennas.
- **Definition 5** (placement): All antennas placed on building boundaries via candidate generation.
- **IEEE 754 doubles**: All coordinates maintained at f64 precision throughout.

### Robustness

- CCW winding order enforced on all input polygons (CW → reversed)
- GeoJSON closing vertex stripped to avoid zero-length edges
- Concave polygon handling verified (L-shaped building tests)
- Verification pass re-checks all coverage using adaptive binary-search sampling

### Test coverage

92 tests covering:
- Visibility edge cases (tangent touches, vertex grazes, collinear segments)
- Convex self-occlusion (Phase 2 midpoint check)
- Concave polygon containment, visibility, coverage
- Union coverage (not max-single-antenna)
- Greedy monotonicity and snapshot correctness
- SA warm-start non-regression
- GRASP randomization and fractional gain tiebreaking
- Shadow map blocking and own-building exclusion
- CW→CCW normalization via I/O parsing
