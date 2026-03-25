# Solution Analysis — GIS Cup 2026

## Problem

Place k antennas on building perimeters in 2D to maximize the number of buildings with ≥τ fraction of perimeter visible (line-of-sight) from at least one antenna. Nine sub-problems: 3 threshold values × 3 antenna counts.

## Architecture

```
Input (buildings JSON)
  │
  ├─ Parse + normalize (CCW winding, strip closing vertex)
  ├─ Build R-tree (spatial index for visibility queries)
  ├─ Generate candidate antenna positions on building perimeters
  ├─ Precompute visibility table (exact is_visible for all candidate-sample pairs)
  │
  ├─ Quick pass — for each (τ, k):
  │   ├─ Greedy placement (lazy eval, hybrid marginal gain)
  │   ├─ GRASP multi-start + backtracking (for k ≤ 25)
  │   ├─ Simulated annealing (warm-start, targeted moves)
  │   └─ Verification pass + SA regression guard (keep better of pre-SA / SA)
  │
  ├─ [if --time-budget] Dynamic scheduler:
  │   ├─ Parallel SA workers grab highest-priority sub-problem
  │   ├─ SA restart loop (perturbed best 60% / fresh GRASP 40%)
  │   ├─ Cross-pollination: extract_subset from larger-k → seed smaller-k
  │   ├─ Periodic file writes (every 60s) for crash safety
  │   └─ Repeat until global deadline
  │
  └─ Output submission
```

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

**3. Simulated annealing** — O(iterations × buildings × samples)

SA refines the best solution by randomly repositioning antennas. Three move types:
- 10% slide: reposition on same building's perimeter
- 50% targeted: move to a near-threshold building's perimeter (coverage ∈ [τ-0.2, τ))
- 40% global: move to any candidate position

Warm-started from greedy/GRASP. Uses precomputed visibility table for O(1) lookups instead of geometric queries. 300K iterations base (scaled 3x for τ ≥ 0.6).

**4. SA restart loop** (`sa_restart_loop`) — anytime algorithm

When `--time-budget` is set, SA runs as a restart loop. Each phase runs time-based SA (`simulated_annealing_timed`) until a phase deadline. Between phases, the solver starts from either a perturbed best solution (60% of restarts, removing 20-50% of antennas and re-placing via GRASP) or a fresh GRASP construction (40%). More time = more restarts = better solutions.

**5. Dynamic scheduler** — parallel SA across sub-problems

The `Scheduler` coordinates workers across all 9 sub-problems. After greedy produces baselines, workers repeatedly pick the highest-priority sub-problem (based on score gap × τ difficulty weight × staleness discount) and run one SA restart phase. This ensures compute time goes where it helps most.

### Quality results (synthetic benchmarks, k=5,10,25)

| Dataset | τ=0.3 k=5 | τ=0.3 k=25 | τ=0.5 k=10 | τ=0.7 k=5 | τ=0.7 k=25 |
|---------|-----------|------------|------------|-----------|------------|
| 50 buildings (sparse) | 100% | — | 100% | 70% | 100% |
| 200 buildings (dense) | 63% | 100% | 76% | 21% | 88% |
| 500 buildings (sparse) | 54% | 100% | 68% | 15% | 77% |
| 750 buildings | 41% | 98% | 48% | 9% | 57% |

SA typically doubles the greedy score for τ=0.7. The hardest sub-problems are high τ + low k + dense layouts.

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

| Buildings | Total (9 sub) | Bottleneck |
|-----------|--------------|------------|
| 200 | ~1 min | SA |
| 500 | ~3 min | SA + greedy |
| 750 | ~5 min | Greedy τ=0.3 (57s) |
| 2000 (est.) | ~15 min | Greedy + precompute |
| 5000 (est.) | ~45 min | Greedy + precompute |

Well within the 24-hour competition window for any realistic dataset size.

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
| Consistent SPU | Greedy/SA/vis_table all use same samples_per_unit | #33 |
| Exact vis_table | Removed shadow map false negatives (~40% in dense envs) | #34 |
| Cross-pollination | Greedy-drop subsets from larger-k seed smaller-k | #32 |

### Visibility computation

Each `is_visible(antenna, target)` call:
1. R-tree AABB query → ~5-15 candidate occluder buildings
2. Per occluder: test all edges for interior crossing (strict (EPS, 1-EPS) on both t and u)
3. Phase 2: midpoint interior check for self-occlusion on the target building
4. Collinearity guard: skip interior check when sight line lies along a building edge

The precomputed visibility table eliminates these calls during SA and GRASP. Each candidate's visibility is computed once during the precompute phase using exact `is_visible()` for every candidate-sample pair (no shadow map pre-filter — this was removed in #34 because the 1D depth buffer caused ~40% false negatives in dense environments). Results are stored as packed u64 bitsets.

### SA regression guard

SA can regress solution quality due to approximate scoring via sampled coverage versus exact verification. The solver saves the pre-SA solution, then verifies both with exact `compute_coverage_from_set()` after SA completes, keeping whichever scores higher. This is especially important for small k (5-25) where every antenna matters.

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

70 tests covering:
- Visibility edge cases (tangent touches, vertex grazes, collinear segments)
- Convex self-occlusion (Phase 2 midpoint check)
- Concave polygon containment, visibility, coverage
- Union coverage (not max-single-antenna)
- Greedy monotonicity and snapshot correctness
- SA warm-start non-regression
- GRASP randomization and fractional gain tiebreaking
- Shadow map blocking and own-building exclusion
- CW→CCW normalization via I/O parsing
