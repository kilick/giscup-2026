# GIS Cup 2026 — Plan

## Problem Summary

Place `k` antennas on building perimeters in 2D to maximize the number of
buildings where ≥ τ fraction of their perimeter is visible (line-of-sight)
from at least one antenna. 9 sub-problems: τ ∈ {0.3, 0.5, 0.7} × k ∈ {50, 100, 200}.

## Completed

- [x] Core geometry engine, two-phase visibility, union coverage tracking
- [x] Greedy submodular placement with snapshot reuse across k values
- [x] Simulated annealing with warm-start from greedy
- [x] Adaptive binary-search sampling for coverage accuracy
- [x] JSON/CSV input parsing with ID normalization (#12)
- [x] Collinearity guard fix, verification pass (#12)
- [x] Brute-force optimality checker (#13)
- [x] **Lazy greedy** — priority queue, 50-500x fewer marginal_gain evals (#14)
- [x] **Coarse-then-fine greedy** — configurable `--greedy-spu` for ~4x speedup (#15)
- [x] **Tau-aware early termination** — early success/failure in marginal_gain, 3-10x speedup (#16)
- [x] Deep benchmark script — 100 datasets across 10 configs (#17)
- [x] **Hybrid marginal gain** — fractional gain tiebreaker fixes τ=0.7 scoring 0 (#18)
- [x] **Increased greedy SPU** — default 3.0 reduces verification losses (#19)
- [x] **SA enabled by default** — tau-adaptive iterations/temp, slide moves (#20)
- [x] **Range-limited evaluation** — skip distant buildings in marginal_gain (#21)
- [x] **Skip SA at max score** — don't run SA when greedy already services all buildings (#22)
- [x] **Weighted fractional gain** — bias toward near-threshold buildings for better tau=0.7 (#23)
- [x] **Precomputed visibility table** — bitset-based O(1) lookups, 43x SA speedup (#25)
- [x] **Targeted SA moves** — 50% targeted / 40% global / 10% slide distribution (#27)
- [x] **GRASP multi-start with backtracking** — for low-k sub-problems (#28)
- [x] **GRASP uses precomputed table** — consistent speed for all optimizers (#29)
- [x] **Shadow map pre-filter** — 1D depth buffer, 2x precompute speedup (#30)
- [x] **Time-based SA restarts** — anytime algorithm with restart loop, perturbed/GRASP starts (#31)
- [x] **Dynamic scheduler** — parallel SA workers across sub-problems, priority-based (#31)
- [x] **Cross-pollination** — extract_subset (greedy-drop) seeds smaller-k from larger-k solutions (#32)
- [x] **SA regression fix** — consistent SPU across greedy/SA/vis_table, verification guard keeps better of pre-SA/SA (#33)
- [x] **Exact vis_table** — removed shadow map pre-filter from precompute; direct `is_visible()` for all pairs, eliminates ~40% false negatives in dense envs (#34)
- [x] **Live visualization** — SSE-based browser dashboard for real-time solver state (`--live-viz`) (#35)
- [x] **Levy flight SA moves** — exponential distance distribution, temperature-adaptive scale
- [x] **Gradient-guided SA moves** — pull toward uncovered perimeter of near-threshold buildings
- [x] **Spatial hash grid** — O(1) nearest-candidate lookup for gradient/gap moves
- [x] **Adaptive restart strategy** — `--sa-restart never/adaptive/reheat/always`, `--sa-stagnation`
- [x] **`--sequential` flag** — force sequential SA for benchmarking without `--live-viz` overhead
- [x] **Swap move** — exchange positions of two antennas simultaneously (5%)
- [x] **Gap analysis move** — target building with largest τ-coverage gap (5%)
- [x] **Chain relocation** — after accepting a move, also relocate most-overlapping antenna (10% of accepts)
- [x] **Large Neighborhood Search** — destroy-and-repair local regions every 5000 iters
- [x] **Iterated greedy** — destroy-rebuild with configurable SA refinement (`--iterated-greedy`)
- [x] **Memetic search** — population-based with surgical crossover (`--memetic N`)
- [x] **Lazy greedy with vis_table** — priority queue + O(1) bitset lookups, 1000x faster on 2K buildings
- [x] **Adaptive precompute** — AABB distance, shadow map pre-filter, pilot-based skip, adaptive SPU/range
- [x] **Global deadline** — all phases (greedy, GRASP, backtracking, verification) respect `--time-budget`
- [x] **Large dataset scaling** — candidate cap at 10K, interruptible batched greedy, skip verification for n≥5K
- [x] **Autoresearch framework** — autonomous solver parameter tuning
- [x] **Animate binary** — HTML convergence animation with interactive playback
- [x] **GPU precompute** — CUDA kernel for parallel visibility testing (`--gpu`, `--features cuda`)
- [x] **Spatial tile partitioning** — parallel per-tile solving for 5K+ buildings (100K in 191s)
- [x] **Parallel tile precompute + greedy** — Rayon par_iter across tiles
- [x] **k-monotonicity enforcement** — k=200 ≥ k=100 ≥ k=50 guaranteed
- [x] **Breadth-first greedy** — all τ values get greedy before any get SA
- [x] **Per-tile SA refinement** -- short SA after greedy for imperfect tiles, parallel across tiles
- [x] **DP antenna allocation** — knapsack DP distributes k across tiles optimally
- [x] **Iterative SA loop** — multiple SA rounds on imperfect tiles until deadline
- [x] **Adaptive parallel search** — `--adaptive` flag runs parallel SA with evolutionary parameter tuning (+1.6% on hard sub-problems)
- [x] **Clustered dataset generator** — `--clusters N` with per-cluster street orientation
- [x] **Correctness test suite** — 6 tests: exact verification, k/τ-monotonicity, perimeter placement, vis_table consistency, SA non-regression
- [x] 86 tests passing
- [x] **GPU SA delta evaluation** — CUDA kernels for parallel SA move evaluation; vis_table + SA state on GPU, ~11x faster iterations on 2K buildings (`--gpu`)

## Current Performance (March 29 2026)

### Solution quality

| Dataset | τ=0.3 | τ=0.5 | τ=0.7 k=5 | τ=0.7 k=10 | τ=0.7 k=25 |
|---------|-------|-------|-----------|------------|------------|
| 50 buildings (sparse) | 100% | 100% | 100% | — | — |
| 200 buildings (dense) | 100% | 100% | 88% (SA+GRASP) | 100% | — |
| 500 buildings (sparse) | 100% | 100% | 77% (SA+GRASP) | 100% | 100% |
| 750 buildings | 100% | 100% | 57% (SA+GRASP) | 98% | 62% (SA+LNS) |

- τ=0.3/0.5: greedy alone achieves 100% on all tested datasets; SA is skipped.
- τ=0.7 k=25 on 750 buildings: 463/750 (62%) with gradient+Levy+LNS, up from 446 (59%) with uniform random.
- SA move improvements (5 min, sequential): uniform 446 → +Levy 454 → +gradient 460 → +swap/gap/chain/LNS 463.

### Large-scale results (6 sub-problems: τ=0.3,0.5,0.7 x k=50,200, 300s budget)

| Dataset | τ=0.3 k=50 | τ=0.3 k=200 | τ=0.5 k=50 | τ=0.5 k=200 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|------------|-----------|------------|-----------|------------|------|
| 10K sparse | 100.0% | 100.0% | 100.0% | 100.0% | 98.5% | 99.9% | 122s |
| 10K dense | 100.0% | 100.0% | 99.8% | 100.0% | 96.4% | 99.5% | 133s |
| 50K sparse | 100.0% | 100.0% | 100.0% | 100.0% | 97.5% | 99.6% | 158s |
| 50K dense | 100.0% | 100.0% | 99.9% | 100.0% | 97.4% | 99.6% | 154s |
| 100K sparse | 100.0% | 100.0% | 99.9% | 100.0% | 96.3% | 98.5% | 253s |
| 100K dense | 100.0% | 100.0% | 99.9% | 100.0% | 96.0% | 98.6% | 225s |

Spatial tiling (>=5K buildings): partitions into ~300-building tiles, parallel
precompute + greedy + per-tile SA refinement via Rayon.

### Architecture summary

- **< 5K buildings**: Monolithic solver — full precompute (GPU or CPU), lazy greedy
  with vis_table, GRASP+backtracking, SA with 7 move types (gradient, Levy, swap,
  gap, chain, LNS), parallel SA workers, k-monotonicity enforcement.
- **≥ 5K buildings**: Tiled solver — spatial partition into ~300-building tiles,
  parallel per-tile precompute+greedy+SA via Rayon, global merge+dedup.

### What works well
- <=1K: near-optimal with SA refinement (100% on easy, 99%+ on hard)
- 10K-100K: excellent with tiling + per-tile SA (98.5%+ on τ=0.7 k=200)
- GPU precompute: 9x speedup on 1K buildings
- Global deadline: everything respects --time-budget

### What needs improvement
- Cross-tile boundary optimization (antennas near edges may miss neighboring buildings)
- k=5 performance (inherently limited but could be better)
- Verification losses (1-2 buildings at SPU boundary)
- 100K τ=0.7 k=50: only 96% -- per-tile SA limited by small per-tile k budgets

## Next Up

1. **Sample dataset** (March 31, 2026) — integrate immediately, calibrate parameters
2. **Cross-tile boundary pass** — optimize buildings near tile edges
3. **Competition-day auto-tuning** — profile dataset, auto-select solver configuration

See `FUTURE_IDEAS.md` for complete list of potential improvements.

## Competition Timeline

| Date | Event |
|------|-------|
| March 31, 2026 | Sample dataset released — **2 DAYS** |
| August 15–16, 2026 | Competition — 24-hour window |
