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
- [x] 78 tests passing

## Current Performance (March 27 2026)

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

### Scaling (single sub-problem, τ=0.3 k=50, 5-min budget)

| Buildings | Candidates | Precompute | Greedy | Total |
|-----------|-----------|-----------|--------|-------|
| 200 | 2.4K | 0.2s | 0.6s | 17s |
| 500 | 18K | 22s | 0.1s | 5 min |
| 1,000 | 17K | 26s | 0.1s | 5 min |
| 2,000 | 33K | 31s | 0.4s | 5 min |
| 5,000 | ~10K (capped) | 21s | 0.3s | <15 min |
| 10,000 | ~10K (capped) | 106s | 1.3s | 23 min |
| 50,000 | ~10K (capped) | 20s | 0.2s | 5 min |
| 100,000 | ~10K (capped) | 61s | 0.4s | 6 min |

All phases respect `--time-budget` via global deadline. Precompute auto-skipped when estimated time exceeds 30% of budget.

### Key bottleneck

SA dominates runtime but is now 43x faster than pre-precompute (bitset lookups vs geometric queries).
The precomputed visibility table is the main memory cost (~candidates × buildings bits).

### Scaling estimate for competition

Competition dataset size unknown. With precomputed table:
- 500 buildings: ~3-5 min total for 9 sub-problems
- 2000 buildings (est.): ~15 min
- 5000 buildings (est.): ~45 min
- Well within 24h window. `--time-budget` allows using all available time.

## Next Up

1. **Test with sample dataset** (available March 31, 2026)
2. Scale testing — ensure 9 sub-problems complete well within 24h
3. Tune SA parameters based on benchmark results

## Competition Timeline

| Date | Event |
|------|-------|
| March 31, 2026 | Sample dataset released |
| August 15–16, 2026 | Competition — 24-hour window |
