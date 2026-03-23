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
- [x] 60 tests passing

## Current Performance (synthetic benchmarks, March 23 2026)

### Solution quality

| Dataset | τ=0.3 | τ=0.5 | τ=0.7 k=50 | τ=0.7 k=100 | τ=0.7 k=200 |
|---------|-------|-------|------------|-------------|-------------|
| small_sparse (20 bldgs) | 100% | 100% | 100% | — | — |
| medium_moderate (100 bldgs) | 100% | 100% | 100% (SA +8) | 100% | — |
| very_dense (200 bldgs) | 100% | 100% | 100% (SA +100) | 100% (SA +16) | 100% |
| large (500 bldgs) | 100% | 100% | 96.4% (SA +309) | 100% (SA +199) | 100% (SA +18) |

- τ=0.3/0.5: greedy alone achieves 100% on all tested datasets; SA is skipped.
- τ=0.7: greedy gets 35–100% depending on density; SA closes the gap to 96–100%.
- Zero verification losses observed after increasing default SPU to 3.0.

### Runtime (500-building dataset, spacing=5.0, greedy-spu=3.0)

| Phase | Time | Notes |
|-------|------|-------|
| Greedy τ=0.3 | 21s | Range-limited, 3x faster than pre-optimization |
| Greedy τ=0.5 | 7s | Early-terminates at ~43 antennas |
| Greedy τ=0.7 | 4s | Fractional gain keeps it running past binary gain=0 |
| SA τ=0.3/0.5 | skipped | Greedy already at 100% |
| SA τ=0.7 k=50 | ~12 min | 40K iters × 500 bldgs × 10K candidates |
| SA τ=0.7 k=100 | ~10 min | |
| SA τ=0.7 k=200 | ~10 min | |
| **Total** | **~45 min** | SA is 99% of runtime |

### Key bottleneck

SA dominates runtime. Each SA iteration evaluates visibility for one antenna across
all buildings (~500 × ~60 samples = ~30K `is_visible` calls). With 40K iterations
per run and 3 runs for τ=0.7, that is ~3.6 billion visibility checks. Greedy is
now fast (<30s total for all 3 τ values).

### Scaling estimate for competition

Competition dataset size is unknown. Extrapolating from synthetic benchmarks:
- 1000 buildings: greedy ~2-3 min, SA τ=0.7 ~2-3 hours → may need fewer SA iters
- 500 buildings: comfortably within 24h window even with current SA defaults
- SA can be tuned via `--sa-iters` and `--sa-cooling` at competition time

## Remaining Optimizations

- [ ] **Precomputed coverage table** — bitset-based marginal_gain, alternative to range-limited (100-1000x)

## Next Up

1. **Test with sample dataset** (available March 31, 2026)
2. Scale testing — ensure 9 sub-problems complete well within 24h
3. Tune SA parameters based on benchmark results

## Competition Timeline

| Date | Event |
|------|-------|
| March 31, 2026 | Sample dataset released |
| August 15–16, 2026 | Competition — 24-hour window |
