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
- [x] 58 tests passing

## Remaining Speed Optimizations (from research plan)

- [ ] **Range-limited candidate evaluation** — only check nearby buildings in marginal_gain (5-20x)
- [ ] **Precomputed coverage table** — bitset-based marginal_gain, alternative to range-limited (100-1000x)

## Next Up

1. **Profile with real data** — run benchmarks, measure actual speedup from ideas #1/#3/#5
2. **Test with sample dataset** (available March 31, 2026)
3. Implement range-limited eval or coverage table based on profiling results
4. Scale testing — ensure 9 sub-problems complete well within 24h

## Competition Timeline

| Date | Event |
|------|-------|
| March 31, 2026 | Sample dataset released |
| August 15–16, 2026 | Competition — 24-hour window |
