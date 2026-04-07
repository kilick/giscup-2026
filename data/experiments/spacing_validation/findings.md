# Spacing finding — multi-seed validation

**Question:** Was the original "+1.4% on extreme_density at 2m vs 5m" finding from the seed=42 spacing experiment a real signal, or just seed noise?

**Method:** 60s budget, k=50, τ=0.7. Three seeds (1, 2, 3) × three spacings (5.0, 2.0, 1.0) × two datasets (extreme_density and corridor_bench_1k).

## Results

### extreme_density (n=300, τ=0.7, k=50)

| Spacing | Seed 1 | Seed 2 | Seed 3 | Mean | Std |
|---|---|---|---|---|---|
| 5.0m | 96.0% | 96.3% | 96.0% | **96.1%** | 0.17 |
| 2.0m | 95.0% | 97.0% | 96.3% | **96.1%** | 1.01 |
| 1.0m | 95.3% | 96.3% | 96.0% | **95.9%** | 0.51 |

Means are within 0.2 percentage points of each other. **The differences across spacings are smaller than the seed-to-seed variation within a single spacing.**

The original "+1.4% on 2m" finding (96.7% vs 95.3% at seed=42) was at the high end of 2m's distribution and the low end of 5m's. It's noise.

### corridor_bench_1k (n=1000, τ=0.7, k=50)

| Spacing | Seed 1 | Seed 2 | Seed 3 | Mean | Std |
|---|---|---|---|---|---|
| 5.0m | 63.6% | 62.9% | 63.0% | **63.2%** | 0.31 |
| 2.0m | 62.5% | 62.7% | 62.5% | **62.6%** | 0.09 |
| 1.0m | 31.5% | 33.0% | 33.7% | **32.7%** ⚠ | 0.92 |

⚠ At 1.0m on corridor_bench_1k (54K candidates), precompute completely eats the SA budget — score collapses by half.

**On this harder dataset, 5m beats 2m by 0.6% across all seeds.** The signal here is consistent and moves the wrong way for finer spacing.

## Conclusion

**The hypothesis "we're losing optimality at 5m" is rejected.**

Evidence:
1. **extreme_density (n=300)**: means at 5m, 2m, 1m are all 95.9–96.1%. Spacing differences are within seed noise (std 0.17–1.01).
2. **corridor_bench_1k (n=1000)**: 5m beats 2m by 0.6% consistently across all seeds, beats 1m by 30.5%. **Finer spacing is strictly worse** on harder problems at fixed time budget.
3. **The original "+1.4% on extreme_density at 2m"** finding from the seed=42 spacing experiment was an unlucky-good 2m run combined with an unlucky-bad 5m run. Within the noise band on three additional seeds.

The reason 5m wins (or ties) at fixed time budget:
- Precompute time scales O(n²) in candidate count (every candidate × every sample)
- Finer spacing → quadratically more candidates → quadratically more precompute → quadratically less SA time
- The discrete 5m search space is already large enough that SA finds local optima saturating the achievable score
- Adding more candidates explores a larger search space but the SA hot loop can't visit more positions in the same wall time

**Practical recommendation:** keep the auto-tuned 3–10m spacing default. The current solver is well-tuned. **No need for OptiX-enabled continuous-position SA.**

## Variance observation

5m has the lowest variance, 2m the highest. Speculation: more candidates → SA wanders to more diverse local optima → higher run-to-run variance, same mean. If you wanted maximum reliability at competition time, **5m is also the best choice for stability**, not just speed.
