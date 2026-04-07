# Spacing experiment — partial findings (run 1, 45s budget)

**Setup:** seed=42, k=50, time_budget=45s, max_candidates=10M (cap disabled)

## Results (τ=0.7, where there's headroom)

| Dataset | n | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|---|
| small_dense | 50 | 100% | 100% | 100% | 100% | 100% |
| medium_dense | 200 | 100% | 100% | 100% | 100% | 100% |
| extreme_density | 300 | **95.3%** | **96.7%** | 96.7% | 95.3% | 95.0% |
| large_dense | 500 | **95.2%** | 95.2% | 54.8% ⚠ | 0% ⚠ | (skipped) |

⚠ = precompute + greedy ate the time budget, leaving zero time for SA. Score collapsed.

## Candidate counts vs spacing

| Dataset | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|
| small_dense | 732 | 1588 | 2988 | 5784 | 11284 |
| medium_dense | 3448 | 7348 | 13852 | 26868 | 52276 |
| extreme_density | 3984 | 8352 | 15552 | 29804 | 57972 |
| large_dense | 8888 | 18756 | 35424 | (>50K) | — |

## SA iterations completed (τ=0.7, 45s budget)

| Dataset | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|
| medium_dense | 417K | 434K | 390K | 363K | 324K |
| extreme_density | 496K | 479K | 400K | 300K | 198K |
| large_dense | 187K | 135K | **300** | — | — |

## Conclusion (preliminary)

**At fixed time budget, finer spacing does not improve scores** — and on larger datasets it actively harms them by stealing budget from SA. Best result observed across all configurations is **+1.4% on extreme_density at 2m vs 5m**, and even that benefit disappears as dataset size grows.

**This kills the "continuous-position SA via OptiX" angle.** If 0.25m gridding doesn't beat 5m on a 300-building dataset, truly continuous positions won't either. The current discrete candidate set at 5m is essentially saturating what greedy + SA can extract from this search space.

**Caveats** that need a follow-up run before declaring this final:
1. Time budget was too small for large_dense at fine spacings — precompute artifacts dominate. Need a longer-budget run that lets precompute finish.
2. Only τ=0.7 is informative; τ=0.5 hit 100% across the board. Should also test τ=0.5/0.7 on truly hard configurations (very dense + small k).
3. Auto-scaling spacing in `--auto` mode actually picks ≥3m typically, so 5m vs 2m may not be the right comparison. The right question is: does the auto-tuned spacing vs *anything finer* make a difference?

**Action:** run a focused follow-up with longer budget on extreme_density only, and capture whether 2m vs 5m holds up consistently across seeds.
