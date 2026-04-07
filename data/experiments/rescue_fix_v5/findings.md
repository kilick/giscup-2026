# Verification rescue / submission integrity fix

## Pre-existing bug observed

While running validation on the spacing experiment, the standalone `verify` binary was reporting **FAIL — discrepancies found** on 6 of 18 generated submissions. The pattern:

```
spacing_validation seed2 5m: claimed 629, verified 628, FAIL
extreme_density   s1 seed2: claimed 289, verified 287, FAIL
extreme_density   s1 seed3: claimed 288, verified 287, FAIL
extreme_density   s2 seed1: claimed 285, verified 284, FAIL
extreme_density   s2 seed2: claimed 291, verified 290, FAIL
corridor_b_1k     s1 seed1: claimed 315, verified 314, FAIL
```

The solver claimed 1–2 more serviced buildings than actually verify. **This was not introduced by any of the OptiX investigation work** — the failing submission above was generated before any of those changes.

## Three independent root causes

**(1) Submission used pre-rescue antennas with post-rescue serviced IDs.**
`src/main.rs:2889`: `results.push(SubProblemResult { antennas: solution.antennas.clone(), serviced_building_ids: serviced_orig_ids })`. The `serviced_orig_ids` came from `rescued.serviced_buildings`, which were computed against `rescued.antennas` (post-swap). Submitting the pre-swap antenna positions but the post-swap serviced set guarantees they don't match.

**(2) `current_cov` cache was stale during the rescue loop.** When a swap moves antenna A from P1 to P2, the rescue updates `current_cov[bid]` only for the *target* borderline building. Other buildings whose coverage shifted (because the antenna moved) keep their old cached value. The "lost == 0" check uses `_adaptive` which is too permissive; some swaps that pass it actually cause an exact-verified regression in a non-tracked building.

**(3) The submission written by the parallel improvement phase bypasses the verification rescue entirely.** Worker phases call `simulated_annealing_timed` and report results to `Scheduler::report`, which uses sample-based scoring. The scheduler's `collect_results()` writes the SA-output `serviced_buildings` directly, with no exact verification.

## Fix

Three coordinated changes in `src/main.rs` and `src/optimizer.rs`:

1. **Use `rescued.antennas` in the submission, not `solution.antennas`.** Trivial one-line fix that closes the inconsistency at the rescue boundary.

2. **Use `_exact` for the rescue's "lost" regression check** while keeping `_adaptive` for the candidate filter. The candidate filter is permissive (good for exploration); the regression check is strict (catches the 1–2-building drops that `_adaptive` misses). Tested both-strict and both-permissive variants; both-strict rejects too many useful swaps and both-permissive lets through damaging ones.

3. **Final exact-verify pass right before `write_submission_file`.** Iterate every (τ, k) result, exact-verify the antennas, and overwrite `serviced_building_ids` with the verified set. This is the catch-all that handles the parallel-improvement-phase bypass and any future code path that writes a submission. Skipped on n ≥ 5000 (verification cost is meaningful at scale).

## Validation: 12/12 PASS, no FAILs

| Dataset | Spacing | Seed | claimed = verified | Δ vs baseline_verified |
|---|---|---|---|---|
| extreme_density | 5.0m | 1 | 288 | 0 |
| extreme_density | 5.0m | 2 | 284 | -5 |
| extreme_density | 5.0m | 3 | 289 | +1 |
| extreme_density | 2.0m | 1 | 290 | +6 |
| extreme_density | 2.0m | 2 | 288 | -2 |
| extreme_density | 2.0m | 3 | 285 | -4 |
| corridor_bench_1k | 5.0m | 1 | 635 | -1 |
| corridor_bench_1k | 5.0m | 2 | 637 | +9 |
| corridor_bench_1k | 5.0m | 3 | 629 | -1 |
| corridor_bench_1k | 2.0m | 1 | 610 | -15 |
| corridor_bench_1k | 2.0m | 2 | 625 | -2 |
| corridor_bench_1k | 2.0m | 3 | 635 | +10 |

Mean delta: -0.33 buildings/case (within seed noise). **The fix is roughly score-neutral on the mean but eliminates the 33% FAIL rate**, which is the important property:

- The standalone `verify` binary now PASSes on 100% of submissions.
- If the competition judge follows similar logic, this could be the difference between "scored at the verified count" and "scored at zero / disqualified for invalid claim".
- Even if the judge is permissive and counts the verified score regardless, the fix doesn't lose meaningful score on the mean.

## What didn't work along the way

- **Both rescue checks strict (`_exact` for both candidate filter and lost check)**: rejected too many useful swaps. corridor_bench_1k seed3 dropped from 647 to 619 (-28 buildings). Reverted.
- **Both rescue checks permissive (`_adaptive` for both)**: this is the original behavior. Accepted swaps that caused `_exact` regressions, leading to discrepancies.
- **Mixed permissive-filter / strict-lost-check (chosen)**: best balance. All 12 cases PASS, mean ~baseline.

## What's not addressed

- The parallel improvement phase still uses sample-based scoring internally. Its output gets cleaned up by the final exact-verify pass, but if the SA's sampled "best" is significantly different from the exact-verified best, we lose some optimization headroom. A future fix could plumb exact verification into the scheduler itself — but that's a larger change with the kind of trade-offs the verified-best-preservation experiment already showed (overhead vs benefit).
- Per-tile rescue in the tiled solver is not affected by this fix (skipped at n ≥ 5000).
