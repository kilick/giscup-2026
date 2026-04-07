# Tried & discarded: inter-restart verification-best preservation

**Hypothesis (from plateau test):** the SA's sample-eval is a noisy proxy for exact verification. Solutions that sample-eval-best may verify lower than alternatives. Tracking exact-verified scores across restarts and picking the verification-best should add ~1–2% on competition-scale datasets.

## Implementation

- Added `verified_best_score: Option<usize>` field to `SubProblemState`
- Added `Scheduler::report_with_verified()` method that accepts an optional verified score and uses it as a tiebreaker when sample-eval doesn't improve
- Worker loop in `main.rs` exact-verifies each phase result (skipped on n ≥ 5000) and passes the result to `report_with_verified`
- Added the same logic to `sa_restart_loop` for the non-default `--sa-restart` paths

V2 fix added: when accepting a verification-better solution, also overwrite `serviced_buildings` with the verified set so the submission file is correct.

## Results

Re-ran corridor_bench_1k τ=0.7 k=50 at three budgets, comparing verified scores (via `cargo run --bin verify`):

| Budget | Baseline (verified) | Verified-best v2 (verified) | Δ |
|---|---|---|---|
| 60s   | **640** | 635 | -5 |
| 300s  | 624 | 636 | **+12** |
| 900s  | **643** | 637 | -6 |

Mean delta: ~0. The fix is **not a clear win**.

It's a wash on the mean. It does reduce variance (range 635–637 vs baseline 624–643), so scores are more *consistent* but not better.

## Why it's not a win

1. **Verification overhead competes with SA work.** The exact-verify call is ~0.5–2 s per worker phase on a 1000-building dataset. Across 4–8 workers running in parallel, this is meaningful CPU contention. SA iteration count drops by 10–30% for the same wall budget.

2. **The "lucky basin" effect cuts both ways.** The 60 s baseline score of 640 was unusually high because the seed=42 run happened to land in a basin where sampled coverage *under*-counted by 17 buildings. Verified-best logic doesn't help when there's no inter-restart comparison happening (the 60 s case had no parallel improvement phase at all). It just inherits the overhead with no benefit.

3. **The 900 s case shows the verified-best logic can wander.** At 900 s the baseline finds verified=643 (extremely lucky); the v2 fix's tighter tracking actually settles on a less-lucky basin verified=637.

## Pre-existing verification rescue mismatch

Side observation while running this experiment: the `verify` binary disagrees with the runtime verification rescue's claimed counts on 2 of 3 v2 runs. Example: runtime says "rescued 3 buildings (635 → 638 verified)", standalone verify says "claimed 638, verified 635".

This is **not introduced by the verified-best fix** — running verify on `data/experiments/spacing_validation/corridor_bench_1k_s5.0_t0.7_seed2.txt` (generated before any of these changes) also shows claimed 629, verified 628 (FAIL).

The verification rescue uses `compute_coverage_from_set_adaptive` with adaptive binary search, while the standalone verify binary may use a slightly different resolution or random seed for the binary search. The 1–3 building discrepancy is on borderline cases very close to τ.

This is a separate bug worth investigating in a future session, but it's pre-existing and orthogonal to the OptiX investigation.

## Decision

**Reverted.** The fix is too risky and doesn't reliably improve the mean score. A better implementation would need:

1. Lazy verification — only verify when sampled is within N% of best (avoid most overhead)
2. Cached verification of best_solution (avoid re-verifying on every comparison)
3. Smarter integration with the existing verification rescue (avoid double work)
4. Multi-seed validation across multiple datasets to confirm a consistent improvement

That's a multi-day project, not appropriate for the remaining session time.

The original PR #37 (spacing/stress/OptiX investigation) stands as-is.
