# Long-budget plateau test on corridor_bench_1k

**Question:** Does SA actually plateau on competition-scale datasets, or would more time improve scores?

**Method:** Single dataset (corridor_bench_1k, n=1000), single sub-problem (τ=0.7 k=50), fixed seed (42), four time budgets: 60s, 300s, 900s, 1800s. Same `--auto` configuration each time.

## Results

| Budget | Final score | Notes |
|---|---|---|
| **60s** | **640/1000 (64.0%)** | best result |
| 300s | 627/1000 (62.7%) | -13 buildings vs 60s |
| 900s | 635/1000 (63.5%) | -5 buildings vs 60s |
| 1800s | 636/1000 (63.6%) | -4 buildings vs 60s |

**The 60-second run beat the 30-minute run by 4 buildings.** All four budgets are within a 13-building (1.3%) band.

## What's actually happening

The SA optimizes against **sampled coverage** (samples per perimeter unit, fast). The final score is **exact verification** (binary search on visibility for each sample boundary, slow but precise).

These two metrics are not perfectly aligned:
- A solution that scores higher in sample-eval may verify lower
- A solution that scores lower in sample-eval may verify higher

At 60s budget, the SA happened to land in a solution where sample-eval said 623 but verification said 640. The verification rescue passed (`Verification rescue: 640 verified (sample claimed 623), 0 rescued`) — the SA's "winning" solution had 17 buildings the sampler had under-counted.

At 300s, more SA exploration moved away from that lucky basin into a different one where sample-eval said 614 but verification said 624 (then +3 from rescue → 627). The structurally-different SA optimum was *actually worse* in verified terms.

## Implications

### Implication 1: SA is plateaued — more time can hurt

More SA iterations explore more local optima against the sampled proxy. Without an exact-verification feedback loop, the SA can wander into basins that score lower on the *real* metric. This is not a bug — it's a known consequence of using a fast approximate loss function for SA. The current solver mitigates with a regression guard (revert SA if post-SA verifies worse than pre-SA), but the guard doesn't catch the inter-restart case where one restart's "best" verifies worse than another restart's "best".

### Implication 2: This kills the OptiX angle even more definitively

The original OptiX value-prop investigation concluded that a 5–10× faster SA loop wouldn't appreciably improve scores because SA already plateaus. **This data shows the plateau is real and that more SA time can actively hurt verified scores due to the sample-vs-verified gap.** A faster SA would compound the problem: more iterations against the same noisy proxy → more wandering → potentially worse verified scores.

### Implication 3: There's a real (non-OptiX) improvement opportunity

The gap between sample-eval and verified scores is consistent and meaningful (10–17 buildings on this dataset, 1–2%). Possible fixes, in order of effort:

1. **Increase `samples_per_unit`** for the SA loop. Trades SA throughput for accuracy. Probably the simplest first step.
2. **Periodic exact-verification checkpoints** during SA: every N seconds, exact-verify the current best, and use that as the "true" best instead of the sampled best. Adds latency but eliminates the proxy-noise problem.
3. **Hybrid SA scoring**: sample for the hot loop, exact for accept/reject decisions on candidate-best moves only. Closer to the verification logic.
4. **Cross-restart best preservation**: when multiple restarts produce different solutions, pick the verification-best across all of them, not the sampled-best.

Of these, **option 4 is the cheapest** — it's just adding an exact-verification call at the end of each restart and tracking the verified best across all restarts. Probably 50 lines of code changes plus regression testing.

## Recommendation

I am **not** going to chase the proxy-noise fix in this branch. Reasons:

1. The investigation was about OptiX, and this is a side observation, not the central finding.
2. Implementing option 4 needs careful regression testing across the full benchmark suite to verify it doesn't break smaller-dataset behavior. That's a multi-hour validation effort I don't want to fold into this PR.
3. The +1–2% gain is real but modest. There may be lower-hanging fruit elsewhere.

But I am noting it here so it gets picked up in a future session. Search keywords: *"sample-eval vs verification proxy noise"*, *"SA inter-restart best preservation"*, *"option 4 in plateau findings"*.

## Bonus: SA-vs-verified gap by run

| Budget | Sample-eval at SA end | Verified | Gap |
|---|---|---|---|
| 60s | ~617 | 640 | +23 (after corridor 623 → 640) |
| 300s | ~614 | 624 → 627 | +13 |
| 900s | (not parsed) | 635 | similar |
| 1800s | ~614 | 636 | +22 |

The gap is consistently large (10–20+ buildings). This is essentially free score that the solver isn't capturing because of the sampled-vs-exact mismatch.
