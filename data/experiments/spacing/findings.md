# Spacing experiment — findings (45s budget, seed=42, k=50)

## Final scores (τ=0.7, where datasets had headroom)

| Dataset | n | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|---|
| small_dense | 50 | 100% | 100% | 100% | 100% | 100% |
| medium_dense | 200 | 100% | 100% | 100% | 100% | 100% |
| extreme_density | 300 | 95.3% | **96.7%** | 96.7% | 95.3% | 95.0% |
| large_dense | 500 | 95.2% | 95.2% | 54.8% ⚠ | 59.0% ⚠ | 0% ⚠ |

⚠ = precompute + greedy ate the time budget, leaving zero/few SA iterations

## Best gain: +1.4% on one (dataset, τ) pair — but it was seed noise

The single datapoint where finer spacing helped was extreme_density at τ=0.7: 5m→95.3%, 2m→96.7% (a +4 building improvement on 300).

**This result did not survive multi-seed validation** — see `data/experiments/spacing_validation/findings.md`. Across seeds 1, 2, 3 with the same 60s budget, 5m and 2m both averaged 96.1% on extreme_density. The +1.4% from seed=42 was an unlucky-good 2m run combined with an unlucky-bad 5m run, both within the seed-noise band.

On all other (dataset, τ) combinations either:
- score is already 100% at 5m, OR
- finer spacing gives the same score, OR
- finer spacing hurts because precompute eats SA time

## SA iterations completed (informative for "did the SA loop converge")

| Dataset | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|
| medium_dense | 417K | 434K | 390K | 363K | 324K |
| extreme_density | 496K | 479K | 400K | 300K | 198K |
| large_dense | 187K | 135K | 300 ⚠ | 0 ⚠ | 0 ⚠ |

Even on extreme_density where the SA loop got 198K iters at 0.25m (plenty of exploration), the finer search space didn't translate to a higher score.

## Conclusion

**The discrete quantization at 5m is not a meaningful source of suboptimality.** Going continuous would buy at most ~1.4% on dense problems and 0% on sparse ones. This kills the "OptiX enables continuous-position SA → bigger gains" angle.

Reasons (interpretation):
1. Greedy + SA already finds antenna positions within the discrete set that nearly saturate what's achievable. The remaining gap is *combinatorial* (which buildings to dedicate antennas to), not *positional* (where exactly on the perimeter).
2. The competition's `is_visible` is binary — moving an antenna 1m typically doesn't change which buildings it can see, only marginal cases at edge boundaries. SA already finds those edge boundaries via "slide" moves.
3. At fixed time budget, more candidates → quadratically larger precompute → less SA time → worse overall.

## Implication for OptiX

OptiX's "continuous positions" feature would buy us roughly **0–1.5% on competition-scale problems**. That alone does not justify the implementation cost.

The remaining OptiX value prop is purely **scaling reach**: enabling solving on datasets where precompute is currently infeasible (200K+ buildings). Track B (stress tests) will calibrate where exactly that cliff is.

## Caveats

- Only τ=0.7 was informative; τ=0.5 hit 100% across all configurations.
- Did not test corridor_bench_1k or skinny corridor geometries where finer spacing might matter for narrow-passage threading.
- Single seed (42). If we want 95% confidence rather than directional, would need 5+ seeds.
- Default `--auto` mode picks 3-10m spacing dynamically; 5m is just a representative.
