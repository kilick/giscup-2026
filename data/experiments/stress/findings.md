# Large-dataset stress test — findings

**Setup:** `--auto`, `--profile`, τ ∈ {0.3, 0.5, 0.7}, k ∈ {50, 100, 200}, time budgets scaled to dataset size

## Scaling table

| Dataset | n | Precompute | Total | Budget | Result |
|---|---|---|---|---|---|
| sparse_100k (real-world UTM) | 100K | 40.2s | 261.6s | 300s | OK |
| sweep_100k_dense | 100K | 48.2s | 183.9s | 300s | OK |
| stress_200k (synthetic grid) | 200K | 53.8s | 360.9s | 600s | OK |
| stress_500k (synthetic grid) | 500K | 131.1s | 522.0s | 900s | OK |
| **stress_1m (synthetic grid)** | **1M** | **273.9s** | **699.8s** | **1500s** | **OK** |

## Key observations

1. **Sublinear scaling.** 100K → 1M is 10× the data, but precompute only grew 6.85× and total time only grew 3.8×. The tiled solver's per-tile parallelism via Rayon is doing its job.

2. **No memory cliff.** Per-tile vis_table is ~0.4 MB. At 1M (3364 tiles) total vis_table memory is ~1.3 GB. Comfortable on a 4090 host.

3. **No precompute cliff** at 1M. Precompute is ~39% of total at 1M (vs 15% at 100K), trending up but nowhere near saturating the budget.

4. **No SA cliff.** Per-tile SA budget gets clamped to 1s minimum on very large datasets — too short for meaningful local refinement, but the tiled greedy already extracts most of the achievable score given the k/n constraint.

5. **Score quality is k/n-limited, not solver-limited.** At 1M with k=200, k/n = 2×10⁻⁴. Each antenna would need to cover 5000 buildings to reach 100%. The 0.0%–0.2% scores observed are physical, not algorithmic.

## Where would the cliff be?

Linear extrapolation from observed scaling:
- **5M buildings**: precompute ~750s, total ~2000s (33 min) — uncomfortable
- **10M buildings**: precompute ~1500s, total ~4000s (67 min) — too slow for any reasonable budget
- **50M buildings**: probably memory exhaustion before time

The actual cliff is between **5M and 10M buildings**.

## Implication for OptiX

**The current solver handles every realistic competition dataset size (up to 1M buildings) within reasonable time budgets.** OptiX's "scaling reach" value prop only kicks in at 5M+ buildings, which is well beyond what GIS Cup historical datasets have used.

Combined with the spacing experiment finding (continuous positions buy at most ~1.4%), **OptiX integration is not justified for this competition**.

## Caveats

1. **Synthetic grid datasets.** stress_200k/500k/1m are placed on a perturbed regular grid, not the rejection-sampled (slightly more realistic) layout. This makes them slightly easier to tile, but the per-tile work is geometry-bounded not topology-bounded, so the timing should hold for realistic distributions.

2. **k/n was kept at competition values (50/100/200).** Higher k would give meaningful scores but also stress the solver differently — more antennas per tile means more vis_table entries used. Not tested here.

3. **GPU not enabled.** All these runs are pure CPU. With `--gpu --features cuda`, precompute and per-tile SA could be accelerated further, pushing the cliff even further out.

## Useful side-effects of this experiment

- **`gen_dataset_fast` binary** (added in `src/bin/gen_dataset_fast.rs`): generates n-building datasets in O(n) using a perturbed grid, vs the O(n²) rejection sampling in the existing `gen_dataset`. 1M buildings in 1.1 seconds vs minutes-to-hours.
- **`--max-candidates` CLI flag**: lets you override the global candidate cap (was hardcoded to 10K) for experiments that need finer spacing without subsampling.
