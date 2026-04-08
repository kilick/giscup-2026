# Sample dataset — first findings

**Source:** https://sigspatial2026.sigspatial.org/img/GIS-cup-sample-dataset.geojson
**Local copy:** `data/competition/sample.geojson` (committed)

## Critical things you need to know first

### 1. The (τ, k) values are NOT what we'd been targeting

The competition uses **τ ∈ {0.25, 0.5, 0.75}** and **k ∈ {50, 500, 1000}**, not the {0.3, 0.5, 0.7} × {50, 100, 200} we'd been benchmarking against. The k=500 and k=1000 values are 5× larger than our prior assumption.

This invalidates several of our earlier findings:
- The "stress test scaling" investigation assumed competition k = 50/100/200; with k=500/1000 the per-tile work is much higher
- The "k/n is the bottleneck at scale" finding from the 1M stress test is wrong for the competition (because k scales with the dataset)
- Our auto-tune's `min_k <= 25` and `max_k <= 50` thresholds were tuned for old k; with k=1000 the LAHC config never kicks in

CLI defaults updated. Old benchmark scripts (deep_benchmark.sh, run_benchmarks.sh, stress_test.sh) still use the old (τ, k) — they target our synthetic small/medium datasets where the old values are correct. The new `scripts/competition_benchmark.sh` uses the actual competition values.

### 2. The format is GeoJSON, not flat JSON

`FeatureCollection` with `Polygon` features in EPSG:32611 projected coordinates. Our existing parser only handled `[{id, coordinates: [[x,y]...]}]`. Added `parse_geojson()` in `src/io.rs`. `parse_input()` now sniffs the first non-whitespace character.

### 3. There was a significant under-counting bug on the tiled-solver path

On the sample (12860 buildings), τ=0.5 k=50, the tiled solver claimed 379 serviced but exact verification confirmed 552 — under-claiming by 173 buildings (+45%). The fix (committed): final exact-verify pass on every sub-problem before write_submission_file, with a per-building antenna R-tree filter for tractability at competition k values.

## Sample dataset profile

| Property | Value |
|---|---|
| Building count | 12,860 |
| Bounding box | ~4946 × 4264 m (diagonal 6530 m) |
| Density | ~610 buildings/km² (peak ~1800/km² in central core) |
| CRS | EPSG:32611 (UTM Zone 11N — southwestern US) |
| Coordinates | x ≈ 480000, y ≈ 3766000 (precision ≥15 decimal places, well within f64) |

### Building size distribution

| Category | Count | % |
|---|---|---|
| **HUGE** (>10K m²) | **20** | 0.16% |
| Large (1K–10K m²) | 592 | 4.6% |
| Medium (100–1K m²) | 10,541 | **82.0%** |
| Small (10–100 m²) | 1,694 | 13.2% |
| Tiny (<10 m²) | 13 | 0.10% |

p25 / p50 / p75 / p90 / p99 / max widths: 13 / 18 / 23 / 28 / 66 / **412 m**.

### Building shape distribution

| Vertex count (with closing dup) | Buildings | Implied shape |
|---|---|---|
| 5 | 5,946 (46.2%) | rectangle |
| 7 | 3,128 (24.3%) | L-shape |
| 9 | 2,277 (17.7%) | T or U |
| 11 | 852 (6.6%) | more complex notched |
| 13–19 | ~500 | very complex |
| 20–39 | 89 (0.69%) | irregular polygons |

**54% of buildings are non-rectangular.** Our prior synthetic datasets were 100% rectangles.

## Edge cases to be aware of

### Edge case 1: 20 huge buildings (>10K m²)

Building 693 is 411 × 165 m (perimeter ~1150 m). At τ=0.5 you need 575 m of visible perimeter — that's **10–20 antennas placed around a single building**. With k=500 across 12860 buildings, dedicating 20 antennas to one structure is a 4% budget drain for one building of score.

**Implication:** at high τ, the solver should probably sacrifice the few huge buildings rather than chase them. Check whether the greedy heuristic naturally does this (it should — marginal gain per antenna is what drives selection).

### Edge case 2: Long tail of complex polygons (89 with ≥20 vertices)

These are structurally weird (multiple notches, U-shapes-within-U-shapes, etc.). Our visibility pipeline handles concave correctly per the existing tests, but the SA's "slide along edge" move might miss inner-corner positions on these.

### Edge case 3: 13 tiny buildings (<10 m²)

Probably guard houses / utility sheds / boxes. These should be trivial to service (1 antenna sees the whole thing), but worth checking that our candidate generator doesn't skip them due to perimeter < min_threshold.

### Edge case 4: Coordinate magnitude

UTM-projected coords have x ≈ 480000, y ≈ 3766000. Differences are small (10–100 m) but absolute values are large. Our cross-product / signed-area math uses f64 which has ~15 decimal digits of precision. Subtracting two ~3.7M values should preserve ~9 digits — fine for typical building edges, but could be subtly wrong on collinearity checks at the EPS boundary. **No observed issue** but worth noting.

## What I still need to do (in order)

1. ⚠️ Full 9-sub-problem sweep is currently re-running with a tighter R-tree verify range (bbox_diag/4) — first run hung in verification at k=500. Will report final scores once it completes.
2. Estimate optimality: use LP upper bound on a sub-sample (current LP module caps at 2000 buildings, sample is 12860).
3. Potentially tune the auto-tune for the sample's specific characteristics (greedy_spu, sa_temp, levy_scale).
4. Set up the submission packaging (the spec wants a zip with source code folder + INSTRUCTIONS).

## Score progression so far (first run, killed during verification)

| τ \ k | 50 | 500 | 1000 |
|---|---|---|---|
| **0.25** | 1434 (11.2%) | 7826 (60.9%) | 8263 (64.3%) ⚠ |
| **0.5** | 375 (2.9%) | 3914 (30.4%) | 6363 (49.5%) |
| **0.75** | 115 (0.9%) | 1638 (12.7%) | 3251 (25.3%) |

(Sample-eval scores from the tiled solver, before exact-verification pass.)

⚠ τ=0.25 k=1000 only added 5% over k=500 — diminishing returns kick in hard at low τ. The solver also padded 380 antennas as filler (greedy ran out of useful candidates at 620 unique placements). Expected: at τ=0.25, ~64% is the practical ceiling for this dataset.

For comparison, the τ=0.5 k=50 verified post-pass was **552**, vs the 375 sample-claimed: a +47% gap. This is the under-counting bug that the new final exact-verify pass corrects.

Sub-problem timing rough numbers:
- k=50 phases: ~25–45 s each
- k=500 phases: ~80–170 s each
- k=1000 phases: ~150–410 s each
- Final exact-verify: ~3 min per sub-problem at k=500 (with bbox_diag/4 filter)
- Total wall clock for full sweep: ~15 min solve + ~30 min verify ≈ 45 min on this hardware

## Files produced

- `data/competition/sample.geojson` — official sample (committed)
- `data/competition/SAMPLE_FINDINGS.md` — this file
- `data/competition/results/sample_first_run.log` — first sweep log (verification killed mid-run, see first 8 sub-problems)
- `data/competition/results/sample_run2.log` — second sweep with tighter verify range (in progress)
- `scripts/competition_benchmark.sh` — full sweep runner
- `scripts/liveviz_sample.sh` — live-viz launcher
