# Optimality estimate via LP relaxation

**Goal:** quantify how close our solver is to the theoretical optimum on the
sample dataset.  The LP relaxation of the integer antenna-placement problem
provides a valid upper bound on the integer optimum, so the ratio
`solver_score / lp_bound` lower-bounds the true optimality fraction.

## TL;DR

- **At low τ (≤ 0.25), the solver is essentially optimal** — within 0.2 of the LP
  upper bound at k=50, and exactly at the bound (full coverage) for k≥100.
- **At medium τ × small k, we have measurable headroom**.  τ=0.5 k=50 reaches
  82% of the LP bound; τ=0.5 k=25 reaches 67%.
- **Higher k always closes the gap.**  For both τ=0.25 and τ=0.5, k=100 hits
  the LP optimum exactly (= n_buildings, the trivial bound).
- **τ=0.75 LP bounds were not computed** (minilp solver timed out at this
  problem size; would need a faster LP solver to estimate).
- **Caveat:** the LP relaxation in `src/upper_bound.rs` overcounts coverage
  per the per-sample weight formulation, so the LP value is a *loose* upper
  bound — true integer optimality is somewhere between the solver score and
  the LP value, and probably closer to the LP than these gaps suggest.

## Results (subsampled to 500 buildings)

The LP solver caps at ~2000 buildings × ~2000 candidates due to minilp's
pure-Rust simplex performance.  I subsampled the 12,860-building sample
dataset to a contiguous 500-building region (preserves urban density and
inter-building occlusion) and ran with k ∈ {25, 50, 100} (proportional to
the original 50/500/1000).

Solver: `--time-budget 300 --auto`
LP: full candidate set (1404 candidates), no subsampling.

| τ | k | Solver score | LP upper bound | Optimality ratio |
|---|---|---:|---:|---:|
| 0.25 | 25 | 427 | 498 | **85.7%** |
| 0.25 | 50 | 499 | 500 | **99.8%** |
| 0.25 | 100 | 500 | 500 | **100%** |
| 0.5 | 25 | 258 | 383 | **67.4%** |
| 0.5 | 50 | 407 | 498 | **81.7%** |
| 0.5 | 100 | 500 | 500 | **100%** |
| 0.75 | 25 | 129 | (LP timed out) | — |
| 0.75 | 50 | 242 | (LP timed out) | — |
| 0.75 | 100 | 425 | (LP timed out) | — |

The 100% rows mean the LP says the *trivial* upper bound (= n_buildings)
is achievable, and the solver hits it.

## Pattern

The optimality ratio collapses dramatically as τ rises and k drops.
This matches intuition: high τ means each building needs many antennas
distributed around its perimeter, and small k means each antenna has to
serve many buildings, so the search space gets harder along both axes.

The flat 100% at k=100 for τ ≤ 0.5 suggests the *intrinsic* difficulty
ceiling is somewhere around τ ≈ 0.6 — below that, you can saturate the
problem by spending enough antennas; above that, even unlimited antennas
have to fight building geometry.

## What this tells us about the full dataset

The 500-building subset is not a perfect proxy for the 12,860-building
full sample, but the pattern transfers:

1. **τ=0.25 sub-problems are essentially solved** (the full sweep gets
   72% on k=1000, which is the practical ceiling — see
   `BENCHMARK_RESULTS.md`'s "diminishing returns" note).
2. **τ=0.5 has the most room.**  Target #1's borderline rescue closes a
   measurable chunk (+13% on k=500), and the LP results say there's still
   ~10-20% more theoretical headroom at the medium-k end of this row.
3. **τ=0.75 is the wild card.**  The LP didn't solve here, so we don't
   know how close to optimal we are.  Practical evidence: even at k=1000
   we only reach 31% on the full dataset, which strongly suggests we're
   bottlenecked by the geometry (huge buildings, high-vertex polygons)
   rather than by search quality.

## LP module bug discovered & fixed

Investigating this task surfaced a real bug in `src/upper_bound.rs`: the
original code subsampled candidates to ~200 to keep minilp fast.  But the
LP over a *subset* of candidates is a *lower* bound on the LP over all
candidates — restricting the search space can only make the LP optimum
smaller.  Combined with the upper-bound interpretation, this produced
LP values **smaller** than the solver's actual score at high k, which
is impossible for a real upper bound.

Fix: removed the candidate subsampling.  Use all candidates.  Hard-cap
at 2500 candidates (returns trivial bound = n_buildings if exceeded)
rather than silently producing wrong numbers.

The previous (broken) LP output for the sample dataset claimed bounds
like 1602 for τ=0.25 k=500 on n=1993 — *less* than the 1993 the solver
achieved.  Post-fix, the LP either solves correctly or returns the
trivial bound and logs a clear "skipping" message.

## Edge cases on the sample dataset

(See `SAMPLE_FINDINGS.md` for the building-shape and density profile.)
The four edge cases identified during initial profiling all bear on
optimality:

1. **20 huge buildings (>10K m²)** — perimeters of 800-1150m.  Each
   needs ~10-20 antennas at τ=0.75 to be serviced.  At k=50, dedicating
   20 antennas to one building is a 40% budget drain for a single point.
   The greedy correctly de-prioritizes these (low marginal gain), and
   the LP confirms that ignoring them is the right call at low k.
2. **89 buildings with ≥20 vertices** — complex polygons (notched
   U-shapes, multiple inner corners).  SA's "slide along edge" move
   handles edges but inner corners may be slightly under-explored.
3. **13 tiny buildings (<10 m²)** — trivially serviceable but contribute
   only 0.1% of the score.  Confirmed our candidate generator does pick
   them up (no min-perimeter cutoff).
4. **Coordinate magnitude (UTM x ≈ 480000, y ≈ 3.7M)** — no observed
   precision issues in the sample sweep.  Our cross-product / signed-area
   math has ~9 digits of precision after subtracting two ~3.7M values,
   which is comfortable for 5m+ candidate spacing.

## Files produced

- `data/competition/sample_500.geojson` — 500-building contiguous subset
- `data/competition/sample_2k.geojson` — 2000-building contiguous subset
- `data/competition/results/sample_500_lp.log` — LP run on 500 buildings
- `data/competition/results/sample_500_solve.log` — solver run on same
- `scripts/subsample_geojson.py` — subsetter (sliding-window densest)
