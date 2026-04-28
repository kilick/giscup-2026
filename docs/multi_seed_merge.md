# Multi-seed N-way merge — basin-lottery exploit

## Finding

Running the hybrid solver `N` times with different seeds and merging the
results cell-by-cell (per-cell take-max) substantially exceeds any single
hybrid run. On the official sample dataset (n=12,860), 13 hybrid seeds:

| | total | vs single-seed mean | vs best single seed |
|---|---:|---:|---:|
| Per-seed mean | 46,490 | — | −191 |
| Best single seed (1234) | 46,681 | +191 | — |
| **13-way per-cell max** | **46,775** | **+285** | **+94** |

So beyond the +365 already attributed to the hybrid (mono+tiled per-cell
merge), running multiple hybrid seeds and N-way-merging adds another
**+94 over the best single hybrid run** (and **+285 over the per-seed
mean**) — for free, modulo wallclock.

## Why it works

Different seeds get stuck in different local optima. SA's basin lottery
means no single seed is best at all 9 (τ, k) cells. The argmax across
seeds for each cell is a different seed:

| cell | argmax seed |
|---|---|
| τ=0.25 k=50 | 200 |
| τ=0.25 k=500 | 42 |
| τ=0.25 k=1000 | 42 |
| τ=0.5 k=50 | 999 |
| τ=0.5 k=500 | 1234 |
| τ=0.5 k=1000 | 1234 |
| τ=0.75 k=50 | 999 |
| τ=0.75 k=500 | 9999 |
| τ=0.75 k=1000 | 1234 |

The cells partition across 5 different winning seeds. No single seed
dominates more than 3 of the 9 cells.

This is *coarse-grained* path relinking: the candidate "path" is the set
of feasible solutions within each cell, and N-way max picks the best
intermediate. Antenna-level path relinking (walking between two elites
within a cell) is the next step (see PLAN).

## Wallclock cost

Each hybrid run on the sample is ~50 min at `--time-budget=1800`.
N-way merging the results takes <1 second (Python script, just compares
serviced-id counts). So:

| N seeds | wallclock | expected gain over single |
|---:|---:|---|
| 1 | 50 min | baseline (~46,490) |
| 3 | 2.5 hrs | likely ~46,650 (+160) |
| 5 | 4.2 hrs | likely ~46,720 (+230) |
| 13 | 11 hrs | 46,775 (+285) |

Curve flattens past N≈5; the rare elite cells get found in the first few
seeds. For competition day with a fixed total budget B, the question is
whether to spend B on one long hybrid or split into N shorter hybrids.

## Reproducibility

The 13 elite hybrid submissions are at
`data/competition/results/multiseed_hybrid/hybrid_seed*.txt`. To merge:

```bash
py scripts/merge_many.py merged.txt \
   data/competition/results/multiseed_hybrid/hybrid_seed*.txt
```

To regenerate end-to-end:

```bash
bash scripts/multi_seed_merge.sh \
   --input data/competition/sample.geojson \
   --output merged.txt \
   --time-budget 1800 \
   --seeds "42 1234 7 100 999"
```
