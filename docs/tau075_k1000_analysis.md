# τ=0.75 k=1000 cell analysis (T2)

## Source
`data/competition/results/apr23_1800s.log` — 1800s sweep on competition sample,
pre verify-range-fix (PR #84).

## Summary

**τ=0.75 k=1000 is not plateaued — it is budget-limited AND has diminishing-
returns SA rounds that could exit earlier to free time for other cells.**

| Metric | Value |
|---|---|
| Cell time | 509.8s of 1800s |
| SA rounds | 45 |
| Time/round | ~11.3s |
| Greedy score | 2018 |
| SA final | 4432 |
| Post-rescue | 4696 (+264) |
| Max possible | 12860 |
| Coverage | 34.5% (SA) / 36.5% (rescue) |

## SA round-by-round gain

```
Round 1:  +2229 (2018 → 4247)  ← 84% of all SA gains
Rounds 2-5:    +120 (+71, +20, +20, +9)
Rounds 6-12:   +63 (+16, +10, +5, +2, +5, +1, +2)
Rounds 13-25:  +12 (median +1-2 per round)
Rounds 26-45:  +5 (Δ=+1 in most rounds)
```

**84% of SA improvement is in the first round.** Rounds 14+ produced
~+1-3 each. The plateau_threshold (=5 for τ≥0.6) never triggered because
every round did improve by *at least 1* (the threshold is ">=consecutive
non-improving rounds", not "below threshold delta").

## Per-cell SA gain rates (all cells, apr23_1800s)

| Cell | SA time | Greedy→SA Δ | Rate (bldg/s) |
|---|---|---|---|
| τ=0.25 k=50 | 6s | +5 | 0.78 |
| τ=0.25 k=500 | 81s | +222 | 2.73 |
| τ=0.25 k=1000 | 131s | +298 | 2.27 |
| τ=0.5 k=50 | 14s | +60 | 4.17 |
| τ=0.5 k=500 | 246s | +1093 | 4.44 |
| τ=0.5 k=1000 | 546s | +1874 | 3.43 |
| τ=0.75 k=50 | 27s | +120 | 4.41 |
| τ=0.75 k=500 | **217s** | **+1289** | **5.94** ★ |
| τ=0.75 k=1000 | 510s | +2414 | 4.74 |

**τ=0.75 k=500 has the highest SA gain rate (5.94 bldg/s)** but got less
than half the budget of k=1000. The k^1.0 k-factor in cell_weight gives
k=1000 twice the budget of k=500. This over-allocates to k=1000 where
marginal returns diminish fast, and under-allocates to k=500 where each
SA round still produces +3-5 buildings.

## Interventions ranked by expected impact

### 1. **Tighten plateau criterion to "low-delta" instead of "zero-delta"** (~20 LOC, +30-80 bldgs)

Change plateau_threshold from "consecutive rounds with Δ=0" to
"consecutive rounds with Δ<2". For τ=0.75 k=1000 that would exit
after ~round 25 instead of running to round 45, saving ~200s.
Donate to τ=0.75 k=500 (rate 5.94/s → +30-40 bldgs if given +80s).

### 2. **Bump k=500 weight in k_factor** (~5 LOC, +50-100 bldgs, conditional on rate-data holding)

Current `k_factor = (k / min_k)^1.0` gives (50, 500, 1000) → (1, 10, 20).
Change to sqrt-scaling or cap: (k / min_k)^0.8 → (1, 6.3, 11). k=500
would receive +50% more time, k=1000 -25% less. Risk: k=1000 loses more
than k=500 gains. Need validation.

### 3. **Best-of-N restart for low-rate, saturated cells** (~100 LOC, +20-50 bldgs)

τ=0.25 k=500/k=1000 saturate fast (round 1-5 then trickle). Running
3-5 diverse SA seeds on these cells and picking verification-best could
recover the "basin lottery" SOLUTION.md documented. Restart experiment
showed 56-94 building spread across seeds — we're currently picking one.

### 4. **Architectural: Cross-tile LNS on τ=0.75 cells** (~500 LOC, unknown)

The tiled solver breaks buildings by tile. For τ=0.75, buildings near
tile boundaries may need antennas from two tiles. Current solve-each-tile-
locally misses these. Phase 4 existed for this and was disabled
(0/9 strict wins on sample). Revisit with τ=0.75-specific LNS?

## Recommendation for T3

**Start with intervention #1.** Smallest change, known positive EV,
doesn't require retuning weights. If that lands +30-80 buildings,
queue intervention #2 for follow-up.

Skip #3 and #4 for now — contest prep window is 4 months but these are
multi-day investments with unclear returns.
