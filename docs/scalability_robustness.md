# Scalability robustness — sample-density @ 1800s

## Data

Three sample-density datasets, same τ/k competition grid, 1800s budget.

| Dataset | n | bbox_diag | Solver | Verify | Wall | Score |
|---|---:|---:|---:|---:|---:|---:|
| competition sample | 12,860 | ~6500m | 1878s | ~85s | **40 min** | **3.589** |
| sample_25k synthetic | 25,720 | ~9100m | 1815s | **~2200s** | 67 min | 1.685 |
| sample_50k synthetic | 51,440 | ~12900m | 1883s | ~85s | **33 min** | 0.858 |

## Per-cell coverage (%)

| τ \ k | 50 (12k/25k/50k) | 500 | 1000 |
|---|---|---|---|
| 0.25 | 14.5 / 3.9 / 1.9 | 74.3 / 33.6 / 17.5 | 95.5 / 60.0 / 33.0 |
| 0.50 | 5.1 / 1.5 / 0.7 | 41.8 / 15.6 / 7.4 | 70.5 / 31.4 / 15.4 |
| 0.75 | 1.2 / 0.3 / 0.1 | 19.1 / 7.2 / 2.9 | 36.8 / 15.0 / 6.8 |

Coverage roughly halves per doubling of n (same k), as expected —
score is k/n-bounded once geometry is saturated.

## Discovery: verification-range latency cliff

The 25k run's wall time (67 min) far exceeds both 12k (40 min) and 50k (33
min). Root cause: the verify-range fix in PR #84 uses
`if n < 50_000 { bbox_diag/4 } else { min(bbox_diag/4, 1000) }`.

This creates a cliff:
- n=12860: bbox_diag/4 = 1625m → 85s verify (fine)
- n=25720: bbox_diag/4 = 2275m → **2200s verify** (catastrophic — ~2.6× the area per building query)
- n=51440: `min(..., 1000)` = 1000m → 85s verify (fine)

The 25k case sits in the worst spot: no cap AND large bbox, so verification
does 2.26M antenna queries (500 antennas × 25720 buildings × 2275²/1625²).

## Robustness verdict

Solver produces correct results across all three dataset sizes — no
crashes, no runaway time on the solver path itself (all three completed
their 1800s budget normally). The only issue is verification latency at
the 25k size.

## Action: tighten the verify-range cap

Change `max_verify_range` to `min(bbox_diag/4, 1800m)` for all n:
- n=12860: min(1625, 1800) = 1625m → same 85s verify
- n=25720: min(2275, 1800) = 1800m → should be ~150s (×2 of 12k)
- n=51440: min(3250, 1800) = 1800m → similar, but n≥50K path already caps smaller
- Large bbox (sparse_200k at 40km): min(10000, 1800) = 1800m → bounded

Expected score loss from tightening 2275→1800m at 25k: minimal. Sample-
density buildings are ~40m; the tail of antennas serving buildings at
>1800m distance is small.
