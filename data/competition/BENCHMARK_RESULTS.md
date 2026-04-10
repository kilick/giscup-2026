# Sample dataset benchmark — primary tracking record

This file is the canonical scoreboard for `data/competition/sample.geojson`,
the official competition sample dataset (12,860 buildings, EPSG:32611,
~4.6 km × 4.6 km urban area). Every solver change should be re-run via
`bash scripts/benchmark.sh` and the results compared against the **Current
best** table below. New best runs replace the table; previous bests move
to the **History** section.

## Current best — `post_autoresearch` (1800s budget per τ-cell)

Run on 2026-04-10 against `data/competition/sample.geojson`, post-PR #54
(autoresearch: greedy menu depth 20->50, tile_spacing 8.0->5.0).
Solver-internal verified scores via the borderline-aware rescue.

| τ \ k | 50 | 500 | 1000 |
|---|---:|---:|---:|
| **0.25** | **1830** (14.2%) | **8897** (69.2%) | **11549** (89.8%) |
| **0.5**  | **599** (4.7%)   | **5010** (38.9%) | **8425** (65.5%) |
| **0.75** | **128** (1.0%)   | **2206** (17.2%) | **4248** (33.0%) |

**Total verified across all 9 sub-problems: 42,892 buildings (+2,668 vs prior, +6.6%)**
**Wall time: ~1,746 s (29 min 6 s)**

The biggest gain is on τ=0.25 k=1000 (+2,237) — denser candidate spacing
(5.0m vs 8.0m) and deeper greedy menus (50 vs 20) dramatically improved
the DP allocation for high-k cells. τ=0.5 k=1000 also gained +515.

## How to reproduce

```bash
bash scripts/benchmark.sh                                  # 30 min full sweep
bash scripts/benchmark.sh --quick                          # 60s smoke test
bash scripts/benchmark.sh --name v3 --taus 0.5 --ks 50     # focused single-cell run
```

Outputs go to `data/competition/results/<name>.{txt,log,_verify.txt,_summary.tsv}`.
Use `--name <label>` to differentiate runs so they don't overwrite each other.

## History — improvement deltas

| Run (date) | Total verified | Δ vs prev | Wall | Notable change |
|---|---:|---:|---:|---|
| `post_autoresearch` (2026-04-10) | **42,892** | +2,668 | ~1746s | Greedy menu depth 50 + tile spacing 5.0 (PR #54) |
| `realloc`         (2026-04-09) | 40,224     | +111   | 2116s | τ-weighted per-cell time allocation (PR #51) |
| `plateau`         (2026-04-09) | 40,113     | +307   | 2089s | SA plateau early-termination (PR #50, ties prior baseline) |
| `skip_phase4`     (2026-04-09) | 39,806     | -307   | 2093s | Disable Phase 4 by default (PR #49) |
| `phase4_obs`      (2026-04-08) | 39,806     | -307   | 2153s | Phase 4 measurement-mismatch fix + observability (PR #47) |
| `target5_v2_full` (2026-04-08) | 40,113     | +144   | 2153s | Final-verify uses borderline rescue (PR #43, 1205→312s) |
| `target1_v4_full` (2026-04-08) | 39,969     | +3,074 | 3029s | Inline borderline-aware exact rescue per SA round (PR #40) |
| `sample_run3`     (2026-04-07) | 36,895     | —      | 2580s | First complete 9-cell sweep on the sample dataset |

**Cumulative gain since `sample_run3`: +5,997 buildings (+16.3%) at -32.3% wall time.**

## Per-cell sub-problem timing (`realloc`)

| Sub-problem | Solve time | SA rounds | Notes |
|---|---:|---:|---|
| τ=0.25 k=50  |   8.6 s | 0 | budget=99s, SA found 0 improvements in round 1 → bailed early |
| τ=0.25 k=500 | 177.5 s | 3 | weight=0.5; SA gain over greedy +52 |
| τ=0.25 k=1000| 141.1 s | 2 | weight=0.5 |
| τ=0.5  k=50  |  33.8 s | 2 |   |
| τ=0.5  k=500 | 297.8 s | 5 | sweet spot |
| τ=0.5  k=1000| 326.0 s | 3 |   |
| τ=0.75 k=50  |  56.9 s | 3 | weight=1.5 |
| τ=0.75 k=500 | 329.1 s | 9 | weight=1.5; biggest gain bucket |
| τ=0.75 k=1000| 439.6 s | 6 | weight=1.5; biggest absolute gain (+213 since 2026-04-08) |

Phase 4 boundary optimization is **disabled by default** as of PR #49
(0/9 strict wins, 1/9 ties, 8/9 losses on the WS2 sweep), so there is
no separate "boundary opt" line in this run.

## Patterns & observations

### 1. Diminishing returns at low τ
τ=0.25 k=500 → 69.6%, k=1000 → 72.6%: only **+3.0%** for 2× the antennas.
Roughly 27% of buildings are structurally hard — even at k/n = 7.8% we
can't reach them. The solver pads τ=0.25 k=1000 from ~620 unique
greedy placements with filler antennas; this is correct (the solution
saturates well before k=1000) but means the LP optimality table at τ=0.25
shows the trivial bound (= n) is achievable.

### 2. τ=0.5 is the most rewarding cell for further work
τ=0.5 k=1000 → 61.5%, vs τ=0.25 k=1000 → 72.6%: doubling τ costs ~11%.
The k=1000 budget is well-matched to this difficulty level. Per
`OPTIMALITY_ESTIMATE.md`, the LP gap on the 500-building subset is
~10–20% at the medium-k end of this row.

### 3. τ=0.75 is brutally hard
τ=0.75 k=50 → 1.0% (124/12860). Even at k=1000 we only reach 31.7%.
LP bounds were not computable at this problem size, but the ceiling is
clearly geometric — large buildings with high-vertex polygons need many
antennas distributed around the perimeter to hit τ=0.75. Practical evidence:
the per-tile SA spends most of its time on these cells without much score
movement.

### 4. The borderline-aware rescue is load-bearing
Compared to `sample_run3`, the inline rescue per SA round (`target1_v4`)
contributed nearly all of the +2,864 building gain. The verify-pass
speedup in `target5_v2` re-used the same machinery to drop the final
verification from 19 min → 5 min without losing accuracy. Without these,
we'd be claiming ~14% lower scores than we're achieving, and a third of
wall time would be exact-verification overhead.

## Files

- `data/competition/sample.geojson` — official sample dataset (12,860 buildings)
- `data/competition/results/<name>.txt` — submission file
- `data/competition/results/<name>.log` — solver log (huge — `RUST_LOG=info`)
- `data/competition/results/<name>_verify.txt` — standalone verify output (when run)
- `data/competition/results/<name>_summary.tsv` — parsed per-(τ, k) scores
- `data/competition/SAMPLE_FINDINGS.md` — building-shape and density profile
- `data/competition/OPTIMALITY_ESTIMATE.md` — LP bound on the 500-building subset
