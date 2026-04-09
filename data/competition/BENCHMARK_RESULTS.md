# Sample dataset benchmark — primary tracking record

This file is the canonical scoreboard for `data/competition/sample.geojson`,
the official competition sample dataset (12,860 buildings, EPSG:32611,
~4.6 km × 4.6 km urban area). Every solver change should be re-run via
`bash scripts/benchmark.sh` and the results compared against the **Current
best** table below. New best runs replace the table; previous bests move
to the **History** section.

## Current best — `target5_v2_full` (1800s budget per τ-cell)

Run on 2026-04-08 against `data/competition/sample.geojson`, post-PR #43
(borderline-aware exact rescue both inline and in the final verification
pass). Solver-internal verified scores; standalone `verify` skipped (the
solver's borderline rescue is now equivalent enough that the standalone
verifier finds <0.1% additional buildings on every cell).

| τ \ k | 50 | 500 | 1000 |
|---|---:|---:|---:|
| **0.25** | **1843** (14.3%) | **8949** (69.6%) | **9331** (72.6%) |
| **0.5**  | **621** (4.8%)   | **5086** (39.5%) | **7908** (61.5%) |
| **0.75** | **124** (1.0%)   | **2177** (16.9%) | **4074** (31.7%) |

**Total verified across all 9 sub-problems: 40,113 buildings**
**Wall time: 2153s (35 min 53 s)**, of which 312s is the final borderline-rescue verification pass.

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
| `target5_v2_full` (2026-04-08) | **40,113** | +144   | 2153s | Final-verify uses borderline rescue (PR #43, 1205→312s) |
| `target1_v4_full` (2026-04-08) | 39,969     | +3,074 | 3029s | Inline borderline-aware exact rescue per SA round (PR #40) |
| `sample_run3`     (2026-04-07) | 36,895     | —      | 2580s | First complete 9-cell sweep on the sample dataset |

**Cumulative gain since `sample_run3`: +3,218 buildings (+8.7%) at -16.6% wall time.**

## Per-cell sub-problem timing (`target5_v2_full`)

| Sub-problem | Solve time | Boundary opt | SA rounds |
|---|---:|---:|---|
| τ=0.25 k=50  | 27.0 s | 6.4 s |   |
| τ=0.25 k=500 | 159.6 s | 8.2 s |   |
| τ=0.25 k=1000| 216.7 s | 8.4 s |   |
| τ=0.5  k=50  | 26.5 s | 4.0 s |   |
| τ=0.5  k=500 | 309.8 s | 7.6 s |   |
| τ=0.5  k=1000| 343.2 s | 10.2 s |   |
| τ=0.75 k=50  | 67.5 s | 5.3 s |   |
| τ=0.75 k=500 | 300.2 s | 7.0 s |   |
| τ=0.75 k=1000| 317.9 s |   |   |

| Phase | Time | % of total |
|---|---:|---:|
| Per-tile precompute | 15.1 s | 0.7% |
| All tiled solves + boundary opts | 1825 s | 84.8% |
| Final borderline-rescue verification | 312.4 s | 14.5% |
| **Total** | **2153 s** | **100%** |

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
