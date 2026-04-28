# GPU + CPU per-cell merge as a hybrid axis

## Finding (3-seed GPU bake-off, complete)

GPU and CPU SA paths are *deterministically different* (different RNG
streams, different move-acceptance ordering due to GPU batch=64 vs CPU
sequential). They get stuck in **different basins per cell**, the same
basin-lottery effect we exploited for cross-seed N-way merge — but on
a single seed.

### Per-seed totals (1800s budget, hybrid runner with `--gpu` flag)

| seed | CPU | GPU | Δ (GPU − CPU) | per-cell merge | merge − best |
|---|---:|---:|---:|---:|---:|
| 7    | 46,382 | 46,507 | +125 | 46,566 | **+59** |
| 42   | 46,482 | 46,462 | −20  | 46,608 | **+126** |
| 1234 | 46,515 | 46,582 | +67  | 46,692 | **+110** |
| **mean** | **46,460** | **46,517** | **+57** | **46,622** | **+98** |

CPU mean 46,460 (std 69), GPU mean 46,517 (std 61). GPU mean is +57
above CPU mean, but per-seed variance is wide enough that on any single
seed CPU may win (seed=42 here, CPU +20).

### Cell wins by τ (across 3 seeds)

| cell | CPU wins | GPU wins | ties |
|---|---:|---:|---:|
| τ=0.25 k=50    | 0 | 2 | 1 |
| τ=0.25 k=500   | 0 | 3 | 0 |
| τ=0.25 k=1000  | 0 | 3 | 0 |
| τ=0.5 k=50     | 1 | 1 | 1 |
| τ=0.5 k=500    | 1 | 2 | 0 |
| τ=0.5 k=1000   | 3 | 0 | 0 |
| τ=0.75 k=50    | 2 | 1 | 0 |
| τ=0.75 k=500   | 3 | 0 | 0 |
| τ=0.75 k=1000  | 0 | 3 | 0 |

Striking τ-dependent split:
- **GPU dominates τ=0.25** (8 of 9 with 1 tie)
- **CPU dominates τ=0.5 k=1000 and τ=0.75 k=500** (6 of 6)

This is real signal, not noise. Likely explanation: GPU's batch=64
move-evaluation does many simultaneous proposals, which suits low-τ
("any visibility good enough") fast-saturating cells. CPU's sequential
deeper SA suits high-τ cells where each move must be evaluated more
carefully against threshold-borderline buildings.

### Cross-seed-and-engine 6-way merge

Merging all 6 outputs (3 seeds × 2 engines):

| | total |
|---|---:|
| best single (gpu_seed1234) | 46,582 |
| **6-way merge** | **46,733** (**+151** over best single) |

For comparison, the 13-elite CPU-only N-way merge scored 46,775. The
6-way CPU+GPU (3 seeds × 2 engines) scored 46,733 — within 42 of the
13-seed result, at <1/2 the wallclock if CPU and GPU run concurrently.

## Practical implication

For competition day with a finite wallclock window:

| budget | strategy | expected score |
|---|---|---:|
| ~1 hr | 1 seed × {CPU, GPU} concurrent | ~46,610 (+98) |
| ~2 hr | 2 seeds × {CPU, GPU} concurrent | ~46,716 (+134) |
| ~3 hr | 3 seeds × {CPU, GPU} concurrent | ~46,733 (+151) |
| ~9 hr | 13 seeds × CPU only (serial) | 46,775 (+193) |

The CPU+GPU merge is **strictly better wallclock-per-gain** than serial
multi-seed if a CUDA GPU is available.

## Shipped

- `scripts/multi_engine_merge.sh` — runs CPU and GPU hybrid_run.sh
  concurrently then per-cell merges via merge_many.py
- `scripts/multi_seed_merge.sh` — N-seed serial multi-seed merge

These compose: a multi-seed multi-engine run is just calling
multi_engine_merge.sh in a loop with different seeds and merging the
outputs.

## Reproducibility

Bake-off output: `data/competition/results/gpu_bakeoff/hybrid_*_seed*.txt`

```bash
# 6-way merge (3 seeds × 2 engines)
py scripts/merge_many.py merged.txt \
   data/competition/results/gpu_bakeoff/hybrid_*_seed*.txt

# Single-seed CPU+GPU concurrent + merge
bash scripts/multi_engine_merge.sh \
   --input data/competition/sample.geojson \
   --output merged.txt \
   --time-budget 1800 \
   --seed 42
```
