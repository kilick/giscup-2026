# Follow-up: GPU + CPU per-cell merge as a hybrid axis

## Finding (partial GPU bake-off, 2 of 3 seeds completed)

GPU and CPU SA paths are *deterministically different* (different RNG
streams, different move-acceptance ordering due to GPU batch=64 vs CPU
sequential). They get stuck in **different basins per cell**, the same
basin-lottery effect we exploited for cross-seed N-way merge — but on
a single seed.

### Per-seed totals (1800s budget, hybrid runner with `--gpu` flag)

| seed | CPU | GPU | Δ (GPU − CPU) | per-cell merge | merge − best |
|---|---:|---:|---:|---:|---:|
| 42 | 46,482 | 46,462 | −20 | 46,608 | **+126** |
| 1234 | 46,515 | 46,582 | +67 | 46,692 | **+110** |
| 7 | (running) | (pending) | — | — | — |

### Cell wins are split

For seed=42, CPU wins 4 cells, GPU wins 5. For seed=1234, CPU wins 3,
GPU wins 6. No single side dominates more than 6 of 9 cells. This is
the same pattern as cross-seed merge: orthogonal diversity.

### Cross-seed-and-engine 4-way merge

Merging `{cpu_seed42, cpu_seed1234, gpu_seed42, gpu_seed1234}`:

| | total |
|---|---:|
| best single (gpu_seed1234) | 46,582 |
| 4-way merge | **46,716** (+134 over best single) |

For comparison, the 13-elite CPU-only N-way merge scored 46,775. The
4-way CPU+GPU (only 2 seeds, both engines) scored 46,716 — within 59
of the 13-seed result, at roughly 2/3 the wallclock if CPU and GPU run
concurrently on the same machine.

## Practical implication

For competition day with a finite wallclock window:

- **3 seeds × CPU only** → ~9 hours wallclock, gain ~+100 over best single
- **2 seeds × {CPU, GPU} concurrent** → ~2 hours wallclock (CPU and GPU run in parallel),
  gain ~+130 over best single

The CPU+GPU merge is **strictly better wallclock-per-gain** than
serial multi-seed if you have a CUDA GPU available.

## Action items

- Wait for 3rd seed (seed=7) to complete the bake-off and confirm the
  pattern holds (seed=42 and seed=1234 are too small a sample).
- If confirmed, ship a `multi_engine_merge.sh` that runs CPU and GPU
  hybrid in parallel and merges the results — drop-in replacement for
  the single-seed hybrid, ~2× wallclock for ~+100-130 buildings.
- Open question: does GPU+CPU merge plus N-way seed merge stack? E.g.,
  3 seeds × 2 engines = 6 hybrid runs, predicted gain over single
  ~+200-250.

## Reproducibility

Bake-off output: `data/competition/results/gpu_bakeoff/hybrid_*_seed*.txt`
Merge command:

```bash
py scripts/merge_many.py merged.txt \
   data/competition/results/gpu_bakeoff/hybrid_cpu_seed*.txt \
   data/competition/results/gpu_bakeoff/hybrid_gpu_seed*.txt
```
