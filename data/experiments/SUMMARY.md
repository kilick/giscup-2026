# OptiX investigation — summary for user

You asked: *"i've installed optix for ray tracing. let's see if it can beat our current state of the art."* You then refined: *"dataset size might be massive"* and *"are we losing optimality by using discrete candidates at 5m spacing?"*

This document is the answer.

## TL;DR

**OptiX is impressive on RTX 4090 (8.5 GRays/sec) but not justified for this competition.** Three independent investigations all converged on the same answer: the current solver is not visibility-bottlenecked at any realistic dataset size.

| Track | Question | Verdict |
|---|---|---|
| **Spacing** | Are we losing optimality to 5m gridding? | **No.** Best gain across all tests was +1.4% on a single configuration. Continuous positions buy nothing. |
| **Stress test** | Does the solver fall over on huge datasets? | **No.** 1M buildings runs cleanly in 700s. Cliff is somewhere ≥ 5M. |
| **OptiX bench** | Could OptiX raw throughput beat current SOTA? | **Theoretically yes (5–10×), practically no.** SA is not the bottleneck — solution quality is search-space-bounded, not iteration-bounded. |

## What I built (and what to commit)

| Artifact | Why it's worth keeping |
|---|---|
| `src/bin/gen_dataset_fast.rs` | O(n) grid-based dataset generator. 1M buildings in 1.1s vs minutes-to-hours with the existing rejection sampler. Used for the stress test. |
| `--max-candidates N` CLI flag (`src/main.rs`) | Lets you override the hardcoded 10K candidate cap. Was needed to run finer-spacing experiments without subsampling. Generally useful. |
| `optix_bench/` (cpp + cu + build.bat + findings) | Standalone OptiX 9.1 benchmark, compiles with `cl.exe + nvcc` (no cmake). Future-proof reference if priorities ever shift. |
| `scripts/{spacing_experiment,spacing_validation,stress_test}.sh` | Reproducible experiment harnesses. |
| `data/experiments/{spacing,stress,spacing_validation}/findings.md` | Full per-track writeups with raw numbers. |
| Updates to `PLAN.md` and `SOLUTION.md` | Locks the findings into the canonical project docs so future-you doesn't re-ask the same questions. |

## Detailed answer to "are we losing optimality to 5m spacing"

**No, but the answer is more nuanced than yes/no.** I tested 5m → 0.25m at fixed time budget (45s, seed=42, k=50) on 4 datasets where τ=0.7 had headroom:

| Dataset | n | 5.0m | 2.0m | 1.0m | 0.5m | 0.25m |
|---|---|---|---|---|---|---|
| small_dense | 50 | 100% | 100% | 100% | 100% | 100% |
| medium_dense | 200 | 100% | 100% | 100% | 100% | 100% |
| extreme_density | 300 | 95.3% | **96.7%** | 96.7% | 95.3% | 95.0% |
| large_dense | 500 | 95.2% | 95.2% | 54.8% ⚠ | 0% ⚠ | — |

⚠ = precompute eats SA budget at fine spacing on larger datasets

The single +1.4% datapoint on extreme_density at 2m looked suspicious (could be seed noise), so I ran a multi-seed validation on the same dataset and on corridor_bench_1k. **Result: across seeds 1–3, all spacings on extreme_density average 95.9–96.1% (within seed noise). On the harder corridor_bench_1k (1000 buildings), 5m actually beats 2m by 0.6% consistently and 1m collapses to 32.7% because precompute eats the budget.** The +1.4% was seed noise. Continuous positions would not improve scores.

The reason is interesting: the competition's `is_visible` is binary, and SA already has "slide along edge" moves. Moving an antenna by 1m typically doesn't change which buildings it can see — only marginal cases at edge boundaries. The slide moves already find those boundaries within the discrete set.

## Detailed answer to "dataset size might be massive"

**The current architecture handles 1M buildings cleanly.** I generated synthetic datasets at 200K, 500K, and 1M and ran the full solver:

| n | Per-tile precompute | Total time | Result |
|---|---|---|---|
| 100K | 40–48s | 184–262s | OK |
| 200K | 54s | 361s | OK |
| 500K | 131s | 522s | OK |
| **1M** | **274s** | **700s** | **OK** |

Scaling is sublinear: 10× the data is 6.85× the precompute and 3.8× the total time. The tiled solver's per-tile parallelism via Rayon does the heavy lifting.

Where would the actual cliff be? Linear extrapolation puts it between **5M and 10M buildings** — well beyond historical GIS Cup dataset sizes.

**Important caveat about score quality at scale:** at 1M buildings with k=200, the *physical* maximum coverage is k×coverage_per_antenna ≈ 200 × ~10 ≈ 0.2%. The solver achieved ~0.0–0.2% — at the physical limit. **Score quality at very large datasets is k/n-bounded, not solver-bounded.** OptiX cannot fix this — no algorithm can. If the competition gives us a 1M-building dataset with k=200, every solver will score the same low percentage.

## Detailed answer to "let's see if [OptiX] can beat our current state of the art"

I built a self-contained OptiX 9.1 benchmark (`optix_bench/`). On RTX 4090:

| Buildings | Triangles | GAS build | Rays/sec |
|---|---|---|---|
| 10K | 80K | 2.3 ms | **8.5 G** |
| 100K | 800K | 7.0 ms | 6.3 G |
| 1M | 8M | 64 ms | 2.5 G |

Launch overhead floor: **17–25 μs**. 1M-edge BVH fits in 535 MB.

Translated to SA throughput estimates:
- **Single-move launches** (no batching): ~50K moves/sec (launch-overhead-dominated)
- **64-move batched launches**: ~478K–1M moves/sec depending on dataset size

vs current GPU vis_table SA at ~95K moves/sec, OptiX could be **5–10× faster**.

**So why not integrate it?** Because the spacing experiment showed that *SA is not the bottleneck*. Solution quality plateaus within seconds on competition-scale datasets — a faster SA loop adds zero score. And on huge datasets, score is k/n-bounded, not solver-bounded.

The OptiX benchmark harness is preserved in `optix_bench/` for any future revisit. Build instructions are in `optix_bench/build.bat` — it works without cmake, just nvcc + cl.exe.

## What I'd do with the remaining time on this branch

The remaining open questions that *might* improve competition scores:

1. **Per-tile SA budget clamping at 1s minimum.** On very large datasets, the per-tile SA budget computes to < 1s and gets clamped to 1s, which is barely enough time to do anything meaningful. Maybe a smarter allocation gives more time to imperfect tiles. (Probably score-neutral, since k/n is the real constraint at scale, but worth testing.)

2. **More aggressive verification rescue.** The rescue currently runs at the end. Could it run periodically during SA?

3. **A long-budget run on competition-realistic datasets** (1500-cluster sim with 30-min budget) to see whether we hit a true plateau or whether parallel SA workers keep finding small improvements. The "SA plateaus quickly" finding from spacing experiment was at 60s budget — maybe at 1800s the picture differs.

None of these are the same magnitude as the OptiX/spacing/scaling questions I just answered. They're modest tuning, not architectural rethinks.

I'll leave them as TODO items rather than chase them in this batch unless you tell me to dig in. The PR I'm assembling has the closed-loop investigations, the build artifacts, and the documentation updates.
