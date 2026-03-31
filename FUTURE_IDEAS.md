# Future Ideas & Potential Improvements

## Completed (March 25-31, 2026)

- ~~Per-tile SA refinement~~ — DONE: iterative SA loop on imperfect tiles, parallel via Rayon
- ~~Smarter antenna budget allocation~~ — DONE: knapsack DP distributes k optimally across tiles
- ~~Adaptive parallel search~~ — DONE: `--adaptive` flag, evolutionary parameter tuning (+1.6%)
- ~~GPU per-tile precompute~~ — DONE: `GpuVisibilityEngine` with init-once pattern, 2.5-2.8x speedup
- ~~GPU SA delta evaluation~~ — DONE: vis_table + SA state on GPU, ~11x faster iterations, +1.4% on 1K dense
- ~~GPU SA in tiled solver~~ — DONE: wired `simulated_annealing_timed_gpu()` into per-tile iterative SA loop; adaptive strategy uses GPU when few tiles remain (sequential ~2.5x per-tile), CPU Rayon parallel when many tiles (16x parallelism wins)
- ~~Correctness test suite~~ — DONE: 6 validation tests (exact verification, monotonicity, etc.)
- ~~Clustered dataset generator~~ — DONE: `--clusters N` with per-cluster street orientation

## Priority 1: Competition-Critical (before Aug 15)

### Cross-tile boundary optimization
Buildings near tile boundaries get suboptimal antenna placement because each tile
optimizes independently. A post-processing pass could:
- Identify buildings near tile edges with low coverage
- Run a targeted SA on a merged region covering 2-4 adjacent tiles
- This is essentially LNS at the tile boundary level

### Adaptive tile sizing
Current tile size targets ~300 buildings. But dense urban cores might need smaller tiles
(more occlusion = shorter visibility range) while sparse suburbs could use larger tiles.
Auto-tune tile_size based on local building density.

### Competition-day auto-tuning
On Aug 15, we get the actual dataset + τ/k values. Add a "profiling first pass" that:
1. Measures parsing time
2. Runs pilot precompute to estimate per-tile cost
3. Auto-selects: monolithic vs tiled, tile size, SPU, spacing
4. Allocates time budget across sub-problems based on difficulty
5. Adjusts SA iterations based on remaining time

### Sample dataset integration (March 31 — TODAY)
The sample dataset drops today. As soon as it's available:
- Parse it, check building count and density
- Run full 9-sub-problem sweep
- Calibrate tile sizes and SPU for the actual data characteristics
- Verify I/O format matches our parser

## Priority 2: Quality Improvements

### Population-based search (memetic algorithm)
We have the infrastructure (`--memetic N`). Currently doesn't beat SA on small datasets
because the initial greedy solution is tightly interlocked. But for tiled solving, each
tile could maintain a small population — the tiles are small enough that the memetic
crossover might actually find improvements.

### Better k=5 performance
With only 5 antennas for 1000+ buildings, every placement is critical. Ideas:
- Run more GRASP starts (currently 10-20, could do 100+)
- Specialized k=5 solver: brute-force top-100 candidates × 5 positions
- Facility location relaxation: solve LP to find optimal regions, then snap to candidates

### Verification-aware greedy
The greedy uses sampled visibility (SPU=3.0) but verification uses exact coverage.
Sometimes greedy claims a building is serviced but verification disagrees (1-2 building
loss). Fix: increase SPU near the τ threshold, or add a small margin (require coverage
≥ τ + 0.01 to count as serviced during greedy).

### Late Acceptance Hill Climbing (LAHC)
Replace SA's temperature-based acceptance with: accept if new score > score L steps ago.
No temperature to tune, automatically adapts exploration/exploitation. Typically
outperforms SA on combinatorial problems. Simple circular buffer implementation.

### Adaptive perturbation ILS
Start with small perturbations (move 1 antenna), escalate if stuck (move 2, 3, 4),
reset after improvement. Addresses the "stuck in local optimum" problem directly.

## Priority 3: GPU Acceleration

### ~~GPU SA delta evaluation~~ — DONE
Implemented in `src/gpu_sa.rs`. Vis_table uploaded to GPU in CSR format, SA state
(vis_count, coverage, serviced) on GPU. Per-building delta computed in parallel,
reduced to scalar. ~11x iterations/sec on 2K buildings. +1.4% score on 1K dense.

### Parallel GPU tile streaming
Overlap tile processing using CUDA streams:
- While tile N's kernel runs, tile N+1's data uploads, tile N-1's results download
- Hides memory transfer latency
- Expected: ~2x throughput over current sequential tile processing

### GPU global quality evaluation
After per-tile greedy, use GPU to evaluate global quality of different DP allocations.
Currently tile-local scores; GPU could compute cross-tile interactions.

### GPU greedy with two-level parallelism
Current GPU greedy kernel launches one thread per candidate — each thread loops over all
buildings (too slow for 100K). Redesign: one thread-block per candidate, threads within
the block cooperatively evaluate different buildings, then reduce to get the candidate's
total gain. This would make GPU greedy viable for 100K+.

### RTX ray-tracing cores (deferred)
OptiX for hardware-accelerated BVH traversal. Our 2D line-line intersection doesn't
map directly to RT cores (designed for 3D ray-triangle). Would need to represent
building edges as thin 3D triangles. Complex integration, uncertain payoff.
Revisit only if GPU SA isn't fast enough.

## Priority 4: Algorithmic Research

### Exact visibility intervals
Currently we sample building perimeters and check visibility per sample. An exact
approach would compute the precise visible arc for each antenna-building pair using
computational geometry (angular sweep). This eliminates sampling error entirely but
is harder to implement and may be slower for SA iterations.

### Integer programming formulation
Formulate as a set cover / maximum coverage IP:
- Binary variable x_i: whether candidate i is placed
- Constraint: sum(x_i) ≤ k
- Objective: maximize serviced buildings
Solve LP relaxation to get upper bounds, use branch-and-bound for small k.
Probably too slow for competition but gives optimal bounds for benchmarking.

### Submodularity exploitation
The coverage function is submodular. There are theoretical results for
submodular maximization with cardinality constraints that guarantee better
approximation ratios than pure greedy (e.g., continuous greedy, multilinear
extension). Research whether any of these are practical for our problem size.

### Corridor Method / Proximity Search
Fix most of the solution and optimize a small "corridor" (subset of 3-5 antennas)
at a time. Cycle through corridors. With k=200, systematically try the most
promising 5-antenna subsets. Guarantees finding improvements if they exist
within the corridor size.

## Infrastructure & Quality of Life

### Automated benchmark suite
Script that runs all benchmark datasets, collects results into a table, compares
against previous best, and flags regressions. Run before every merge to master.

### Live-viz improvements
- Per-tile zoom: click a tile to zoom into it showing only its buildings/antennas
- Tile progress bar: show which tiles are being processed during parallel precompute
- SA convergence per tile: show each tile's optimization trajectory
- Heatmap of tile coverage: color tiles by their average coverage score
- Timeline view: show phases (parse → tile → precompute → greedy → SA → output)

### Deterministic mode
Add `--seed N` for reproducible runs. Currently uses thread_rng() everywhere.
Reproducibility is important for benchmarking and debugging.
Note: adaptive search already uses seeded RNG via `simulated_annealing_timed_seeded`.

### Output format verification
Write a standalone verifier that reads the submission file and independently
recomputes all coverage using exact visibility. Run this before submitting.
