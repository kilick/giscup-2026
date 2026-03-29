# Future Ideas & Potential Improvements

## Priority 1: Competition-Critical (before Aug 15)

### Per-tile SA refinement
Currently tiles only run greedy — no SA refinement per tile. Adding short SA per tile
(using the tile's vis_table) would improve τ=0.7 scores on large datasets. The
infrastructure is all there — just need to call simulated_annealing_timed per tile
after greedy, with a time budget proportional to the tile's unserviced building count.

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

### Sample dataset integration (March 31)
The sample dataset drops in 2 days. As soon as it's available:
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

### Smarter antenna budget allocation across tiles
Currently proportional to building count. Better: allocate more antennas to tiles with
harder-to-cover buildings (dense, high occlusion). Could do a two-pass approach:
1. First pass: give each tile proportional budget, run greedy
2. Second pass: identify tiles with lowest coverage, reallocate from tiles at 100%

## Priority 3: GPU Acceleration

### GPU greedy with two-level parallelism
Current GPU greedy kernel launches one thread per candidate — each thread loops over all
buildings (too slow for 100K). Redesign: one thread-block per candidate, threads within
the block cooperatively evaluate different buildings, then reduce to get the candidate's
total gain. This would make GPU greedy viable for 100K+.

### GPU SA move evaluation
Keep SA state on GPU (visible_count, coverage arrays). Each iteration:
1. CPU picks move (sa_pick_move)
2. GPU computes delta (one kernel launch per iteration)
3. CPU accepts/rejects
4. If accepted: GPU updates state
Best for n ≥ 10K where per-iteration work amortizes launch overhead.

### GPU per-tile precompute
Run all tile precomputes on GPU in parallel. Each tile is small (~300 buildings) so
each fits easily in VRAM. Could process 16+ tiles per GPU batch.

### RTX ray-tracing cores
The visibility check is essentially "does this ray hit any building?" — exactly what
RT cores are designed for. OptiX could potentially give 10-100x speedup on visibility
by using hardware-accelerated BVH traversal. Complex to implement but massive potential.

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

### Output format verification
Write a standalone verifier that reads the submission file and independently
recomputes all coverage using exact visibility. Run this before submitting.
