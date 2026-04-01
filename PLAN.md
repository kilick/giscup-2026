# GIS Cup 2026 — Plan

## Problem Summary

Place `k` antennas on building perimeters in 2D to maximize the number of
buildings where ≥ τ fraction of their perimeter is visible (line-of-sight)
from at least one antenna. 9 sub-problems: τ ∈ {0.3, 0.5, 0.7} × k ∈ {50, 100, 200}.

## Completed

### Core solver
- [x] Core geometry engine, two-phase visibility, union coverage tracking
- [x] Greedy submodular placement with snapshot reuse across k values
- [x] Lazy greedy with vis_table — priority queue + O(1) bitset lookups (1000x on 2K buildings)
- [x] GRASP multi-start with backtracking for low-k sub-problems
- [x] Precomputed visibility table — exact `is_visible` per candidate-sample pair

### SA refinement
- [x] Simulated annealing with 7 move types (gradient, Levy, swap, gap, chain, targeted, slide)
- [x] Large Neighborhood Search — destroy-and-repair local regions every 5000 iters
- [x] Adaptive restart strategy — `--sa-restart never/adaptive/reheat/always`
- [x] Adaptive parallel search — `--adaptive` flag, evolutionary parameter tuning (+1.6%)
- [x] Corridor method — fix most antennas, re-optimize 3-5 at a time (+3.5% over SA on 1K dense τ=0.7 k=50)

### Scaling (tiled solver)
- [x] Spatial tile partitioning — parallel per-tile solving for 5K+ buildings
- [x] DP antenna allocation — knapsack DP distributes k optimally across tiles
- [x] Iterative SA loop — multiple SA rounds on imperfect tiles until deadline
- [x] Parallel tile precompute + greedy via Rayon
- [x] Breadth-first greedy — all τ values get greedy before any get SA
- [x] k-monotonicity enforcement — k=200 ≥ k=100 ≥ k=50 guaranteed
- [x] Global deadline — all phases respect `--time-budget`
- [x] Candidate cap at 10K, interruptible batched greedy for huge datasets

### GPU acceleration (`--gpu --features cuda`)
- [x] GPU visibility precompute — CUDA kernel, 9x faster on 1K buildings
- [x] GPU per-tile precompute — `GpuVisibilityEngine` init-once, 2.5x on tiled path
- [x] GPU SA delta evaluation — vis_table + SA state on GPU, 11x iterations/sec on 2K buildings
- [x] GPU SA in tiled solver — adaptive CPU/GPU (GPU when few tiles, CPU parallel when many)

### Infrastructure
- [x] Live visualization dashboard — SSE browser dashboard (`--live-viz`) with tile overlay
- [x] Correctness test suite — 6 validation tests (exact verification, monotonicity, etc.)
- [x] Automated benchmark suite — `bash scripts/benchmark.sh` with regression detection
- [x] Clustered dataset generator — `--clusters N` with per-cluster street orientation
- [x] Cross-tile boundary optimization — boundary SA + cross-tile verification (+3.7% on 10K)
- [x] Late Acceptance Hill Climbing — `--lahc 5000`, +1.4% and more consistent than SA
- [x] Deterministic `--seed N` mode — ChaCha8Rng throughout GRASP, SA, and parallel workers for reproducible runs
- [x] Time-limited GRASP — `--grasp-budget N` for massive GRASP multi-start on all k values (+5% on k=5)
- [x] Cross-pollination in sequential path — extract_subset from larger-k to seed smaller-k (+3.1% on τ=0.5 k=50)
- [x] Competition-day auto-tuning — `--auto` flag selects tiling/GRASP/SA/LAHC/spacing based on dataset
- [x] Submission verifier — `cargo run --bin verify` independently validates all scores
- [x] 92 tests passing

## Current Performance (March 31, 2026)

### Small datasets (monolithic solver, < 5K buildings)

| Dataset | τ=0.3 k=50 | τ=0.5 k=50 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|-----------|-----------|------------|------|
| 100 sparse | 100% | 100% | 100% | 100% | ~300s (SA) |
| 500 sparse | 100% | 100% | 100% | 100% | ~300s (SA) |
| 1K sparse | 100% | 100% | 98.8% | 100% | ~300s (SA) |
| 1K dense | 98.8% | 87.4% | 56.6% | 99.8% | ~300s (SA) |

### Large datasets (tiled solver, ≥ 5K buildings)

| Dataset | τ=0.3 k=50 | τ=0.3 k=200 | τ=0.7 k=50 | τ=0.7 k=200 | Time |
|---------|-----------|------------|-----------|------------|------|
| 10K sparse | 82.6% | 100% | 31.6% | 91.3% | ~120s |
| 10K dense | 58.5% | 99.6% | 17.9% | 65.1% | ~130s |
| 50K sparse | 27.0% | 89.1% | 9.1% | 33.2% | ~160s |
| 100K sparse | 14.4% | 55.5% | 5.2% | 19.3% | ~250s |

Large dataset scores are physically limited by k/n ratio (200 antennas for 100K buildings = each antenna covers 500 buildings). Scores scale linearly with k/n.

### Architecture

- **< 5K buildings**: Monolithic solver — full precompute (GPU or CPU), lazy greedy, GRASP+backtracking, SA with all move types, parallel SA workers
- **≥ 5K buildings**: Tiled solver — spatial partition into ~300-building tiles, parallel precompute+greedy via Rayon, DP antenna allocation, iterative per-tile SA

## Next Up

1. **Sample dataset** (March 31 — TODAY) — calibrate to real data
2. **Adaptive perturbation ILS** — escalating kicks to escape local optima

## Future Ideas

### Quality improvements
- Verification-aware greedy (add τ margin to avoid verification losses)
- Late Acceptance Hill Climbing (replace SA acceptance criterion)
- ~~Corridor method~~ — DONE: +3.5% on 1K dense τ=0.7 k=50 (mean 382 vs SA mean 369)
- ~~Cross-tile boundary optimization~~ — DONE: boundary SA + cross-tile verification
- ~~Time-limited GRASP~~ — DONE: `--grasp-budget N` for all k values, +5% on k=5 (avg 54→57)
- ~~Cross-pollination in sequential path~~ — DONE: larger-k seeds smaller-k, +3.1% on τ=0.5 k=50
- ~~Competition-day auto-tuning~~ — DONE: `--auto` flag, selects tiling/GRASP/SA/LAHC parameters
- ~~Output format verifier~~ — DONE: `cargo run --bin verify` independently validates submissions
- ~~Multi-start SA (diverse GRASP → parallel SA)~~ — TRIED: -1.1% vs parallel workers, discarded. Parallel SA workers with 16 threads are more effective than 5 diverse starts with shorter SA.
- ~~Adaptive Perturbation ILS~~ — TRIED: comparable to SA, didn't beat it, discarded
- ~~Verification-aware greedy (tau margin)~~ — TRIED: margin makes greedy too conservative, hurts quality, discarded
- ~~Population-based search per tile~~ — TRIED: memetic crossover per tile regressed 5% vs plain SA (2419 vs 2523 on 10K sparse). GRASP time better spent on SA rounds.

### GPU (remaining)
- Parallel GPU tile streaming (overlap transfers with kernel execution)
- GPU global quality evaluation (cross-tile interactions)
- Two-level greedy parallelism (thread-block per candidate for 100K+ buildings)
- RTX ray-tracing (deferred — 2D problem doesn't map well to RT cores)

### Algorithmic research
- Exact visibility intervals (angular sweep instead of sampling)
- Integer programming formulation (LP relaxation for upper bounds)
- Submodularity exploitation (continuous greedy, multilinear extension)

### Infrastructure
- ~~Deterministic `--seed N` mode for reproducible benchmarking~~ — DONE
- ~~Output format verifier~~ — DONE: `cargo run --bin verify`
- Live-viz per-tile zoom, tile heatmap, timeline view

## Competition Timeline

| Date | Event |
|------|-------|
| **March 31, 2026** | **Sample dataset released — TODAY** |
| August 15–16, 2026 | Competition — 24-hour window |
