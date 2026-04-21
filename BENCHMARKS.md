# Benchmarks — GIS Cup 2026

## Autoresearch Progress Log

Benchmark: competition sample (12,860 buildings), 9 sub-problems
(tau={0.25,0.5,0.75} x k={50,500,1000}), 300s budget, --auto.
Score = sum of (serviced/total). Max = 9.0.

Competition all-time high (1800s): **42,892** buildings (PR#54, 2026-04-10).

| Timestamp | Commit | Score | Avg | Status | Description |
|---|---|---:|---:|---|---|
| 2026-04-19 09:07 | afc4cb5 | 2.5200 | 0.2800 | baseline | master baseline on competition sample (300s) |
| 2026-04-19 ~10:00 | 18e4c4c | 2.6754 | 0.2973 | keep | rebalance tau weights 0.5/2.0/0.3 |
| 2026-04-19 ~11:00 | 414c1aa | 2.7261 | 0.3029 | keep | deeper menus 3*(k/n_tiles)+3 cap 80 |
| 2026-04-19 ~12:00 | 8418af4 | 3.3354 | 0.3706 | keep | skip per-round rescue n>=5000 (needs 1800s validation) |
| 2026-04-19 ~13:00 | 2412c4f | 3.3426 | 0.3714 | keep | easy-cell menu factor 0.75 |
| 2026-04-19 ~14:00 | e67b407 | 3.3450 | 0.3717 | keep | plateau threshold 2->3 |
| 2026-04-19 ~15:30 | 2fdd841 | 3.3641 | 0.3738 | keep | lazy expand: skip alloc for rejected SA moves (+0.95%) |
| 2026-04-19 ~17:00 | 140d5d0 | 3.3660 | 0.3740 | keep | in-place antenna_sees update (no expand on accept) |
| 2026-04-19 ~18:30 | b10ce87 | 3.3700 | 0.3744 | keep | LNS freq 5000->3000 (marginal, benefits from faster SA) |
| 2026-04-19 20:00 | 431cd07 | 3.3704 | 0.3745 | keep | plateau_threshold 5 for tau>=0.6 (+76 on k=1000 tau=0.5/0.75) |
| 2026-04-19 20:15 | 70b6225 | 3.3772 | 0.3752 | keep | k_factor (k/min_k)^0.75 (+66 on k=1000 across all tau) |
| 2026-04-19 22:15 | 7c99bca | 3.3795 | 0.3755 | keep | plateau=2 for tau<=0.3 (+41 on tau=0.5 k=500 from freed time) |
| 2026-04-19 22:45 | 72d4b00 | 3.3943 | 0.3771 | keep | reheat SA 1.5x on non-improving round (+143 across k=500/1000 hard cells; big +0.015 win) |
| 2026-04-19 23:00 | 6f562eb | 3.3973 | 0.3775 | keep | reheat SA 2.0x on non-improving round (+71 tau=0.25 k=500, +25 tau=0.5 k=1000) |
| 2026-04-20 00:30 | 60f8aae | 3.3991 | 0.3777 | keep | round_budget 0.9 on plateau rounds (+46 tau=0.75 cells) |
| 2026-04-20 01:25 | 68d852c | 3.4007 | 0.3779 | keep | faster decay 0.8->0.75 (+21 tau=0.25 k=500, +26 tau=0.5 k=500) |
| 2026-04-20 01:40 | 3572102 | 3.4103 | 0.3789 | keep | even faster decay 0.75->0.7 (+85 tau=0.75 k=1000, big +0.010 win) |
| 2026-04-20 02:20 | fd34e2c | 3.4166 | 0.3796 | keep | base_temp 10/5->8/4 (+51 tau=0.25 k=500, +22 tau=0.5 k=1000) |
| 2026-04-20 02:45 | 477955c | 3.4190 | 0.3799 | keep | tiled SA levy 0.1->0.15 (+25 tau=0.5 k=500) |
| 2026-04-20 03:00 | bc2ae1f | 3.4196 | 0.3800 | keep | tiled SA levy 0.15->0.2 (+30 tau=0.25 k=1000; marginal +0.0006) |
| 2026-04-20 03:15 | 11df8c9 | 3.4240 | 0.3804 | keep | tiled SA levy 0.2->0.25 (+35 tau=0.25 k=500, +27 k=1000) |
| 2026-04-20 04:35 | 8d0206f | 3.4313 | 0.3813 | keep | tile_target 500->700 (+42 tau=0.75 k=1000, +27 tau=0.5 k=500) |
| 2026-04-20 13:26 | a38b944 | 3.4199 | 0.3800 | keep | reheat 2.0 -> 2.5 on plateau rounds (+0.0016 vs apr20 baseline) |
| 2026-04-20 14:35 | 5d952d5 | 3.4245 | 0.3805 | keep | k_factor power 0.75 -> 1.0 (+60 tau=0.75 k=1000) |
| 2026-04-20 15:10 | 26fb0d3 | 3.4276 | 0.3808 | keep | per_tile_budget cap 30s -> 45s (+49 tau=0.5 cells) |
| 2026-04-20 17:30 | a5f7dc8 | 3.4287 | 0.3810 | keep | SA redundancy_interval 5000 -> 2500 (+38 tau=0.75 k=500) |
| 2026-04-20 20:45 | 1175368 | 3.4305 | 0.3812 | keep | per_tile_budget cap 45 -> 47 (+70 tau=0.75 k=1000) |
| 2026-04-20 22:40 | 2f25dfe | 3.4420 | 0.3824 | keep | tile_spacing moderate 5.0 -> 6.0 (+148 bldgs, big win from freed precompute time) |
| 2026-04-20 23:30 | 2aa496a | 3.4569 | 0.3841 | keep | tile_spacing moderate 6.0 -> 7.0 (+192 bldgs, coarser still wins) |
| 2026-04-20 23:55 | 9642980 | 3.4637 | 0.3849 | keep | tile_spacing moderate 7.0 -> 8.0 (+90 tau=0.5 k=500) |
| 2026-04-21 00:20 | 19a780b | 3.4871 | 0.3875 | keep | tile_spacing moderate 8.0 -> 9.0 (+308 bldgs, running total +2.0% over apr20 baseline) |
| 2026-04-21 00:45 | 9f843be | 3.4935 | 0.3882 | keep | tile_spacing moderate 9.0 -> 10.0 (+85 tau=0.5 k=500) |
| 2026-04-21 01:10 | 22236c9 | 3.5058 | 0.3895 | keep | tile_spacing moderate 10.0 -> 12.0 (+157 bldgs, total +2.56%) |
| 2026-04-21 01:30 | b2fed17 | 3.5289 | 0.3921 | keep | tile_spacing moderate 12.0 -> 15.0 (+298 bldgs, all-cells improvement, total +3.24%) |
| 2026-04-21 01:50 | 7d296bf | 3.5399 | 0.3933 | keep | tile_spacing 15 -> 20 (+127 tau=0.75 k=1000, total +3.56%) |
| 2026-04-21 02:15 | 8554a4d | 3.5610 | 0.3957 | keep | tile_spacing 20 -> 25 (+87 tau=0.5 k=1000, +79 tau=0.75 k=500, total +4.18%) |
| 2026-04-21 03:20 | dbdd008 | 3.5619 | 0.3958 | keep | greedy_spu 1.5/2.0 -> 2.0/2.5 (marginal +0.0009) |
| 2026-04-21 03:45 | 2582559 | 3.5653 | 0.3961 | keep | rescue_max_range bbox_diag/4 -> bbox_diag/3 (+44 bldgs) |

Note: "skip per-round rescue" gave +22% at 300s but previously regressed -8% at 1800s
(apr18b validation). Must validate at 1800s before merging to master.

### Previous rounds (synthetic benchmarks, deprecated)

| Timestamp | Commit | Score/Max | Status | Description |
|---|---|---|---|---|
| 2026-04-10 09:42 | d2b95ec | 7.14/18 | baseline | pre-autoresearch (2x synthetic) |
| 2026-04-10 12:19 | e72e005 | 7.98/18 | keep | tile_spacing 8->5 + menu depth 50 |

---

## Historical Benchmarks (early development)

Tracking solver performance over time. All benchmarks on `data/competition_sim2.json` (1500 buildings, 8 clusters, rotated, seed 4003) unless noted.

## SA Iteration Throughput

```mermaid
xychart-beta
    title "SA Move Evaluations/sec — log scale (k=100, τ=0.7)"
    x-axis ["Baseline", "Cap wkrs", "Sparse", "Chain3%", "No-mask", "GPU×64", "Latest"]
    y-axis "log10(moves/s)" 2 --> 5
    line [2.70, 2.70, 2.88, 3.26, 3.32, 4.98, 4.87]
```

> Y-axis: 2.7=500, 3.0=1K, 3.3=2K, 4.0=10K, 5.0=100K moves/sec

```mermaid
xychart-beta
    title "SA Move Evaluations/sec — log scale (k=50, τ=0.7)"
    x-axis ["Baseline", "Cap wkrs", "Sparse", "Chain3%", "No-mask", "GPU×64", "Latest"]
    y-axis "log10(moves/s)" 2 --> 5
    line [2.78, 2.78, 3.20, 3.41, 3.49, 4.98, 4.86]
```

> Y-axis: 2.8=600, 3.2=1.6K, 3.5=3.1K, 5.0=95K moves/sec

### Raw Data

Dataset: competition_sim2.json, τ=0.7, 120s budget, seed 1.

| Date | Commit | Change | k=50 iter/s | k=100 iter/s | k=50 iters | k=100 iters |
|------|--------|--------|-------------|--------------|------------|-------------|
| Apr 2 | b4a1cfe | Baseline (dense delta) | ~600 | ~500 | ~35K | ~27K |
| Apr 2 | 26afc59 | Cap workers 8, staleness decay | ~600 | ~500 | ~35K | ~27K |
| Apr 3 | 11ee2fa | Sparse delta eval | ~1600 | ~760 | ~60K | ~55K |
| Apr 3 | c043819 | + chain relocation 10%→3% | ~2600 | ~1800 | ~75K | ~90K |
| Apr 4 | 04153f4 | + no-mask (coverage_from_counts) | ~3100 | ~2100 | ~85K | ~95K |
| Apr 4 | 9ccdea1 | GPU batch SA (64 moves/iter, --gpu) | 1136×64 | 1154×64 | ~17K batches | ~25K batches |
| **Apr 5** | **732841e** | **+ tiled GPU + rescue cap + GRASP** | **1128×64** | **1154×64** | **~17K batches** | **~25K batches** |

Note: GPU batch iter/s is lower than CPU, but each GPU iteration evaluates 64 candidate moves and picks the best. Measured: CPU=2075 iter/s (1 move each = 2075 moves/sec), GPU=1485 iter/s (64 moves each = **95,040 moves/sec**). 46× more moves evaluated. Score wins because "best of 64" finds better moves than random single-move.

Tried and reverted: pre-allocated buffer (~1700/~830 iter/s) — cache-unfriendly clear loop negated allocation savings.

## Score: τ=0.7 (hardest sub-problems)

```mermaid
xychart-beta
    title "Score: τ=0.7 k=100 (3-run mean, 120s budget)"
    x-axis ["Baseline", "Sparse", "Chain3%", "No-mask", "GPU batch", "Diverse+Tabu", "Latest"]
    y-axis "Buildings serviced" 580 --> 680
    line [611, 634, 642, 649, 661, 669, 664]
```

```mermaid
xychart-beta
    title "Score: τ=0.7 k=50 (3-run mean, 120s budget)"
    x-axis ["Baseline", "Sparse", "Chain3%", "No-mask", "GPU batch", "Diverse+Tabu", "Latest"]
    y-axis "Buildings serviced" 340 --> 420
    line [366, 382, 394, 379, 399, 396, 392]
```

### Raw Data

Dataset: competition_sim2.json, 120s budget, 3-run mean (seeds 1,2,3).

| Date | Commit | Change | k=50 | k=100 |
|------|--------|--------|------|-------|
| Apr 2 | b4a1cfe | Baseline | 366 | 611 |
| Apr 3 | 11ee2fa | Sparse delta eval | 382 | 634 |
| Apr 3 | c043819 | + chain 10%→3% | 394 | 642 |
| Apr 4 | 04153f4 | + no-mask (coverage_from_counts) | 379 | 649 |
| Apr 4 | 9ccdea1 | + GPU batch SA (best of 64, --gpu) | 399 | 661 |
| Apr 4 | 50d1636 | + diversity + tabu | 396 | 669 |
| **Apr 5** | **732841e** | **+ tiled GPU + rescue cap + GRASP** | **392** | **664** |

### Tried and Discarded

| Experiment | k=50 | k=100 | Verdict |
|-----------|------|-------|---------|
| Smooth sigmoid SA objective | 368 | 609 | No improvement, within noise |
| Scaled ruin-and-recreate (25% destroy) | 337 | 522 | Regression (-29/-89), too expensive |
| Voronoi vertex candidates | 366 | 603 | Greedy +9, but SA erases advantage |
| Voronoi cell SA guidance | 358 | 607 | Slight regression, too coarse |
| Eliminate vt.expand() (bitfield lookup) | 386 | 651 | Binary search lookup same speed as bool array |
| GPU batch 64 moves | **399** | **661** | **+12 on k=100** — best of 64 per GPU step works! |
| GPU batch 128 moves | 396 | 670 | Slightly worse than 64 — fewer total batches |
| GPU batch 256 moves | 399 | 678 | Marginal vs 64, within noise |
| GPU batch 32 moves | 396 | 663 | Worse — too few moves per batch |
| Exact verify claims | — | — | Too aggressive: drops 100+ buildings, worse than 3 FPs |
| Cooling schedule t_min=0.01 | — | 674 | No improvement, auto-calibration already optimal |
| SPU 4.0 (vs 3.0 default) | — | 670 | Slower precompute outweighs accuracy gain |
| --auto vs --spacing 5.0 | — | 676 vs 680 | Within noise, auto config is sound |
| **GPU tiled SA (10K buildings)** | — | **1354 vs 1052** | **+302 (+29%) on large dataset** |
| Pre-allocated new_sees buffer | 374 | 630 | Cache-unfriendly clear loop, reverted |

## Score: Full 9-Sub-Problem Competition Simulation

Dataset: competition_sim2.json, 30 min/sub (16200s total).

| Date | Commit | GPU | Dataset | τ=0.3 k=50 | τ=0.3 k=100 | τ=0.3 k=200 | τ=0.5 k=50 | τ=0.5 k=100 | τ=0.5 k=200 | τ=0.7 k=50 | τ=0.7 k=100 | τ=0.7 k=200 | Total | Verified |
|------|--------|-----|---------|-----------|------------|------------|-----------|------------|------------|-----------|------------|------------|-------|----------|
| Apr 2 | 26afc59 | No | convex | 917 | 1331 | 1500 | 648 | 1041 | 1457 | 399 | 666 | 1118 | 9077 | 9073/9077 |
| Apr 4 | 412a12d | Yes | convex | 919 | 1323 | 1500 | 655 | 1085 | 1478 | 405 | 683 | 1176 | 9224 | 9221/9224 |
| Apr 5 | 9f65d72 | Yes | convex | 919 | 1341 | 1500 | 668 | 1074 | 1472 | 405 | 691 | 1185 | 9255 | 9250/9248 |
| **Apr 5** | **a870f8c** | **Yes** | **concave** | **679** | **1132** | **1496** | **436** | **771** | **1296** | **259** | **475** | **891** | **7435** | **7432/7428** |

## Score: Concave Buildings (realistic shapes, τ=0.7)

Dataset: competition_concave.json (1500 buildings, 40% L/T/U shapes, seed 5555), GPU, 120s, 3-run mean.

| Dataset | k=50 | k=100 | Notes |
|---------|------|-------|-------|
| Convex only (sim2) | 392 | 664 | All 4-vertex rectangles |
| **40% concave** | **231** | **443** | L/T/U shapes, realistic distribution |
| **Drop** | **-41%** | **-33%** | Concave self-occlusion makes coverage harder |

## Score: Large Dataset (10K buildings, τ=0.7)

Dataset: large_10k.json (10000 buildings, 15 clusters, rotated, seed 10000), 300s budget.

| Date | Commit | GPU | k=50 | k=100 | k=200 |
|------|--------|-----|------|-------|-------|
| Apr 5 | 452c18f | No | — | — | 1052 |
| **Apr 5** | **732841e** | **Yes** | **249** | **530** | **1354** |

GPU tiled SA: 5000-7600 iter/s per tile (batch=64), 29% improvement on k=200 vs CPU.

## Verification Accuracy

| Date | Dataset | Claimed | Verified | False Positives |
|------|---------|---------|----------|-----------------|
| Apr 2 | sim1 (seed 2026) | 8396 | 8395 | 1 |
| Apr 2 | sim2 (seed 4003), CPU | 9077 | 9073 | 4 |
| Apr 4 | sim2 (seed 4003), GPU v1 | 9224 | 9221 | 3 |
| Apr 5 | sim2 (seed 4003), GPU v2 (+rescue cap, tiled GPU) | 9248 | 9250 | 0 (2 under-claims) |
| Apr 5 | concave (seed 5555), GPU, 40% L/T/U | 7428 | 7432 | 0 (4 under-claims) |

## How to Run

```bash
# Quick SA throughput benchmark (2 min)
RUST_LOG=info cargo run --release -- --input data/competition_sim2.json \
  --output /dev/null --tau 0.7 --k 50,100 --time-budget 120 --seed 1

# Full competition simulation (4.5 hours)
RUST_LOG=info cargo run --release -- --input data/competition_sim2.json \
  --output data/competition_sim2_submission.txt \
  --tau 0.3,0.5,0.7 --k 50,100,200 --time-budget 16200 --auto

# Verify submission
cargo run --release --bin verify -- --input data/competition_sim2.json \
  --submission data/competition_sim2_submission.txt --tau 0.3,0.5,0.7 --k 50,100,200
```
