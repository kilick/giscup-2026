# Benchmarks — GIS Cup 2026

Tracking solver performance over time. All benchmarks on `data/competition_sim2.json` (1500 buildings, 8 clusters, rotated, seed 4003) unless noted.

## SA Iteration Throughput

Dataset: competition_sim2.json, τ=0.7, 120s budget, seed 1.

| Date | Commit | Change | k=50 iter/s | k=100 iter/s | k=50 iters | k=100 iters |
|------|--------|--------|-------------|--------------|------------|-------------|
| Apr 2 | b4a1cfe | Baseline (dense delta) | ~600 | ~500 | ~35K | ~27K |
| Apr 2 | 26afc59 | Cap workers 8, staleness decay | ~600 | ~500 | ~35K | ~27K |
| Apr 3 | 11ee2fa | **Sparse delta eval** | **~1600** | **~760** | **~60K** | **~55K** |
| Apr 3 | — | Pre-alloc buffer (tested, reverted) | ~1700 | ~830 | ~42K | ~33K |
| Apr 3 | next | **Reduce chain relocation 10%→3%** | **~2600** | **~1800** | **~75K** | **~90K** |

Note: pre-allocated buffer eliminated `vt.expand()` allocation but was slower due to cache-unfriendly clear loop. Modern allocators handle hot allocations efficiently. Reverted.

## Score: τ=0.7 (hardest sub-problems)

Dataset: competition_sim2.json, 120s budget, 3-run mean (seeds 1,2,3).

| Date | Commit | Change | k=50 | k=100 |
|------|--------|--------|------|-------|
| Apr 2 | b4a1cfe | Baseline | 366 | 611 |
| Apr 3 | 11ee2fa | Sparse delta eval | 382 | 634 |
| Apr 3 | next | **+ chain 10%→3%** | **394** | **642** |

## Score: Full 9-Sub-Problem Competition Simulation

Dataset: competition_sim2.json, 30 min/sub (16200s total).

| Date | Commit | τ=0.3 k=50 | τ=0.3 k=100 | τ=0.3 k=200 | τ=0.5 k=50 | τ=0.5 k=100 | τ=0.5 k=200 | τ=0.7 k=50 | τ=0.7 k=100 | τ=0.7 k=200 | Total | Verified |
|------|--------|-----------|------------|------------|-----------|------------|------------|-----------|------------|------------|-------|----------|
| Apr 2 | 26afc59 | 917 | 1331 | 1500 | 648 | 1041 | 1457 | 399 | 666 | 1118 | 9077 | 9073/9077 |

## Verification Accuracy

| Date | Dataset | Claimed | Verified | False Positives |
|------|---------|---------|----------|-----------------|
| Apr 2 | sim1 (seed 2026) | 8396 | 8395 | 1 |
| Apr 2 | sim2 (seed 4003) | 9077 | 9073 | 4 |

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
