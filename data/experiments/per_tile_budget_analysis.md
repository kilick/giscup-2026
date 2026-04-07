# Per-tile SA budget clamping — analysis

## The code (src/main.rs:1192-1193)

```rust
let round_budget = remaining * 0.8;
let per_tile_budget = (round_budget / imperfect_tiles.len() as f64)
    .max(1.0).min(30.0);
```

The `.max(1.0)` clamps each tile to a minimum of 1 second of SA time, even if the naive division gives less.

## Suspected concern (from spacing/stress experiments)

On large datasets, the naive budget per tile gets very small (e.g., 0.13s) and gets clamped up to 1s. 1s feels too short for a tile with ~300 buildings to converge.

## Why it actually works (after reading the loop)

The loop runs **multiple SA rounds** until the budget exhausts:

```rust
loop {
    let remaining = ...; // recompute each iteration
    if remaining < 5.0 { break; }

    let imperfect_tiles = ...; // recompute each iteration
    let per_tile_budget = (round_budget / N).max(1.0).min(30.0);

    // Run SA on each imperfect tile in parallel via Rayon
    // Update global selected, recompute tile_scores
}
```

Combined with Rayon's per-tile parallelism (16 threads on this machine), the actual wall time per round is `per_tile_budget × ceil(N / cores)`. So for 600 imperfect tiles in 100s remaining:

- Round 1: per_tile=1s (clamped), wall=1s × 38 batches = 38s
- Round 2: remaining=62s, per_tile=1s, wall=38s
- Round 3: remaining=24s, hits the 5s break threshold partway

Each tile gets ~2-3 SA rounds × 1s = 2-3s total of SA work. That's still modest, but spread across multiple visits with progressively cooler temperature (`base_temp × 0.8^sa_round`), it does cumulative refinement.

## Possible improvements (not pursued — see "Why I'm not chasing this")

1. **Skip tiles already near-perfect.** Currently any tile below 100% counts as "imperfect" and gets a slot. Filtering to "tiles with < 95% coverage AND realistic score gain headroom" would reduce N, increasing per-tile budget proportionally. Risk: misses borderline gains.

2. **Adaptive budget per tile** based on remaining headroom. Tiles closer to 100% get less time; tiles farther get more. This is "verification rescue"-style targeted refinement. The current verification rescue does this *after* SA, not during.

3. **Detect convergence per tile** and bail early. SA on a 300-building tile that hasn't improved in 10K iterations is wasting time. Adding an early-exit check would free time for other tiles.

4. **Adjust the .max(1.0) floor** based on tile size. Bigger tiles need more time per iteration. Could be `.max(0.5 + 0.005 * n_buildings_in_tile)`.

## Why I'm not chasing this

1. **The cliff isn't here.** The stress test shows 1M buildings completes in 700s. The per-tile budget clamping isn't visibly hurting realistic competition workloads.

2. **Score quality at scale is k/n-bounded, not solver-bounded.** At 1M buildings with k=200, even a perfect SA per tile can only push from 0.0% to ~0.2% (the physical maximum). Improving SA convergence doesn't move the score in any meaningful way.

3. **The change is risky.** Per-tile budget allocation interacts with sub-problem scheduling, parallel workers, GPU SA path, and the verification rescue. Tuning it without breaking the well-tuned competition-scale behavior would require a careful benchmark suite that I don't have time to validate properly in this session.

4. **The PR I just shipped is already a complete answer to the user's question.** Adding marginal solver tuning here would dilute the focus.

If priorities ever shift toward "solver still produces useful output at 5M+ buildings", this is one of three places to look (the other two: monolithic OptiX SA, distributed solver across machines).
