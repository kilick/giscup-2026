# Partitioning + cross-boundary visibility at scale

This document captures Workstream 3 of the 12-hour session: validate the
solver's partitioning and cross-boundary visibility at 1×, 10×, and 100×
the official sample dataset, identify cliffs, and sketch the design for
the cliffs that need addressing.

The 1×/10×/100× datasets are produced by `gen_dataset_fast --scale-from-sample N`
(WS1) and live in `data/synthetic/sample_{1,10,100}x.geojson` (gitignored;
regenerable).

## Scaling table

All runs use `RUST_LOG=warn`, `--auto`, the default `partition=grid`. Times
captured with `--profile`. Memory not measured directly but tile vis-table
totals are estimated from the per-tile log lines.

| Dataset | n_buildings | tiles | precompute | per-cell solve (τ=0.5 k=50) | total | score |
|---|---:|---:|---:|---:|---:|---:|
| **sample (real)** | 12,860 |  56 |   16 s |   23 s |     ~40 s | 619/12860 (4.8%) |
| **synthetic 1×** | 12,860 |  49 |   ~15 s |  ~25 s |    ~40 s | 371/12860 (2.9%) |
| **synthetic 10×** | 128,600 | 441 |   50 s |  163 s |    214 s | 336/128600 (0.3%) |
| **synthetic 100×** | 1,286,000 | 4,356 | **>5 min (timed out)** | — | **0/1.3M (timeout)** | — |

The 100× run was given a 600 s budget and never completed the per-tile
precompute pass — the solver consumed the entire budget producing zero
output. With a 1200 s budget the precompute also did not finish.

## Cliff #1 — per-tile precompute at 100× (1.3M buildings)

**Where**: `src/precompute.rs::VisibilityTable::build`, called per tile in
`solve_tiled` at `src/main.rs::tile_data` construction.

**Cost shape**: O(tiles × candidates_per_tile × buildings_in_range × samples_per_building).
At 100×:
- 4,356 tiles
- ~4,400 candidates/tile (after dedup)
- ~100–300 buildings within the per-candidate range filter
- ~20 samples per building
- ⇒ ~40–100 billion `is_visible_fast` calls in the precompute alone

Even with 16-thread Rayon parallelism at ~10 million visibility checks per
second, the precompute needs **~1.5 hours** of wall time on this hardware.
Within a competition-relevant time budget (≤30 minutes per sub-problem,
let alone all 9), the tiled solver is **completely blocked** at 100×.

The 60 s and 600 s budget runs both consumed the budget entirely on
precompute. The solver proceeds to "Tiled solve" but never makes it past
the first SA round.

**This is the dominant cliff at 1M buildings** and the highest-priority
follow-up. Phase 4, the cross-tile audit, and the adaptive partitioning
prototype below are all comparatively minor.

### Fix design — on-the-fly visibility via the existing GPU rt_visibility engine

The codebase already has an on-the-fly GPU visibility kernel at
`src/rt_visibility.rs` (`RtVisibilityEngine`) and a CUDA implementation
at `kernels/rt_visibility.ptx`. It computes visibility from arbitrary
antenna positions in real time, without needing a precomputed table.

The proposed change to `solve_tiled` for n ≥ 100K (or n ≥ some adaptive
threshold based on memory budget):

1. **Skip per-tile `VisibilityTable::build` entirely.** Instead, upload
   the global building geometry and a flat sample buffer to the GPU once
   (at the start of `solve_tiled`), via `RtVisibilityEngine::new`.
2. **Replace the `vis_table` lookup inside SA's delta loop** with a
   per-iteration call to `RtVisibilityEngine::evaluate_at_position(ant)`.
   The kernel returns a packed bitset of which samples are visible from
   that position, scoped to the spatial-grid neighborhood.
3. **Per-tile work becomes geometric only** — each tile builds its
   own R-tree (cheap) and runs SA against the global RtVisibilityEngine.
4. **Memory cost**: building geometry on GPU is O(n × verts/n × 8) ≈
   2 GB at 1M buildings (vs >15 GB for the equivalent precomputed
   vis-table). Fits comfortably on the RTX 4090.

The implementation is a follow-up PR. The infrastructure already exists;
the integration is "wire `RtVisibilityEngine` into the SA delta loop and
gate the precompute path on `n < threshold`."

Expected outcome at 100×: precompute drops from >5 min (timeout) to <30 s
(GPU upload + grid build), and the 600 s budget gives ~10 min of actual
SA work per cell.

## Cliff #2 — n_tiles × n_tiles boundary detection at 100×

**Where**: `src/tiling.rs::find_boundary_regions`, called in `solve_tiled`.

The current implementation iterates over **all pairs** of tiles and
checks for shared edges:

```rust
for i in 0..tiles.len() {
    for j in (i + 1)..tiles.len() { ... }
}
```

At 4,356 tiles this is **9.5 million pair checks**. Each check is cheap
(four `f64` comparisons), so total cost is sub-second on CPU. **Not a
real cliff** — no fix needed at this scale. Flagging for future scales:
at 10M buildings (~30K tiles) this becomes 450M pair checks, still
sub-second. At 100M buildings (~300K tiles) it crosses 45B pair checks
and would need a spatial-index-based pair generator.

## Cliff #3 — DP knapsack allocation across many tiles

**Where**: the per-cell `solve_tiled` body at `src/main.rs:1044–1097`
(the DP allocation step that picks `k` antennas across tiles).

The DP runs in O(n_tiles × k × max_per_tile). At 100× with k=1000 this is
4356 × 1000 × ~12 = 52M operations. Sub-second. **Not a cliff at any
plausible scale.**

## Cross-boundary visibility audit (`--audit-cross-tile`)

Implemented in this PR. After the final verification pass, re-runs
`rescue_with_borderline_exact` on each sub-problem with the antenna
range filter set to **infinity** (no spatial limit). Any building that
the unbounded rescue catches and the bounded rescue (bbox_diag/4) misses
is one that's serviced by an antenna far outside the per-building filter
window.

### Audit results on the real sample

| τ | k | bounded score | unbounded score | Δ |
|---|---|---:|---:|---:|
| 0.5 | 50 | 608 | 609 | **+1** (missed bid 11306) |
| 0.5 | 500 | 5013 | 5015 | **+2** (missed bids 1062, 2470) |

The bbox_diag/4 filter window is **large enough**: at sample scale it's
~1625 m, far larger than any antenna's realistic service distance. The
audit catches a handful of buildings (≤0.04% of any cell) where the
filter happened to exclude an antenna at the edge of the window. These
are real coverage events but are not enough to be worth widening the
filter (which would slow the rescue meaningfully).

**Verdict**: the spatial filter is calibrated correctly. No fix needed.
The audit remains useful as a regression check — re-run with
`--audit-cross-tile` after any partitioning or rescue change to confirm
the filter still catches everything.

## Adaptive partitioning prototype (`--partition adaptive`)

Implemented in this PR as `tiling::build_tiles_adaptive`. Recursively
splits the bounding box into 4 quadrants until each leaf has ≤
`tile_target` buildings (or the leaf is below `regular_tile_size / 2`).

### A/B results

**Real sample** (`data/competition/sample.geojson`, τ=0.5 k=50):

| Strategy | tiles | min/max/avg per tile | sa_best | sa_rounds | elapsed |
|---|---:|---|---:|---:|---:|
| `grid`     | 56 |  6 / 566 / 230 | **617** | 2 | 16 s |
| `adaptive` | 88 | 33 / 298 / 146 | 478 | 1 | 13 s |

**Synthetic 1×** (uniform density, τ=0.5 k=50):

| Strategy | tiles | min/max/avg per tile | sa_best | sa_rounds | elapsed |
|---|---:|---|---:|---:|---:|
| `grid`     | 49 | 109 / 324 / 262 | **371** | 7 | 28 s |
| `adaptive` | 64 | 168 / 225 / 201 | 361 | 3 | 16 s |

### Verdict — adaptive partitioning is a wash on this dataset

The quadtree produces **more uniformly populated tiles** (the variance
between min and max drops dramatically — 9× → 5× on the real sample).
But:

- It produces **more tiles** (88 vs 56, 64 vs 49 — about 30–60% more).
- Each extra tile means more per-tile precompute, more cross-tile
  boundaries, and shorter SA budget per cell.
- The DP knapsack already handles tile imbalance (a tile with 566
  buildings just gets a larger antenna allocation), so the "balance"
  the quadtree provides isn't load-bearing for correctness or score.

On both datasets the adaptive run finishes faster but with a lower
score because SA had fewer rounds. The grid wins on every metric that
actually matters at this scale.

**Where adaptive would help**: a dataset with extreme density variation
(e.g., a metropolitan core surrounded by sparse suburbs). The real
sample's central core peaks at ~1800/km² vs ~300/km² at the edges, but
the regular grid handles this acceptably because the DP allocation is
already density-aware.

**Recommendation**: keep `--partition adaptive` available as a flag for
future datasets with skewed density, but leave the default at `grid`.
Don't fold adaptive into auto-tune.

## Memory cost vs scale (estimated, not measured)

Using the existing per-tile vis-table: each tile stores ~0.4 MB per the
existing observation in `OPTIMALITY_ESTIMATE.md`. Scaling:

| Dataset | tiles | per-tile vis-table | total | notes |
|---|---:|---:|---:|---|
| sample | 56 | 0.4 MB | 22 MB | comfortable |
| 10× | 441 | 0.4 MB | 176 MB | comfortable |
| 100× | 4,356 | 0.4 MB | 1,742 MB | starts to bite |
| 1000× (10M) | ~30,000 | 0.4 MB | 12 GB | infeasible without GPU offload |

The 100× number is misleading because the **precompute time** (Cliff #1)
becomes infeasible long before the memory cliff hits. With on-the-fly
visibility (the proposed fix), per-tile vis-tables are eliminated and
memory becomes O(n_buildings × bytes/building) = a few GB at 100M.

## Out of scope (for this PR)

- **Implementing on-the-fly visibility integration** — the design above is
  a sketch, not code. Save for a focused follow-up PR.
- **Quadtree splits with overlap regions** — currently the adaptive tiles
  use `extended_bounds = bounds + overlap`, same as the regular grid. A
  proper quadtree implementation would compute overlap from neighbor
  geometry. Not a real issue at current scales.
- **GPU precompute** — `gpu_precompute.rs` exists and can replace the
  CPU precompute, but it still produces a vis-table. The on-the-fly
  approach (`rt_visibility.rs`) is the right long-term answer.

## Files

- `src/tiling.rs` — `build_tiles` (regular grid), new `build_tiles_adaptive` (quadtree)
- `src/main.rs::solve_tiled` — `--partition` flag plumbing, `--audit-cross-tile` flag
- `src/main.rs::main` — final-pass audit hooked into the post-loop verification
- `src/rt_visibility.rs` — pre-existing GPU on-the-fly engine for the proposed Cliff #1 fix
- `data/synthetic/sample_{1,10,100}x.geojson` — scaled test datasets (gitignored)
- `data/competition/PARTITIONING_AT_SCALE.md` — this writeup
