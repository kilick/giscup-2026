# GIS Cup 2026 — Implementation Plan

## Problem Summary

Place `k` antennas on building perimeters in 2D to maximize the number of
buildings where ≥ τ fraction of their perimeter is visible (line-of-sight)
from at least one antenna. 9 sub-problems: 3 values of τ × 3 values of k.

## Architecture

```
main.rs        — CLI, orchestration, runs all 9 sub-problems
geometry.rs    — Point, Segment, Polygon, intersection tests, R-tree wrappers
visibility.rs  — Coverage computation (what fraction of a building is visible from an antenna)
optimizer.rs   — Greedy placement + simulated annealing refinement
io.rs          — Parse input dataset, write submission file
```

## Algorithm Pipeline

### Phase 1: Geometry Engine (geometry.rs, visibility.rs)

**Key operation:** `compute_coverage(antenna, target_building, all_buildings, rtree) → f64`

- For each edge of the target building, sample points along the edge
- For each sample, cast a ray to the antenna and check if any building interior blocks it
- R-tree prunes distant buildings so we only test nearby occluders
- Current: sampling-based (fast, easy). Upgrade path: exact angular sweep intervals

**Visibility rule (from problem spec):**
- A point is visible if the line to the antenna doesn't intersect any building's *interior*
- Tangent lines (touching boundary at a vertex or along an edge) do NOT block visibility

### Phase 2: Greedy Placement (optimizer.rs)

1. Generate candidate positions: vertices + edge midpoints + adaptive samples
2. For each round (1..k):
   - Evaluate all candidates in parallel (rayon)
   - Pick the one that services the most NEW buildings
   - Update coverage tracking
3. Lazy evaluation optimization: skip candidates whose upper-bound gain can't beat current best

**Approximation guarantee:** Greedy gives (1 - 1/e) ≈ 63% of optimal (submodularity).

### Phase 3: Local Search Refinement (optimizer.rs)

Simulated annealing starting from greedy solution:
- Perturbation: move a random antenna to a random candidate position
- Accept improvements always; accept worsening moves with probability e^(Δ/T)
- Cool temperature gradually

### Phase 4: Proper Union Coverage (TODO)

Current: coverage = max over individual antennas (approximation).
Correct: a boundary point is visible if visible from ANY antenna (union of intervals).
This matters when multiple antennas each see different parts of a building.

### Phase 5: Test and refine (TODO)

Generate multiple test datasets, measure how long it takes to solve them. Check for any errors or edge cases,
fix them. Keep doing this until you are sure we are solving the competition correctly. make sure we have test 
cases that can find any errors when we start to optimize the cod.

### Phase 6: Optimize (TODO)

On differen branches, test different approaches to significantly optimize the solution without compromising
solution quality. keep iterating until we cannot significantly reduce latency.

## Key TODOs for Competition Readiness

1. **[ ] Test with sample dataset** (available March 31st)
   - Verify I/O parsing matches actual format
   - Calibrate sampling density vs accuracy vs speed

2. **[ ] Implement proper union coverage**
   - Track visible intervals per edge from each antenna
   - Merge overlapping intervals to compute true union coverage
   - Critical for accuracy when k is large

3. **[ ] Adaptive sampling**
   - Increase sample density on edges where visibility changes rapidly
   - Binary search for visibility transition points

4. **[ ] Performance profiling**
   - Target: solve all 9 sub-problems within a few hours (24h budget)
   - Bottleneck will be visibility queries — optimize with better spatial indexing
   - Consider caching: visibility from nearby antenna positions is similar

5. **[ ] Smarter candidate generation**
   - Prioritize positions on tall/central buildings
   - Generate candidates at "good vantage points" (convex hull vertices, etc.)
   - Cluster buildings and place antennas at cluster boundaries

6. **[ ] Solution reuse across sub-problems**
   - Solve largest k first, then subset for smaller k values
   - Solutions for lower τ are supersets of solutions for higher τ

## Running

```bash
# Build
cargo build --release

# Run with sample parameters
RUST_LOG=info ./target/release/giscup-2026 \
  --input data/buildings.json \
  --output submission.txt \
  --tau 0.3,0.5,0.7 \
  --k 50,100,200 \
  --spacing 5.0 \
  --anneal \
  --sa-iters 50000

# Run tests
cargo test
```

## Competition Day Checklist (August 15-16)

1. Download test dataset → place in `data/`
2. Verify parsing works
3. Run greedy on all 9 sub-problems (a few hours)
4. Run SA refinement on each (time permitting)
5. Verify output format matches spec
6. Double-check: all antenna points lie on building boundaries
7. Double-check: IEEE 754 f64 precision maintained
8. Package source code + instructions + results into zip
9. Submit!
