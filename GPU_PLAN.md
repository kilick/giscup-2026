# GPU Acceleration Plan

## Status

- [x] Phase 1: GPU visibility precompute — DONE (9x speedup on 1K buildings)
- [ ] **Phase 2: GPU greedy evaluation** — NEXT (unblocks 100K buildings)
- [ ] Phase 3: GPU SA move evaluation
- [ ] Phase 4: GPU-accelerated partial precompute for huge datasets

## Current Problem

On 100K buildings, greedy runs out of time before placing all k antennas:
- k=50 places 50 antennas, but k=100/200 get the SAME 50 because greedy deadline hit
- SA is skipped entirely (no vis_table, on-the-fly too slow)
- Result: 24.4% for k=50/100/200 — all identical

Root cause: each greedy round evaluates ~10K candidates × nearby buildings on CPU.
On 100K buildings, each round takes ~30s. 200 rounds = 100 minutes.

## Phase 2: GPU Greedy Evaluation (Priority)

### Concept

Each greedy round: "for each candidate, compute marginal gain." This is embarrassingly
parallel — every candidate's evaluation is independent. Move it to GPU.

### Kernel design (`kernels/greedy_eval.cu`)

```
For each candidate (one thread per candidate):
  marginal_gain = 0
  For each building within range:
    If building already serviced: skip
    Count samples visible from this candidate (using spatial grid)
    Compute new coverage = (already_visible + newly_visible) / total_perimeter
    If new_coverage >= tau and old_coverage < tau:
      marginal_gain += 1  (binary gain)
    fractional_gain += (new_coverage - old_coverage) * weight
  Write (marginal_gain, fractional_gain) to output
```

### Data flow per greedy round

```
CPU: current coverage state (which samples are visible)
  ↓ upload once, update incrementally
GPU: launch kernel → each thread evaluates one candidate
  ↓ download gains array
CPU: pick best candidate, update coverage state, upload delta
  ↓ repeat for next round
```

### Key difference from precompute kernel

The precompute kernel tests ALL (candidate, sample) pairs and stores a full bitset.
The greedy kernel only needs the SCORE — a single number per candidate. Much less
output data, and it can skip already-serviced buildings entirely.

### Coverage state on GPU

Keep a GPU-side array: `visible_count[building][sample]` — u8 per sample, counts how
many placed antennas see this sample. When a new antenna is placed:
1. CPU tells GPU which candidate was chosen
2. GPU kernel updates `visible_count` for that candidate's visible samples
3. Next round's evaluation kernel reads the updated `visible_count`

This avoids re-uploading the entire coverage state each round.

### Expected performance

- 10K candidates × 100K buildings: ~100M candidate-building pairs per round
- GPU processes ~1B pairs/sec (with range filtering, most are skipped)
- Each round: ~0.1 seconds
- 200 rounds: ~20 seconds total
- **100× faster than CPU** for 100K buildings

### Implementation plan

1. Write `kernels/greedy_eval.cu` — marginal gain kernel
2. Write `kernels/coverage_update.cu` — update visible_count after placement
3. Add `src/gpu_greedy.rs` — orchestrates rounds: launch eval, pick best, launch update
4. Integrate in `src/main.rs` — use GPU greedy when `--gpu` and n >= threshold
5. Test on 100K buildings — all k values should get full antenna count

## Phase 3: GPU SA Move Evaluation (Future)

Each SA iteration proposes moving one antenna. The delta evaluation checks all buildings:
- Remove old antenna's contribution to visible_count
- Add new candidate's contribution
- Count threshold crossings

This is O(buildings × samples) per iteration — parallelizable on GPU. But SA iterations
are sequential (each depends on the previous accept/reject), so the GPU launch overhead
per iteration matters. Best for n >= 10K where per-iteration work is high enough to
amortize the launch cost.

### Approach

Keep all SA state on GPU:
- `visible_count[b][s]` (u8 array)
- `coverage[b]` (f64 array)
- `antenna_positions[k]` and `antenna_cand_idx[k]`

Each iteration:
1. CPU picks antenna + new candidate (using sa_pick_move)
2. GPU kernel: compute delta by comparing old vs new visibility
3. GPU → CPU: single (delta, frac_delta) value
4. CPU: accept/reject decision
5. If accepted: GPU kernel updates visible_count + coverage

## Phase 4: Partial Precompute for Huge Datasets (Future)

For 100K+ buildings where full precompute table doesn't fit in VRAM:
- GPU precomputes visibility for the top ~5K most-promising candidates
- Remaining candidates use on-the-fly GPU eval during greedy
- SA uses the partial table for its candidate pool

This hybrid approach gets O(1) lookups for the candidates that matter most (those
placed by greedy) while keeping memory bounded.

## Hardware

- RTX 4080: 9728 CUDA cores, 16GB VRAM, compute capability 8.9
- CUDA Toolkit 13.2, driver supports CUDA 13.1
- PTX compiled with sm_80, ISA version 8.5 for driver compatibility
