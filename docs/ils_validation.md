# ILS ruin-and-recreate kick — multi-seed validation, no clear lift

## Problem

When the per-cell SA loop hits the plateau threshold, we tried adding a
strong ruin-and-recreate "kick" — randomly relocating ~25-35% of antennas
to other candidates within their tile, then restarting SA. The intent
was to break out of basins where SA gets stuck.

## Validation

5-seed validation on the official sample dataset (1800s budget each)
with the kick gated to `0.4 ≤ τ ≤ 0.6` (only τ=0.5 cells fire kicks):

| seed | tiled-only baseline | with ILS | total Δ | τ=0.5 Δ |
|---:|---:|---:|---:|---:|
| 42   | 46,238 | 46,136 |  −102 |   −4 |
| 1234 | 46,288 | 46,201 |   −87 |  −20 |
| 7    | 46,017 | 46,104 |   +87 |  −45 |
| 100  | 46,017 | 46,172 |  +155 | +131 |
| 999  | 46,093 | 46,134 |   +41 |  +26 |
| **mean** | | | **+19** | **+18** |
| std  | | | 111 | 68 |
| 95% CI | | | [−79, +116] | [−42, +78] |

**3 of 5 seeds positive, but variance dominates the signal.** The 95% CI
straddles zero on both total and τ=0.5-only metrics. Cannot confidently
distinguish ILS from no-ILS.

## Why the high variance

Two compounding sources of variance:
1. SA basin-lottery — different RNG paths reach different basins. ILS
   amplifies this: the kick may land in a better or worse basin than
   pre-kick.
2. Dynamic-budget allocator — even at the same `--seed`, the allocator
   makes different per-cell time decisions across runs depending on
   observed gain rates, which themselves are noisy. So even
   "deterministic" runs aren't reproducible at the cell level.

A single-seed test on seed=42 showed +59 on τ=0.5 cells initially (the
finding that motivated the τ-gating). When repeated with the gated code,
the same seed gave −4 on τ=0.5. Confirmed: single-seed results aren't
representative.

## Why ILS underperforms despite mean +19

Looking at the seed=42 unrestricted-ILS log (the original validation run):
- Kicks fire when SA hits `consecutive_no_improvement >= plateau_threshold`
- By that point, SA is on the small-improvement tail (+1-3 per round)
- 25% global ruin sets back ~250 buildings; recovery would need many
  rounds at +1-3/round
- Per-tile budget at this stage is already squeezed (1.0s/tile typical)
- Recovery rounds typically cannot match pre-kick best within remaining budget
- Pre-kick best is preserved (no hard regression) — but the kick + recovery
  rounds are wasted time that could have been more SA on the prior basin

Occasionally (~1/5 seeds) the kick lands in a much better basin and the
recovery beats pre-kick best by 100+. The expected value is barely
positive but the variance is too high for it to be a reliable default.

## Decision

**Closing PR #100 unmerged.** The mean +19 is too small relative to
std=111 to be confidently better than no-ILS. The N-way multi-seed
merge (PR #99, +285 over single-seed mean) is the much better lever
for basin diversity.

## Future revisit (if time)

Possible refinements that might clarify the signal:
1. Smarter kick timing: only fire when remaining budget is at least 5×
   the typical round duration (currently min `45s.max(per_tile_budget *
   (plateau_threshold + 1))`). The current floor passes too readily.
2. Smarter ruin: instead of random 25%, pick antennas with the lowest
   marginal contribution (LNS-style), so the recovery has less to redo.
3. Multi-engine merge (PR #99's `multi_engine_merge.sh` pattern):
   run with-ILS and without-ILS concurrently, merge per-cell. Captures
   the +131 outliers without the −100 risk.

The ILS code (commits on branch `ils-kick-apr27`) is preserved in PR
history if anyone wants to revisit.
