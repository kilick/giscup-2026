# Team SA (CPU + GPU phase-sync) — tried, no clear lift

## Idea

Run CPU SA and GPU SA concurrently on the same cell with periodic
best-state exchange. Every `team_sa_phase` seconds, both threads check
a shared global-best and restart from it if a peer found better. The
hope: GPU's batch=64 broad exploration and CPU's deeper sequential
exploitation reach different basins; phase-sync lets each engine BUILD
UPON the other's progress mid-cell.

## Validation (seed=42, 3 mono k=50 cells, 600s budget)

| cell | baseline (CPU mono) | team SA mixed* | team SA full** |
|---|---:|---:|---:|
| τ=0.25 k=50 | 2,011 | 2,022 (+11) | 2,022 (+11) |
| τ=0.5 k=50  |   761 |   729 (−32) |   729 (−32) |
| τ=0.75 k=50 |   260 |   268 (+8)  |   266 (+6) |
| **total**   | **3,032** | **3,019 (−13)** | **3,017 (−15)** |

\* "Mixed" = team SA in 30s quick pass + 570s parallel improvement (CPU/GPU separate workers)
\** "Full" = team SA gets 95% of cell budget; no parallel improvement

Both modes regress by similar amounts (−13 to −15). The full-team mode
is no better than mixed despite running team SA for 168s on τ=0.25 vs
only 30s before.

## Why

Looking at every phase log line for τ=0.25 (6 phases, 168s total):

```
[team CPU phase 0] 30s: 1771 (no improvement, peer best=1771)
[team GPU phase 0] 30s: 1771 (no improvement, peer best=1771)
[team CPU phase 1] 30s: 1771 (no improvement, peer best=1771)
[team GPU phase 1] 30s: 1771 (no improvement, peer best=1771)
... (same for phases 2-5) ...
```

Both engines independently reach **exactly the same** score (1771) in
phase 0, and then neither can beat it. Same pattern for τ=0.5 (both at
629) and τ=0.75 (both at 258).

The core problem: **symmetric starting state defeats the team mechanism.**
Both threads start each phase from the SAME `shared_best`, so they
explore the same basin and converge to the same local maximum. There is
no hand-off opportunity because there is no asymmetry between the
engines' search trajectories.

## Why GPU+CPU per-cell *merge* worked but team SA didn't

The validated GPU+CPU merge (PR #99 follow-up) gives ~+98 over best
single side per seed — because it runs each engine for the FULL cell
budget INDEPENDENTLY and then takes per-cell max. The full
independent runs end up in different basins (different RNG paths,
different move-acceptance ordering) and the merge captures that.

Team SA tries to cross-pollinate the two trajectories DURING the run.
But the cross-pollination collapses both trajectories to the same
basin within the first phase, eliminating the very diversity that
makes the post-hoc merge work.

## Three fixes that could rescue this design

The team mechanism would only work if engines **diverged** rather than
synchronized. Three potential redesigns:

1. **Hot-start (no restart from peer)** — each engine maintains its own
   SA state across the cell. Periodically SHARE best-found via channel
   but DO NOT adopt as new starting point. Each engine continues its
   own trajectory; the shared channel just lets the cell return the
   global best at deadline. Preserves trajectory diversity.
   - This is functionally close to "run both engines independently
     for the whole cell + return max" — i.e., the same as the
     post-hoc merge, just with a single combined call.

2. **Asymmetric initialization** — GPU starts each phase from
   `shared_best`, CPU starts from `perturb(shared_best, 10%)`. The
   asymmetry forces them into different basins. Hand-off happens when
   one finds something better.

3. **Different operators** — GPU runs batch-64 random moves, CPU runs
   edge-sliding sequential refinement. Different neighborhood
   structures → different local maxima.

Of these, (1) reduces to the existing CPU+GPU merge architecture.
(2) and (3) are nontrivial re-architectures.

## Decision

Closing branch `team-sa-apr28`. The simple phase-sync design is sound
mechanically (no crashes, no race conditions) but doesn't deliver value
because of the symmetric-state collapse.

The ALREADY SHIPPED `multi_engine_merge.sh` (in PR #99) achieves the
same intent (CPU+GPU diversity) without the architectural complexity:
runs both engines independently for the full cell budget and takes
per-cell max. Validated +98 mean across 3 seeds.

Future work — if revisiting team SA, start with the **hot-start (#1)**
design or **asymmetric init (#2)**. Code on `team-sa-apr28` branch is
preserved as a starting point.
