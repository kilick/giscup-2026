"""Parse CELL_SUMMARY lines from a solver log and emit a summary table.

Each cell in a solver run logs a single `CELL_SUMMARY` line with all the
key metrics (greedy initial score, best SA round score, Phase 4 attempted
score, final winner, score progression across rounds). This script pulls
those lines out and produces:

  1. A per-cell table of (greedy, sa_best, phase4, final, winner, time, sa_rounds)
  2. The score progression per cell so you can see where the SA plateaued
  3. A "phase 4 contribution" rollup — how many cells did Phase 4 actually help?

Usage:
  python3 scripts/parse_search_metrics.py <log_file>
"""

import re
import sys
from pathlib import Path


CELL_RE = re.compile(
    r"CELL_SUMMARY tau=([\d.]+) k=(\d+) greedy=(\d+) sa_best=(\d+) "
    r"phase4_rescued=(\d+) winner=(\S+) final=(\d+) sa_rounds=(\d+) "
    r"elapsed=([\d.]+)s progression=\[(.*?)\]"
)


def parse(path):
    cells = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = CELL_RE.search(line)
        if not m:
            continue
        tau, k, greedy, sa_best, phase4, winner, final, sa_rounds, elapsed, progression = m.groups()
        cells.append({
            "tau": float(tau),
            "k": int(k),
            "greedy": int(greedy),
            "sa_best": int(sa_best),
            "phase4": int(phase4),
            "winner": winner,
            "final": int(final),
            "sa_rounds": int(sa_rounds),
            "elapsed": float(elapsed),
            "progression": progression,
        })
    return cells


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    cells = parse(sys.argv[1])
    if not cells:
        print(f"No CELL_SUMMARY lines found in {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)

    # Per-cell table
    print(f"{'tau':<6}{'k':<6}{'greedy':>8}{'sa_best':>10}{'phase4':>10}{'final':>8}{'winner':>14}{'sa_r':>6}{'time':>8}")
    print("-" * 76)
    for c in cells:
        print(
            f"{c['tau']:<6}{c['k']:<6}{c['greedy']:>8}{c['sa_best']:>10}{c['phase4']:>10}"
            f"{c['final']:>8}{c['winner']:>14}{c['sa_rounds']:>6}{c['elapsed']:>7.0f}s"
        )

    # Score progression
    print("\nScore progression (rescued score per round):")
    for c in cells:
        # Replace the unicode arrow with ASCII so Windows consoles can print it
        ascii_prog = c["progression"].replace("\u2192", "->")
        print(f"  tau={c['tau']:<5} k={c['k']:<5}: {ascii_prog}")

    # SA contribution
    print("\nSA contribution (sa_best - greedy):")
    print(f"{'tau':<6}{'k':<6}{'greedy':>8}{'sa_best':>10}{'sa_gain':>10}{'pct':>8}")
    print("-" * 48)
    for c in cells:
        gain = c["sa_best"] - c["greedy"]
        pct = gain / c["greedy"] * 100 if c["greedy"] > 0 else 0
        print(f"{c['tau']:<6}{c['k']:<6}{c['greedy']:>8}{c['sa_best']:>10}{gain:>+10}{pct:>+7.1f}%")

    # Phase 4 contribution rollup
    p4_wins = sum(1 for c in cells if c["winner"] == "phase4")
    p4_ties = sum(1 for c in cells if c["winner"] == "phase4" and c["phase4"] == c["sa_best"])
    p4_strict_wins = p4_wins - p4_ties
    p4_losses = sum(1 for c in cells if c["winner"] == "best-round")
    p4_loss_total = sum(c["sa_best"] - c["phase4"] for c in cells if c["winner"] == "best-round")
    p4_loss_avg = p4_loss_total / p4_losses if p4_losses else 0
    print(f"\nPhase 4 outcome across {len(cells)} cells:")
    print(f"  strict wins:     {p4_strict_wins}")
    print(f"  ties:            {p4_ties}")
    print(f"  losses:          {p4_losses}")
    if p4_losses:
        print(f"  avg loss when losing: {p4_loss_avg:.1f} buildings")
        print(f"  total loss avoided by fallback: {p4_loss_total} buildings")

    # Totals
    total_greedy = sum(c["greedy"] for c in cells)
    total_sa = sum(c["sa_best"] for c in cells)
    total_p4 = sum(c["phase4"] for c in cells)
    total_final = sum(c["final"] for c in cells)
    total_time = sum(c["elapsed"] for c in cells)
    print(f"\nTotals across {len(cells)} cells:")
    print(f"  greedy:        {total_greedy}")
    print(f"  sa_best:       {total_sa}  ({total_sa - total_greedy:+})")
    print(f"  phase4 (raw):  {total_p4}  ({total_p4 - total_greedy:+} vs greedy, {total_p4 - total_sa:+} vs sa_best)")
    print(f"  final:         {total_final}")
    print(f"  total time:    {total_time:.0f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
