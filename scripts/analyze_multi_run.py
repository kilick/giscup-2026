"""Analyze multi-run benchmark results.

Reads CELL_SUMMARY lines from data/competition/results/<label>_run*.log
and prints per-cell statistics.  When two labels are given, prints a
comparison table showing whether the difference exceeds the noise floor.

Usage:
  python3 scripts/analyze_multi_run.py <label>           # single-label stats
  python3 scripts/analyze_multi_run.py <ctrl> <test>     # comparison
"""

import math
import re
import statistics
import sys
from pathlib import Path


CELL_RE = re.compile(
    r"CELL_SUMMARY tau=([\d.]+) k=(\d+) greedy=(\d+) sa_best=(\d+) "
    r"phase4_rescued=(\d+) winner=\S+(?: \(no-phase4\))? final=(\d+) "
    r"sa_rounds=(\d+) elapsed=([\d.]+)s"
)


def parse_run(path):
    """Return {(tau, k): (greedy, sa_best, phase4, final, sa_rounds, elapsed)}."""
    cells = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = CELL_RE.search(line)
        if not m:
            continue
        tau, k, greedy, sa_best, phase4, final, sa_rounds, elapsed = m.groups()
        cells[(float(tau), int(k))] = (
            int(greedy), int(sa_best), int(phase4), int(final),
            int(sa_rounds), float(elapsed),
        )
    return cells


def collect(label):
    """Find <label>_run*.log files and parse each."""
    results_dir = Path("data/competition/results")
    runs = []
    for path in sorted(results_dir.glob(f"{label}_run*.log")):
        cells = parse_run(path)
        if cells:
            runs.append((path.stem, cells))
    return runs


def per_cell_stats(runs):
    """Return {(tau, k): {finals: [...], mean, stdev, sa_best_mean, ...}}."""
    if not runs:
        return {}
    keys = sorted(runs[0][1].keys())
    out = {}
    for key in keys:
        finals = [r[1][key][3] for r in runs if key in r[1]]
        sa_bests = [r[1][key][1] for r in runs if key in r[1]]
        elapsed = [r[1][key][5] for r in runs if key in r[1]]
        out[key] = {
            "finals": finals,
            "sa_bests": sa_bests,
            "mean": statistics.mean(finals),
            "stdev": statistics.stdev(finals) if len(finals) >= 2 else 0.0,
            "min": min(finals),
            "max": max(finals),
            "elapsed_mean": statistics.mean(elapsed),
        }
    return out


def fmt_cell(s):
    return f"tau={s[0]:.2f} k={s[1]:<4}"


def single_label_report(label, runs):
    print(f"=== {label}: {len(runs)} run(s) ===")
    print(f"  files: {', '.join(name for name, _ in runs)}")
    print()
    stats = per_cell_stats(runs)
    print(f"  {'cell':<14}{'mean':>10}{'std':>8}{'min':>8}{'max':>8}{'span':>8}{'time':>9}")
    print("  " + "-" * 65)
    total_mean = 0.0
    total_min = 0
    total_max = 0
    for key, st in stats.items():
        span = st["max"] - st["min"]
        print(
            f"  {fmt_cell(key):<14}{st['mean']:>10.1f}{st['stdev']:>8.1f}"
            f"{st['min']:>8}{st['max']:>8}{span:>8}{st['elapsed_mean']:>8.0f}s"
        )
        total_mean += st["mean"]
        total_min += st["min"]
        total_max += st["max"]
    print("  " + "-" * 65)
    print(f"  {'TOTAL':<14}{total_mean:>10.1f}{'':>8}{total_min:>8}{total_max:>8}{total_max - total_min:>8}")
    return stats


def compare(ctrl_label, test_label):
    ctrl_runs = collect(ctrl_label)
    test_runs = collect(test_label)
    if not ctrl_runs:
        sys.exit(f"no logs found for {ctrl_label}")
    if not test_runs:
        sys.exit(f"no logs found for {test_label}")

    ctrl = single_label_report(ctrl_label, ctrl_runs)
    print()
    test = single_label_report(test_label, test_runs)
    print()
    print(f"=== comparison: {test_label} vs {ctrl_label} ===")
    print()
    print(
        f"  {'cell':<14}{'ctrl mean':>11}{'test mean':>11}"
        f"{'Δ mean':>10}{'pooled σ':>11}{'Δ/σ':>8}{'verdict':>10}"
    )
    print("  " + "-" * 76)
    total_ctrl = 0.0
    total_test = 0.0
    for key in ctrl.keys() & test.keys():
        c = ctrl[key]
        t = test[key]
        delta = t["mean"] - c["mean"]
        # Pooled stdev (treating both samples as estimates of the noise floor).
        pooled = math.sqrt((c["stdev"] ** 2 + t["stdev"] ** 2) / 2)
        if pooled > 0:
            z = delta / pooled
            if abs(z) >= 2:
                verdict = "SIGNIF" if z > 0 else "REGRESS"
            elif abs(z) >= 1:
                verdict = "weak"
            else:
                verdict = "noise"
        else:
            z = float("nan")
            verdict = "(no σ)"
        print(
            f"  {fmt_cell(key):<14}{c['mean']:>11.1f}{t['mean']:>11.1f}"
            f"{delta:>+10.1f}{pooled:>11.1f}{z:>+8.2f} {verdict:>9}"
        )
        total_ctrl += c["mean"]
        total_test += t["mean"]
    print("  " + "-" * 76)
    print(
        f"  {'TOTAL':<14}{total_ctrl:>11.1f}{total_test:>11.1f}{total_test - total_ctrl:>+10.1f}"
    )


def main():
    if len(sys.argv) == 2:
        label = sys.argv[1]
        runs = collect(label)
        if not runs:
            sys.exit(f"no logs found for {label}")
        single_label_report(label, runs)
    elif len(sys.argv) == 3:
        compare(sys.argv[1], sys.argv[2])
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
