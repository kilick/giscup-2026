"""Compare current benchmark results against a stored baseline.

Usage: python3 _compare_baseline.py <current.tsv> <baseline.tsv>

Prints a comparison report and exits with code 1 if regressions > 0.
TSV columns: dataset, tau, k, greedy, final, total, pct, time_s
"""

import sys
import csv

REGRESSION_THRESHOLD = -1.0  # flag if pct dropped by more than 1%
IMPROVEMENT_THRESHOLD = 1.0  # highlight if pct improved by more than 1%


def load_tsv(path):
    """Load TSV into a dict keyed by (dataset, tau, k)."""
    results = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row["dataset"], row["tau"], row["k"])
            results[key] = row
    return results


def main():
    current_path = sys.argv[1]
    baseline_path = sys.argv[2]

    current = load_tsv(current_path)
    baseline = load_tsv(baseline_path)

    regressions = 0
    improvements = 0
    unchanged = 0

    for key in sorted(current.keys()):
        ds, tau, k = key
        cur_pct = float(current[key]["pct"])

        if key not in baseline:
            print(f"  NEW: {ds} tau={tau} k={k}: {cur_pct}% (no baseline)")
            continue

        base_pct = float(baseline[key]["pct"])
        diff = cur_pct - base_pct

        if diff < REGRESSION_THRESHOLD:
            print(f"  !! REGRESSION: {ds} tau={tau} k={k}: {base_pct}% -> {cur_pct}% ({diff:+.1f}%)")
            regressions += 1
        elif diff > IMPROVEMENT_THRESHOLD:
            print(f"  ++ IMPROVED:   {ds} tau={tau} k={k}: {base_pct}% -> {cur_pct}% ({diff:+.1f}%)")
            improvements += 1
        else:
            unchanged += 1

    # Check for entries that were in baseline but are missing from current
    missing = set(baseline.keys()) - set(current.keys())
    for key in sorted(missing):
        ds, tau, k = key
        base_pct = float(baseline[key]["pct"])
        print(f"  MISSING: {ds} tau={tau} k={k}: was {base_pct}% (not in current run)")

    print()
    print(f"  Regressions: {regressions} | Improvements: {improvements} | Unchanged: {unchanged}")

    if regressions > 0:
        print()
        print("  !! REGRESSIONS DETECTED -- review before merging!")
        sys.exit(1)
    else:
        print("  No regressions.")
        sys.exit(0)


if __name__ == "__main__":
    main()
