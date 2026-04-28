"""Per-cell take-max merge across N submission files.

Generalises ``merge_submissions.py`` from 2-way to N-way: for each (tau, k)
sub-problem, pick the elite (file) with the most serviced building IDs.

Different seeds tend to win different cells (basin lottery), so the N-way
max can substantially exceed any single submission. Validated on the
official sample dataset: 13-seed N-way max scores ~+285 buildings over
the per-seed mean and ~+94 over the best single seed.

Usage:
    py scripts/merge_many.py <out.txt> <sub1.txt> <sub2.txt> [...]

Submission format (3 lines per sub-problem):
    (tau, k)
    (x1,y1),(x2,y2),...,(xk,yk)
    building_id1,building_id2,...
"""
import os
import re
import sys


def parse_submission(path):
    """Return dict ``{(tau, k): (header, antennas, ids, num_ids)}``."""
    cells = {}
    with open(path, 'r', encoding='utf-8') as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    i = 0
    while i + 2 < len(lines):
        header = lines[i]
        ants = lines[i + 1]
        ids = lines[i + 2]
        m = re.match(r'\(\s*([\d.]+)\s*,\s*(\d+)\s*\)\s*$', header)
        if not m:
            i += 1
            continue
        tau = m.group(1)
        k = m.group(2)
        n_ids = len([x for x in ids.split(',') if x.strip()])
        cells[(tau, k)] = (header, ants, ids, n_ids)
        i += 3
    return cells


def main():
    if len(sys.argv) < 3:
        print("usage: merge_many.py <out.txt> <sub1.txt> <sub2.txt> [...]",
              file=sys.stderr)
        sys.exit(1)
    out_path = sys.argv[1]
    in_paths = sys.argv[2:]
    parsed = []
    for p in in_paths:
        parsed.append((p, parse_submission(p)))

    all_keys = set()
    for _, d in parsed:
        all_keys.update(d.keys())
    all_keys = sorted(all_keys, key=lambda k: (float(k[0]), int(k[1])))

    out_lines = []
    per_input_total = {p: 0 for p, _ in parsed}
    picked_total = 0
    win_count = {p: 0 for p, _ in parsed}

    print(f"merging {len(in_paths)} submissions -> {out_path}")
    header_files = "  ".join(
        f"{os.path.basename(p)[:14]:>14}" for p, _ in parsed
    )
    print(f"{'cell':>14}  {header_files}  {'pick':>30}")

    for key in all_keys:
        cells = [(p, d.get(key)) for p, d in parsed]
        scores = [(p, c[3] if c else 0) for p, c in cells]
        for p, s in scores:
            per_input_total[p] += s
        best_p, best_n = max(scores, key=lambda x: x[1])
        win_count[best_p] += 1
        chosen = next(c for p, c in cells if p == best_p and c)
        picked_total += chosen[3]
        out_lines.append(chosen[0])
        out_lines.append(chosen[1])
        out_lines.append(chosen[2])
        score_str = "  ".join(f"{s:>14}" for _, s in scores)
        print(f'tau={key[0]:<4} k={key[1]:<4}  {score_str}  '
              f'{os.path.basename(best_p)[:30]:>30}')

    with open(out_path, 'w', encoding='utf-8') as f:
        for line in out_lines:
            f.write(line + '\n')

    print()
    print(f"{'input':>40}  {'total':>7}  {'wins':>4}")
    for p, t in per_input_total.items():
        print(f"{os.path.basename(p)[:40]:>40}  {t:>7}  {win_count[p]:>4}")
    print(f"{'merged total':>40}  {picked_total:>7}")
    best_input = max(per_input_total.values())
    print(f"merged - best single input: {picked_total - best_input:+d}")

if __name__ == '__main__':
    main()
