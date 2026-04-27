"""Merge two submission files cell-by-cell, taking the one with more
serviced buildings per (tau, k).

Submission format (3 lines per sub-problem):
    (tau, k)
    (x1,y1),(x2,y2),...,(xk,yk)
    building_id1,building_id2,...
"""
import sys
import re

def parse_submission(path):
    """Return dict {(tau, k): (header, antennas_line, ids_line, num_ids)}."""
    cells = {}
    with open(path, 'r', encoding='utf-8') as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    i = 0
    while i + 2 < len(lines):
        header = lines[i]
        ants = lines[i+1]
        ids = lines[i+2]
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
    if len(sys.argv) != 4:
        print("usage: merge_submissions.py <a.txt> <b.txt> <out.txt>",
              file=sys.stderr)
        sys.exit(1)
    a_path, b_path, out_path = sys.argv[1:]
    a = parse_submission(a_path)
    b = parse_submission(b_path)

    all_keys = sorted(set(a) | set(b),
                      key=lambda k: (float(k[0]), int(k[1])))

    out_lines = []
    a_wins = b_wins = ties = 0
    a_total = b_total = picked_total = 0
    print(f"merging {a_path} + {b_path} -> {out_path}")
    print(f"{'cell':>14}  {'a':>6}  {'b':>6}  {'pick':>4}")
    for key in all_keys:
        ah = a.get(key)
        bh = b.get(key)
        if ah is None and bh is None:
            continue
        an = ah[3] if ah else 0
        bn = bh[3] if bh else 0
        a_total += an
        b_total += bn
        if ah is None:
            chosen = bh; picked = "b"; b_wins += 1
        elif bh is None:
            chosen = ah; picked = "a"; a_wins += 1
        elif bn > an:
            chosen = bh; picked = "b"; b_wins += 1
        elif an > bn:
            chosen = ah; picked = "a"; a_wins += 1
        else:
            chosen = ah; picked = "="; ties += 1
        picked_total += chosen[3]
        out_lines.append(chosen[0])
        out_lines.append(chosen[1])
        out_lines.append(chosen[2])
        print(f'tau={key[0]:<4} k={key[1]:<4}  {an:>6}  {bn:>6}  {picked:>4}')

    with open(out_path, 'w', encoding='utf-8') as f:
        for line in out_lines:
            f.write(line + '\n')

    print()
    print(f"a wins: {a_wins}  b wins: {b_wins}  ties: {ties}")
    print(f"a total: {a_total}  b total: {b_total}  picked total: {picked_total}")
    print(f"hybrid gain over a: {picked_total - a_total:+d}")
    print(f"hybrid gain over b: {picked_total - b_total:+d}")

if __name__ == '__main__':
    main()
