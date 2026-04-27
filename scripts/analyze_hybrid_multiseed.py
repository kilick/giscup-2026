"""Compare hybrid vs tiled-only across multiple seeds.

Reads:
  data/competition/results/multiseed/seed{S}_dynamic.log    (tiled-only)
  data/competition/results/multiseed_hybrid/hybrid_seed{S}.txt  (merged)

Prints per-seed and aggregate stats.
"""
import os
import re
import glob
import statistics
from collections import defaultdict

TILED_DIR = 'data/competition/results/multiseed'
HYBRID_DIR = 'data/competition/results/multiseed_hybrid'

def parse_tiled_log(path):
    """Return {(tau, k): final} from a solver log."""
    cells = {}
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.match(r'RESULT tau=([\d.]+) k=(\d+) final=(\d+)', line)
            if m:
                cells[(m.group(1), m.group(2))] = int(m.group(3))
    return cells

def parse_submission(path):
    """Return {(tau, k): num_serviced_ids}."""
    cells = {}
    with open(path, 'r', encoding='utf-8') as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    i = 0
    while i + 2 < len(lines):
        m = re.match(r'\(\s*([\d.]+)\s*,\s*(\d+)\s*\)\s*$', lines[i])
        if m:
            ids_line = lines[i + 2]
            n = len([x for x in ids_line.split(',') if x.strip()])
            cells[(m.group(1), m.group(2))] = n
            i += 3
        else:
            i += 1
    return cells

# Collect tiled totals from logs (same as previous multi-seed analysis)
tiled = {}
for log in sorted(glob.glob(f'{TILED_DIR}/seed*_dynamic.log')):
    name = os.path.basename(log).replace('.log', '')
    seed = name.split('_')[0].replace('seed', '')
    cells = parse_tiled_log(log)
    if cells:
        tiled[seed] = cells

# Collect hybrid totals from merged submissions
hybrid = {}
for sub in sorted(glob.glob(f'{HYBRID_DIR}/hybrid_seed*.txt')):
    name = os.path.basename(sub).replace('.txt', '')
    seed = name.replace('hybrid_seed', '')
    cells = parse_submission(sub)
    if cells:
        hybrid[seed] = cells

seeds = sorted(set(tiled) & set(hybrid), key=lambda s: int(s))

print(f'seed       tiled    hybrid     delta')
deltas = []
for s in seeds:
    t = sum(tiled[s].values())
    h = sum(hybrid[s].values())
    d = h - t
    deltas.append(d)
    print(f'{s:>5}    {t:>6}    {h:>6}    {d:>+5}')

if not deltas:
    print('no paired data')
    exit(0)

print('-' * 40)
n = len(deltas)
mean = statistics.mean(deltas)
sd = statistics.stdev(deltas) if n > 1 else 0
median = statistics.median(deltas)
wins = sum(1 for d in deltas if d > 0)
se = sd / (n ** 0.5) if n > 1 else 0
print()
print(f'  n          : {n}')
print(f'  mean       : {mean:+.1f}')
print(f'  std (paired): {sd:.1f}')
print(f'  median     : {median:+.0f}')
print(f'  wins       : {wins}/{n} seeds')
print(f'  std error  : {se:.1f}')
if n > 1:
    print(f'  95% CI     : [{mean - 1.96*se:+.1f}, {mean + 1.96*se:+.1f}]')

# Per-cell mean deltas (k=50 only — that's where hybrid acts)
print()
print('per-cell mean deltas:')
print('cell             tiled    hybrid    delta')
all_cells = set()
for s in seeds:
    all_cells.update(tiled[s].keys())
    all_cells.update(hybrid[s].keys())

def k_int(k_str):
    try: return int(k_str)
    except: return 0

for ck in sorted(all_cells, key=lambda c: (float(c[0]), k_int(c[1]))):
    t_vals = [tiled[s].get(ck, 0) for s in seeds]
    h_vals = [hybrid[s].get(ck, 0) for s in seeds]
    cell_deltas = [h - t for h, t in zip(h_vals, t_vals)]
    print(f'tau={ck[0]:<4} k={ck[1]:<4}   {statistics.mean(t_vals):>5.0f}    {statistics.mean(h_vals):>5.0f}   {statistics.mean(cell_deltas):>+6.1f}')
