import re, glob, os, statistics

runs = {}
for log in sorted(glob.glob('data/competition/results/multiseed/seed*.log')):
    name = os.path.basename(log).replace('.log','')
    seed_str, variant = name.rsplit('_', 1)
    seed_str = seed_str.replace('seed','')
    cells = {}
    with open(log,'r',encoding='utf-8',errors='replace') as f:
        for line in f:
            m = re.match(r'RESULT tau=([\d.]+) k=(\d+) final=(\d+)', line)
            if m:
                cells[(m.group(1), m.group(2))] = int(m.group(3))
    runs[(seed_str, variant)] = cells

seeds = sorted(set(k[0] for k in runs), key=lambda s: int(s))
print('seed       static   dynamic   delta')
totals_s, totals_d = [], []
for s in seeds:
    if (s,'static') in runs and (s,'dynamic') in runs:
        ts = sum(runs[(s,'static')].values())
        td = sum(runs[(s,'dynamic')].values())
        totals_s.append(ts); totals_d.append(td)
        sign = '+' if td-ts > 0 else ''
        print(f'{s:>5}    {ts:>6}    {td:>6}   {sign}{td-ts:>5}')
print('-' * 38)
print(f'mean     {statistics.mean(totals_s):>6.0f}    {statistics.mean(totals_d):>6.0f}   {statistics.mean(totals_d)-statistics.mean(totals_s):>+6.1f}')
print(f'std      {statistics.stdev(totals_s):>6.1f}    {statistics.stdev(totals_d):>6.1f}')
print(f'min      {min(totals_s):>6}    {min(totals_d):>6}')
print(f'max      {max(totals_s):>6}    {max(totals_d):>6}')

deltas = [d-s for s,d in zip(totals_s, totals_d)]
print()
print('paired delta stats (dynamic - static):')
print(f'  n          : {len(deltas)}')
print(f'  mean       : {statistics.mean(deltas):+.1f}')
print(f'  std (paired): {statistics.stdev(deltas):.1f}')
print(f'  median     : {statistics.median(deltas):+.0f}')
print(f'  wins       : {sum(1 for d in deltas if d > 0)}/{len(deltas)} seeds')
print(f'  std error  : {statistics.stdev(deltas)/(len(deltas)**0.5):.1f}')
mean_d = statistics.mean(deltas)
se = statistics.stdev(deltas)/(len(deltas)**0.5)
print(f'  95% CI     : [{mean_d - 1.96*se:+.1f}, {mean_d + 1.96*se:+.1f}]')

cell_keys = [('0.25','50'),('0.25','500'),('0.25','1000'),
             ('0.5','50'),('0.5','500'),('0.5','1000'),
             ('0.75','50'),('0.75','500'),('0.75','1000')]
print()
print('per-cell paired delta means:')
print('cell             static  dynamic    delta')
for ck in cell_keys:
    s_vals, d_vals = [], []
    for s in seeds:
        if (s,'static') in runs and (s,'dynamic') in runs:
            s_vals.append(runs[(s,'static')].get(ck, 0))
            d_vals.append(runs[(s,'dynamic')].get(ck, 0))
    cell_deltas = [d-sv for d,sv in zip(d_vals,s_vals)]
    print(f'tau={ck[0]:<4} k={ck[1]:<4}   {statistics.mean(s_vals):>5.0f}    {statistics.mean(d_vals):>5.0f}   {statistics.mean(cell_deltas):>+6.1f}')
