#!/usr/bin/env bash
# A/B: tiled vs monolithic on the same dataset, same seed.
# Uses --tile-threshold to force each path.
#
# Output: data/competition/results/ab_path/{tiled,mono}_seed{S}.{txt,log}

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
DATASET="${DATASET:-$PROJECT_DIR/data/scalability/abtest_4500.geojson}"
OUTDIR="$PROJECT_DIR/data/competition/results/ab_path"
mkdir -p "$OUTDIR"

SEEDS=(1 42 1234)
BUDGET="${BUDGET:-600}"
TAUS="0.25,0.5,0.75"
KS="50,500,1000"

run_one() {
    local seed=$1
    local path=$2  # "tiled" or "mono"
    local txt="$OUTDIR/${path}_seed${seed}.txt"
    local log="$OUTDIR/${path}_seed${seed}.log"

    if [ -f "$txt" ]; then
        echo "  [skip] $path seed=$seed (cached)" >&2
        return 0
    fi

    local threshold
    if [ "$path" = "tiled" ]; then
        threshold=0          # force tiled
    else
        threshold=18446744073709551615   # usize::MAX (force monolithic)
    fi

    echo "  [run] $path seed=$seed budget=${BUDGET}s ..." >&2
    local start=$(date +%s)
    "$SOLVER" --input "$DATASET" --output "$txt" \
        --tau "$TAUS" --k "$KS" \
        --time-budget "$BUDGET" --auto --seed "$seed" \
        --tile-threshold "$threshold" \
        --dynamic-budget=true \
        > "$log" 2>&1 || echo "    SOLVER FAILED" >&2
    local end=$(date +%s)
    echo "    finished in $((end - start))s" >&2
}

for seed in "${SEEDS[@]}"; do
    run_one "$seed" mono
    run_one "$seed" tiled
done

echo "" >&2
echo "=== summary ===" >&2
PYTHONIOENCODING=utf-8 py -c "
import re, glob, statistics, os
runs = {}
for log in sorted(glob.glob('$OUTDIR/*.log')):
    name = os.path.basename(log).replace('.log','')
    path, seed = name.split('_seed')
    cells = {}
    with open(log,'r',encoding='utf-8',errors='replace') as f:
        for line in f:
            m = re.match(r'RESULT tau=([\d.]+) k=(\d+) final=(\d+)', line)
            if m:
                cells[(m.group(1), m.group(2))] = int(m.group(3))
    runs[(seed, path)] = cells
seeds = sorted(set(k[0] for k in runs))
print('seed         mono     tiled    delta')
ms, ts = [], []
for s in seeds:
    if (s,'mono') in runs and (s,'tiled') in runs:
        m = sum(runs[(s,'mono')].values())
        t = sum(runs[(s,'tiled')].values())
        ms.append(m); ts.append(t)
        print(f'{s:>5}      {m:>5}     {t:>5}    {t-m:>+5}')
if ms and ts:
    print('-'*40)
    print(f'mean       {statistics.mean(ms):>5.0f}     {statistics.mean(ts):>5.0f}    {statistics.mean(ts)-statistics.mean(ms):>+5.1f}')
    if len(ms) > 1:
        print(f'std        {statistics.stdev(ms):>5.1f}     {statistics.stdev(ts):>5.1f}')
"
