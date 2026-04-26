#!/usr/bin/env bash
# Multi-seed A/B for --dynamic-budget vs static.
# 3 seeds × 2 variants × 1800s = 6 runs, ~4 hours wallclock.
#
# Output: data/competition/results/multiseed/seed{S}_{variant}.{txt,log}
# Plus: data/competition/results/multiseed/summary.tsv

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
DATASET="$PROJECT_DIR/data/competition/sample.geojson"
OUTDIR="$PROJECT_DIR/data/competition/results/multiseed"
mkdir -p "$OUTDIR"

SEEDS=(1 42 1234 2 3 7 100 200 500 999 2024 5000 9999)
BUDGET=1800
TAUS="0.25,0.5,0.75"
KS="50,500,1000"

run_one() {
    local seed=$1
    local variant=$2  # "static" or "dynamic"
    local txt="$OUTDIR/seed${seed}_${variant}.txt"
    local log="$OUTDIR/seed${seed}_${variant}.log"

    if [ -f "$txt" ]; then
        echo "  [skip] seed=$seed $variant (cached)" >&2
        return 0
    fi

    # Pass explicit value: clap action=Set requires =VALUE form.
    # Without an explicit value the static runs would inherit the default
    # (true) and silently run as dynamic.
    local flag_val
    if [ "$variant" = "dynamic" ]; then
        flag_val="true"
    else
        flag_val="false"
    fi

    echo "  [run] seed=$seed $variant ..." >&2
    local start=$(date +%s)
    "$SOLVER" --input "$DATASET" --output "$txt" \
        --tau "$TAUS" --k "$KS" \
        --time-budget "$BUDGET" --auto --seed "$seed" \
        --dynamic-budget="$flag_val" \
        > "$log" 2>&1 || echo "    SOLVER FAILED" >&2
    local end=$(date +%s)
    echo "    finished in $((end - start))s" >&2
}

for seed in "${SEEDS[@]}"; do
    run_one "$seed" static
    run_one "$seed" dynamic
done

# Aggregate results into a TSV
py -c "
import sys, glob, re

print('seed\tvariant\ttotal\tt0.25_50\tt0.25_500\tt0.25_1000\tt0.5_50\tt0.5_500\tt0.5_1000\tt0.75_50\tt0.75_500\tt0.75_1000')

for log in sorted(glob.glob('$OUTDIR/seed*.log')):
    name = log.split('/')[-1].replace('.log','')
    parts = name.split('_')
    seed = parts[0].replace('seed','')
    variant = parts[1]
    cells = {}
    with open(log, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('RESULT'):
                m = re.match(r'RESULT tau=([\d.]+) k=(\d+) final=(\d+)', line)
                if m:
                    cells[(m.group(1), m.group(2))] = int(m.group(3))
    total = sum(cells.values())
    cell_keys = [('0.25','50'),('0.25','500'),('0.25','1000'),
                 ('0.5','50'),('0.5','500'),('0.5','1000'),
                 ('0.75','50'),('0.75','500'),('0.75','1000')]
    cell_strs = [str(cells.get(k, '')) for k in cell_keys]
    print(f'{seed}\t{variant}\t{total}\t' + '\t'.join(cell_strs))
" > "$OUTDIR/summary.tsv"

cat "$OUTDIR/summary.tsv"
echo "=== done ===" >&2
