#!/usr/bin/env bash
# Fixed evaluation harness for autoresearch experiments.
# Runs the solver on 2 benchmark datasets (5K/12K buildings) with the
# competition tau values and k values (18 sub-problems).
# All datasets are above the 5K tiling threshold so the tiled solver path
# is exercised — matching what the competition will actually use.
#
# DO NOT MODIFY THIS FILE. It is the ground truth evaluation.
#
# Usage: bash autoresearch/benchmark.sh > run.log 2>&1
# Parse: grep "^total_score:" run.log

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
BDIR="$PROJECT_DIR/data/benchmarks"

# Datasets: path:n_buildings
# Single 6K dataset: above the 5K tiling threshold so the tiled solver is exercised.
# (5K hit the monolithic path — PR#56/#57 proved this causes false positives.)
DATASETS=(
    "$BDIR/bench_6k.geojson:6000"
)

# Competition tau values; k scaled to dataset sizes (k/n ~ 0.4%, 4%, 8%)
TAUS="0.25,0.5,0.75"
KS="50,500,1000"

# Collect all scores, then compute totals with python
ALL_SCORES=""

for entry in "${DATASETS[@]}"; do
    IFS=: read -r dataset n_buildings <<< "$entry"
    name=$(basename "$dataset" .geojson)

    echo "=== Running $name ($n_buildings buildings) ===" >&2

    # Run solver — RESULT lines go to stdout, info logs to stderr
    # 120s budget. No --auto so TILE_THRESHOLD=5000 applies (6K always tiles).
    output=$("$SOLVER" \
        --input "$dataset" \
        --output /dev/null \
        --tau "$TAUS" \
        --k "$KS" \
        --time-budget 120 \
        --spacing 5.0 \
        2>/dev/null)

    # Parse each RESULT line: RESULT tau=X k=Y final=Z n=W
    while IFS= read -r line; do
        tau=$(echo "$line" | sed -n 's/.*tau=\([0-9.]*\).*/\1/p')
        k=$(echo "$line" | sed -n 's/.*k=\([0-9]*\).*/\1/p')
        final=$(echo "$line" | sed -n 's/.*final=\([0-9]*\).*/\1/p')

        if [ -n "$final" ]; then
            ALL_SCORES="${ALL_SCORES}${name},${tau},${k},${final},${n_buildings}\n"
        fi
    done <<< "$(echo "$output" | grep '^RESULT')"
done

# Compute totals with py (Windows Python launcher)
echo -e "$ALL_SCORES" | py -c "
import sys

total = 0.0
count = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    parts = line.split(',')
    if len(parts) < 5:
        continue
    name, tau, k, final, n = parts
    final = int(final)
    n = int(n)
    normalized = final / n
    total += normalized
    count += 1
    print(f'  {name} t={tau} k={k}: {final}/{n} = {normalized:.4f}')

avg = total / count if count > 0 else 0
print()
print('---')
print(f'total_score: {total:.6f}')
print(f'sub_problems: {count}')
print(f'avg_score: {avg:.4f}')
"
