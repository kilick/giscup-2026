#!/usr/bin/env bash
# Fixed evaluation harness for autoresearch experiments.
# Runs the solver on 3 benchmark datasets with k=5,10,25 and tau=0.3,0.5,0.7.
# Outputs a total normalized score (higher = better, max = 27.0).
#
# DO NOT MODIFY THIS FILE. It is the ground truth evaluation.
#
# Usage: bash autoresearch/benchmark.sh > run.log 2>&1
# Parse: grep "^total_score:" run.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
BDIR="$PROJECT_DIR/data/benchmarks"

# Datasets: path:n_buildings
DATASETS=(
    "$BDIR/medium_dense.json:200"
    "$BDIR/large_sparse.json:500"
    "$BDIR/extreme_density.json:300"
)

TAUS="0.3,0.5,0.7"
KS="5,10,25"

# Collect all scores, then compute totals with python
ALL_SCORES=""

for entry in "${DATASETS[@]}"; do
    IFS=: read -r dataset n_buildings <<< "$entry"
    name=$(basename "$dataset" .json)

    # Run solver
    output=$(RUST_LOG=info "$SOLVER" \
        --input "$dataset" \
        --output /dev/null \
        --tau "$TAUS" \
        --k "$KS" \
        --spacing 5.0 \
        2>&1)

    # Parse each Sub-problem line
    while IFS= read -r line; do
        final=$(echo "$line" | sed -n 's/.*final=\([0-9]*\).*/\1/p')
        tau=$(echo "$line" | sed -n 's/.*τ=\([0-9.]*\).*/\1/p')
        k=$(echo "$line" | sed -n 's/.*k=\([0-9]*\)).*/\1/p')

        if [ -n "$final" ]; then
            ALL_SCORES="${ALL_SCORES}${name},${tau},${k},${final},${n_buildings}\n"
        fi
    done <<< "$(echo "$output" | grep 'Sub-problem')"
done

# Compute totals with python
echo -e "$ALL_SCORES" | python3 -c "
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
