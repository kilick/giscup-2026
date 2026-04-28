#!/usr/bin/env bash
# Multi-seed hybrid runner with N-way per-cell merge.
#
# Runs ``hybrid_run.sh`` N times with different seeds, then merges the
# resulting submissions cell-by-cell (per-cell take-max). Different seeds
# tend to win different (tau, k) cells (basin lottery on SA), so the merge
# typically scores ~+285 buildings over the per-seed mean and ~+94 over
# the best single seed (validated on the official sample dataset, 13
# seeds).
#
# Usage:
#   bash scripts/multi_seed_merge.sh \
#       --input PATH --output OUT.txt \
#       --time-budget N \
#       [--seeds "42 1234 7 100 999"]   # default: 5 seeds
#
# Wallclock = N * single-hybrid-time. With time-budget=1800 and 5 seeds
# expect ~4.2 hours. Use --seeds to control how many runs.

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

INPUT=""
OUTPUT=""
BUDGET=1800
SEEDS="42 1234 7 100 999"
GPU=""

while [ $# -gt 0 ]; do
    case "$1" in
        --input) INPUT="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --time-budget) BUDGET="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --gpu) GPU="--gpu"; shift ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$INPUT" ] || [ -z "$OUTPUT" ]; then
    echo "usage: $0 --input PATH --output PATH --time-budget N [--seeds \"42 7 999\"]" >&2
    exit 1
fi

WORK="${OUTPUT}.multi_seed_work"
mkdir -p "$WORK"

n_seeds=$(echo "$SEEDS" | wc -w)
echo "[multi-seed] running $n_seeds hybrid passes (${BUDGET}s each, ~${BUDGET}s × $n_seeds wallclock)" >&2

submissions=()
for seed in $SEEDS; do
    out="$WORK/hybrid_seed${seed}.txt"
    if [ -f "$out" ]; then
        echo "  [skip] seed=$seed (cached at $out)" >&2
    else
        echo "  [run] seed=$seed ..." >&2
        bash "$SCRIPT_DIR/hybrid_run.sh" \
            --input "$INPUT" \
            --output "$out" \
            --time-budget "$BUDGET" \
            --seed "$seed" \
            $GPU \
            > "$WORK/seed${seed}.log" 2>&1 || {
                echo "    seed=$seed FAILED — continuing with the rest" >&2
                continue
            }
    fi
    submissions+=("$out")
done

if [ "${#submissions[@]}" -eq 0 ]; then
    echo "ERROR: no successful hybrid runs to merge" >&2
    exit 1
fi

echo "[multi-seed] merging ${#submissions[@]} submissions -> $OUTPUT" >&2
PYTHONIOENCODING=utf-8 py "$SCRIPT_DIR/merge_many.py" "$OUTPUT" "${submissions[@]}" \
    > "$WORK/merge.log" 2>&1
tail -20 "$WORK/merge.log" >&2

echo "[multi-seed] wrote $OUTPUT" >&2
