#!/usr/bin/env bash
# Multi-seed validation of the hybrid runner.
#
# Reuses the tiled results from data/competition/results/multiseed/
# (which were collected with --dynamic-budget=true), runs mono-k=50 for
# each seed, merges, and reports per-seed totals.

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
DATASET="$PROJECT_DIR/data/competition/sample.geojson"
TILED_DIR="$PROJECT_DIR/data/competition/results/multiseed"
OUTDIR="$PROJECT_DIR/data/competition/results/multiseed_hybrid"
mkdir -p "$OUTDIR"

# Same seeds as the tiled multi-seed run
SEEDS=(1 42 1234 2 3 7 100 200 500 999 2024 5000 9999)
BUDGET=600  # mono budget for k=50-only run

run_mono_k50() {
    local seed=$1
    local out="$OUTDIR/mono_seed${seed}.txt"
    local log="$OUTDIR/mono_seed${seed}.log"

    if [ -f "$out" ]; then
        echo "  [skip] mono seed=$seed (cached)" >&2
        return 0
    fi

    echo "  [run] mono k=50 seed=$seed budget=${BUDGET}s ..." >&2
    local start=$(date +%s)
    "$SOLVER" --input "$DATASET" --output "$out" \
        --tau 0.25,0.5,0.75 --k 50 \
        --time-budget "$BUDGET" --auto --seed "$seed" \
        --tile-threshold 18446744073709551615 \
        --dynamic-budget=true \
        > "$log" 2>&1 || echo "    SOLVER FAILED" >&2
    local end=$(date +%s)
    echo "    finished in $((end - start))s" >&2
}

merge_for_seed() {
    local seed=$1
    local tiled="$TILED_DIR/seed${seed}_dynamic.txt"
    local mono="$OUTDIR/mono_seed${seed}.txt"
    local hybrid="$OUTDIR/hybrid_seed${seed}.txt"

    if [ ! -f "$tiled" ]; then
        echo "  [skip merge] no tiled file for seed=$seed" >&2
        return 0
    fi
    if [ ! -f "$mono" ]; then
        echo "  [skip merge] no mono file for seed=$seed" >&2
        return 0
    fi

    PYTHONIOENCODING=utf-8 py "$SCRIPT_DIR/merge_submissions.py" \
        "$tiled" "$mono" "$hybrid" > "$OUTDIR/merge_seed${seed}.log" 2>&1
}

for seed in "${SEEDS[@]}"; do
    run_mono_k50 "$seed"
    merge_for_seed "$seed"
done

echo "" >&2
echo "=== summary ===" >&2

PYTHONIOENCODING=utf-8 py "$SCRIPT_DIR/analyze_hybrid_multiseed.py"
