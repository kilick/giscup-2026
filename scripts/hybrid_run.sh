#!/usr/bin/env bash
# Hybrid runner: tiled for k>=500, monolithic for k=50.
#
# Two solver invocations:
#   1. Standard tiled run (--k 50,500,1000)
#   2. Monolithic-forced run (--k 50, --tile-threshold=MAX)
# Then merge per-cell, taking max(tiled, mono) by serviced count.
#
# Usage:
#   bash scripts/hybrid_run.sh --input PATH --output OUT.txt --time-budget N [--seed S]
#
# Budget split: tiled gets BUDGET, mono-k50 gets BUDGET/3 (only 3 cells, lower-k saturates fast).
# Total wallclock: ~1.4× a single run.

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"

INPUT=""
OUTPUT=""
BUDGET=1800
SEED=""
TAUS="0.25,0.5,0.75"
KS_TILED="50,500,1000"
GPU=""

while [ $# -gt 0 ]; do
    case "$1" in
        --input) INPUT="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --time-budget) BUDGET="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --tau) TAUS="$2"; shift 2 ;;
        --gpu) GPU="--gpu"; shift ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$INPUT" ] || [ -z "$OUTPUT" ]; then
    echo "usage: $0 --input PATH --output PATH --time-budget N [--seed S]" >&2
    exit 1
fi

WORK="${OUTPUT}.hybrid_work"
mkdir -p "$WORK"
TILED_OUT="$WORK/tiled.txt"
MONO_OUT="$WORK/mono_k50.txt"

# Mono budget: 1/3 of total. With only 3 cells (3 tau × k=50), each cell gets
# ~BUDGET/9 vs tiled's ~BUDGET/9 share. Same per-cell time, but mono uses
# its global SA which dominates at k=50.
MONO_BUDGET=$((BUDGET / 3))

SEED_FLAG=""
if [ -n "$SEED" ]; then
    SEED_FLAG="--seed $SEED"
fi

echo "[hybrid] phase 1/2: tiled run (budget=${BUDGET}s, all 9 cells${GPU:+, GPU})" >&2
"$SOLVER" --input "$INPUT" --output "$TILED_OUT" \
    --tau "$TAUS" --k "$KS_TILED" \
    --time-budget "$BUDGET" --auto $SEED_FLAG $GPU \
    > "$WORK/tiled.log" 2>&1

echo "[hybrid] phase 2/2: mono run for k=50 only (budget=${MONO_BUDGET}s${GPU:+, GPU})" >&2
"$SOLVER" --input "$INPUT" --output "$MONO_OUT" \
    --tau "$TAUS" --k 50 \
    --time-budget "$MONO_BUDGET" --auto $SEED_FLAG $GPU \
    --tile-threshold 18446744073709551615 \
    > "$WORK/mono.log" 2>&1

echo "[hybrid] merging per-cell best..." >&2
PYTHONIOENCODING=utf-8 py "$SCRIPT_DIR/merge_submissions.py" \
    "$TILED_OUT" "$MONO_OUT" "$OUTPUT" \
    > "$WORK/merge.log" 2>&1
cat "$WORK/merge.log" >&2

echo "[hybrid] wrote $OUTPUT" >&2
