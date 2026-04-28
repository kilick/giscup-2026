#!/usr/bin/env bash
# Run hybrid_run.sh in parallel on CPU and GPU engines, then merge.
#
# CPU and GPU SA paths are deterministically different (different RNG
# streams, different move-acceptance ordering due to GPU batch=64 vs
# CPU sequential). They get stuck in different basins per cell — same
# basin-lottery effect we exploit cross-seed, but on a single seed.
# Cross-engine per-cell merge typically scores ~+100-130 over the
# best single side (validated on the official sample dataset).
#
# Wallclock = 1× hybrid_run (CPU and GPU run concurrently). Score
# typically beats single-seed hybrid by +100-130 buildings, comparable
# to running 3-5 single-seed hybrids serially.
#
# Usage:
#   bash scripts/multi_engine_merge.sh \
#       --input PATH --output OUT.txt \
#       --time-budget N \
#       [--seed S]
#
# Requires: --features cuda built in ($SOLVER falls back to CPU if no
# CUDA toolchain or driver).

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

INPUT=""
OUTPUT=""
BUDGET=1800
SEED=""

while [ $# -gt 0 ]; do
    case "$1" in
        --input) INPUT="$2"; shift 2 ;;
        --output) OUTPUT="$2"; shift 2 ;;
        --time-budget) BUDGET="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$INPUT" ] || [ -z "$OUTPUT" ]; then
    echo "usage: $0 --input PATH --output PATH --time-budget N [--seed S]" >&2
    exit 1
fi

WORK="${OUTPUT}.engines_work"
mkdir -p "$WORK"
CPU_OUT="$WORK/cpu.txt"
GPU_OUT="$WORK/gpu.txt"

SEED_FLAG=""
if [ -n "$SEED" ]; then
    SEED_FLAG="--seed $SEED"
fi

echo "[multi-engine] launching CPU and GPU hybrid runs in parallel (${BUDGET}s budget each)" >&2

bash "$SCRIPT_DIR/hybrid_run.sh" --input "$INPUT" --output "$CPU_OUT" \
    --time-budget "$BUDGET" $SEED_FLAG \
    > "$WORK/cpu.log" 2>&1 &
cpu_pid=$!

bash "$SCRIPT_DIR/hybrid_run.sh" --input "$INPUT" --output "$GPU_OUT" \
    --time-budget "$BUDGET" $SEED_FLAG --gpu \
    > "$WORK/gpu.log" 2>&1 &
gpu_pid=$!

echo "  CPU pid=$cpu_pid, GPU pid=$gpu_pid" >&2

cpu_ok=1
gpu_ok=1
wait "$cpu_pid" || { echo "  CPU run FAILED" >&2; cpu_ok=0; }
wait "$gpu_pid" || { echo "  GPU run FAILED" >&2; gpu_ok=0; }

submissions=()
if [ "$cpu_ok" = "1" ] && [ -f "$CPU_OUT" ]; then submissions+=("$CPU_OUT"); fi
if [ "$gpu_ok" = "1" ] && [ -f "$GPU_OUT" ]; then submissions+=("$GPU_OUT"); fi

if [ "${#submissions[@]}" -eq 0 ]; then
    echo "ERROR: both engine runs failed" >&2
    exit 1
fi

if [ "${#submissions[@]}" -eq 1 ]; then
    echo "[multi-engine] only one engine succeeded — copying to output" >&2
    cp "${submissions[0]}" "$OUTPUT"
else
    echo "[multi-engine] merging CPU + GPU per-cell -> $OUTPUT" >&2
    PYTHONIOENCODING=utf-8 py "$SCRIPT_DIR/merge_many.py" "$OUTPUT" "${submissions[@]}" \
        > "$WORK/merge.log" 2>&1
    tail -15 "$WORK/merge.log" >&2
fi

echo "[multi-engine] wrote $OUTPUT" >&2
