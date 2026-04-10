#!/usr/bin/env bash
# Multi-run benchmark harness — runs the solver N times with different
# `--name` per run, so per-cell variance can be characterized.
#
# Designed for the rapid-iteration use case: test a candidate change by
# running it 3-5 times, compare against 3-5 master baseline runs, and
# decide whether the difference is real or noise.
#
# Usage:
#   bash scripts/multi_run_bench.sh <label> <runs> [--taus ...] [--ks ...] [--budget N]
#
#   <label>   prefix for the run names (e.g. "master", "ws6")
#   <runs>    number of runs (typically 3-5)
#   --taus    comma-separated tau values (default: 0.25,0.5,0.75)
#   --ks      comma-separated k values   (default: 50,500,1000)
#   --budget  per-run time budget seconds (default: 1800)
#
# Output:
#   data/competition/results/<label>_run1.{txt,log}
#   data/competition/results/<label>_run2.{txt,log}
#   ...
#
# After all runs complete, run `scripts/analyze_multi_run.py <label> <other_label>`
# to print the comparison table.

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
DATASET="$PROJECT_DIR/data/competition/sample.geojson"
OUTDIR="$PROJECT_DIR/data/competition/results"

if [ $# -lt 2 ]; then
  echo "Usage: $0 <label> <runs> [--taus ...] [--ks ...] [--budget N]" >&2
  exit 1
fi

LABEL="$1"
RUNS="$2"
shift 2

TAUS="0.25,0.5,0.75"
KS="50,500,1000"
BUDGET=1800

while [[ $# -gt 0 ]]; do
  case "$1" in
    --taus)   TAUS="$2";   shift 2 ;;
    --ks)     KS="$2";     shift 2 ;;
    --budget) BUDGET="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUTDIR"

if [ ! -x "$SOLVER" ]; then
  echo "Solver missing — building..." >&2
  (cd "$PROJECT_DIR" && cargo build --release --bin giscup-2026) || exit 1
fi

echo "Multi-run: $RUNS runs of label '$LABEL'"
echo "  taus=$TAUS  ks=$KS  budget=${BUDGET}s"
echo ""

for ((i=1; i<=RUNS; i++)); do
  NAME="${LABEL}_run${i}"
  SUB="$OUTDIR/${NAME}.txt"
  LOG="$OUTDIR/${NAME}.log"

  echo "[$(date +%H:%M:%S)] run $i/$RUNS: $NAME ..."
  RUST_LOG=info "$SOLVER" \
    --input "$DATASET" \
    --output "$SUB" \
    --tau "$TAUS" \
    --k "$KS" \
    --time-budget "$BUDGET" \
    --auto \
    > "$LOG" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    echo "  rc=$RC — see $LOG" >&2
  else
    echo "  done"
  fi
done

echo ""
echo "All runs complete.  Analyze with:"
echo "  python3 scripts/analyze_multi_run.py $LABEL"
