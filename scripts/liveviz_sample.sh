#!/usr/bin/env bash
# Launch the solver with --live-viz on the official GIS Cup sample dataset.
#
# Defaults match what we'd actually run on competition day:
#   - input: data/competition/sample.geojson
#   - τ: 0.5 (single tau for live viz; switch with --tau)
#   - k: 500 (mid-range competition k value)
#   - time-budget: 600s (10 min)
#   - --auto for auto-tuned parameters
#
# Usage:
#   bash scripts/liveviz_sample.sh                       # defaults
#   bash scripts/liveviz_sample.sh --tau 0.75 --k 1000   # hardest sub-problem
#   bash scripts/liveviz_sample.sh --port 8080           # custom port

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"

DATASET="$PROJECT_DIR/data/competition/sample.geojson"
TAU="0.5"
K="500"
BUDGET=600
PORT=9876
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input) DATASET="$2"; shift 2 ;;
    --tau) TAU="$2"; shift 2 ;;
    --k) K="$2"; shift 2 ;;
    --budget) BUDGET="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--tau T] [--k K] [--budget S] [--port P]"
      echo "       [--input DATASET]"
      echo ""
      echo "Defaults: tau=$TAU, k=$K, budget=${BUDGET}s, port=$PORT"
      echo "Dataset:  $DATASET"
      exit 0
      ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [ ! -f "$DATASET" ]; then
  echo "ERROR: dataset not found at $DATASET" >&2
  echo "Download with:" >&2
  echo "  curl -fsSL -o data/competition/sample.geojson \\" >&2
  echo "    https://sigspatial2026.sigspatial.org/img/GIS-cup-sample-dataset.geojson" >&2
  exit 1
fi

echo "Building release..."
(cd "$PROJECT_DIR" && cargo build --release --bin giscup-2026) 2>&1 | tail -2

echo ""
echo "Live viz: http://localhost:${PORT}/"
echo "  τ=$TAU, k=$K, budget=${BUDGET}s, dataset=$(basename "$DATASET")"
echo ""

mkdir -p "$PROJECT_DIR/data/competition/results"
RUST_LOG=info "$SOLVER" \
  --input "$DATASET" \
  --output "$PROJECT_DIR/data/competition/results/liveviz_sample.txt" \
  --tau "$TAU" \
  --k "$K" \
  --time-budget "$BUDGET" \
  --auto \
  --live-viz "$PORT" \
  "${EXTRA_ARGS[@]}"
