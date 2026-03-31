#!/bin/bash
# GIS Cup 2026 — Automated Benchmark Suite
# Run before every merge to master.
# Compares current solver against stored baseline and flags regressions.
#
# Usage:
#   bash scripts/benchmark.sh              # default: 120s per dataset
#   bash scripts/benchmark.sh --budget 300 # thorough: 300s per dataset
#   bash scripts/benchmark.sh --quick      # skip 10K datasets, 60s budget

set -e
export PATH="/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin:/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
RESULTS_DIR="$PROJECT_DIR/data/benchmarks/results"
BASELINE="$RESULTS_DIR/baseline.tsv"
CURRENT="$RESULTS_DIR/current.tsv"
BUDGET=120
QUICK=0

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --budget) BUDGET="$2"; shift 2 ;;
        --quick)  QUICK=1; BUDGET=60; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "$RESULTS_DIR"

# Build
echo "Building release..."
cd "$PROJECT_DIR"
cargo build --release 2>&1 | tail -2

# Dataset configurations: name:path:tau_values:k_values
DATASETS=(
    "100_sparse:data/sweep_benchmarks/sweep_100_sparse.json:0.3,0.5,0.7:5,50,200"
    "100_dense:data/sweep_benchmarks/sweep_100_dense.json:0.3,0.5,0.7:5,50,200"
    "500_sparse:data/sweep_benchmarks/sweep_500_sparse.json:0.3,0.5,0.7:5,50,200"
    "500_dense:data/sweep_benchmarks/sweep_500_dense.json:0.3,0.5,0.7:5,50,200"
    "1K_sparse:data/sweep_benchmarks/sweep_1000_sparse.json:0.3,0.5,0.7:5,50,200"
    "1K_dense:data/sweep_benchmarks/sweep_1000_dense.json:0.3,0.5,0.7:5,50,200"
)

if [ "$QUICK" -eq 0 ]; then
    DATASETS+=(
        "10K_sparse:data/sweep_benchmarks/sweep_10000_sparse.json:0.3,0.5,0.7:50,200"
        "10K_dense:data/sweep_benchmarks/sweep_10000_dense.json:0.3,0.5,0.7:50,200"
    )
fi

echo ""
echo "Running benchmarks (budget=${BUDGET}s per dataset, ${#DATASETS[@]} datasets)..."
echo ""

# TSV header
printf "dataset\ttau\tk\tgreedy\tfinal\ttotal\tpct\ttime_s\n" > "$CURRENT"

TOTAL_START=$SECONDS

for entry in "${DATASETS[@]}"; do
    IFS=':' read -r name path taus ks <<< "$entry"

    if [ ! -f "$PROJECT_DIR/$path" ]; then
        echo "  SKIP: $path not found"
        continue
    fi

    echo -n "  $name... "
    DS_START=$SECONDS

    # Run solver, capture combined stdout+stderr
    output=$(RUST_LOG=warn "$SOLVER" \
        --input "$PROJECT_DIR/$path" \
        --output /dev/null \
        --tau "$taus" --k "$ks" \
        --spacing 5.0 \
        --time-budget "$BUDGET" \
        2>&1) || true

    DS_ELAPSED=$((SECONDS - DS_START))
    echo "${DS_ELAPSED}s"

    # Parse result lines from the Unicode table using python3.
    # Each result line looks like:
    #   ║  τ=0.3 k=50 ║     ║   10000  ║   10000  ║  10000/10000 (100.0%)  SA:    — ║  ║
    # Parse with python3.  PYTHONUTF8=1 avoids cp1252 encoding issues on Windows.
    CURRENT_WIN=$(cygpath -w "$CURRENT")
    echo "$output" | PYTHONUTF8=1 python3 "$SCRIPT_DIR/_parse_results.py" \
        "$name" "$DS_ELAPSED" "$CURRENT_WIN"
done

TOTAL_ELAPSED=$((SECONDS - TOTAL_START))

echo ""
echo "================================================================"
echo "  RESULTS  (total wall time: ${TOTAL_ELAPSED}s)"
echo "================================================================"
echo ""

# Print current results as a table
printf "%-12s %5s %5s %8s %8s %8s %7s %6s\n" \
    "Dataset" "tau" "k" "Greedy" "Final" "Total" "%" "Time"
printf "%-12s %5s %5s %8s %8s %8s %7s %6s\n" \
    "------------" "-----" "-----" "--------" "--------" "--------" "-------" "------"
while IFS=$'\t' read -r ds tau k greedy final total pct time_s; do
    [ "$ds" = "dataset" ] && continue
    printf "%-12s %5s %5s %8s %8s %8s %6s%% %5ss\n" \
        "$ds" "$tau" "$k" "$greedy" "$final" "$total" "$pct" "$time_s"
done < "$CURRENT"

# Compare against baseline if it exists
BASELINE_WIN=$(cygpath -w "$BASELINE")
CURRENT_WIN=$(cygpath -w "$CURRENT")
if [ -f "$BASELINE" ]; then
    echo ""
    echo "================================================================"
    echo "  COMPARISON vs BASELINE"
    echo "================================================================"
    echo ""

    PYTHONUTF8=1 python3 "$SCRIPT_DIR/_compare_baseline.py" "$CURRENT_WIN" "$BASELINE_WIN" \
        && compare_ok=1 || compare_ok=0

    if [ "$compare_ok" -eq 0 ]; then
        echo ""
        echo "  Review regressions before merging!"
    fi
else
    echo ""
    echo "(No baseline found -- saving current run as initial baseline)"
fi

# Save current as new baseline
cp "$CURRENT" "$BASELINE"
echo ""
echo "Baseline updated: $BASELINE"
echo "Done."
