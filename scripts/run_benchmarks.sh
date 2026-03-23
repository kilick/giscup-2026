#!/usr/bin/env bash
# Run the solver on all fixed benchmark datasets and collect accuracy + timing.
# Produces a CSV summary for easy comparison across code changes.
#
# Usage: bash scripts/run_benchmarks.sh [--no-anneal] [--visualize]
# Output: data/benchmarks/results/summary.csv (and per-run logs)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_DIR="$PROJECT_DIR/data/benchmarks"
RESULTS_DIR="$BENCH_DIR/results"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
CSV="$RESULTS_DIR/summary.csv"

# Parse args
EXTRA_ARGS=""
VISUALIZE=""
for arg in "$@"; do
    case "$arg" in
        --no-anneal) EXTRA_ARGS="$EXTRA_ARGS" ;;  # anneal is now a flag, omit to disable
        --visualize) VISUALIZE="yes" ;;
        *) echo "Unknown arg: $arg"; exit 1 ;;
    esac
done

mkdir -p "$RESULTS_DIR"

# Build release
echo "Building release..."
cd "$PROJECT_DIR"
cargo build --release 2>&1 | tail -1

echo ""
echo "=============================================="
echo "  Running Fixed Benchmarks"
echo "=============================================="
echo ""

# CSV header
echo "name,num_buildings,tau,k,greedy_score,final_score,total_buildings,greedy_time_s,sa_time_s,total_time_s" > "$CSV"

# Read manifest
MANIFEST="$BENCH_DIR/manifest.csv"
if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: No manifest found. Run scripts/generate_benchmarks.sh first."
    exit 1
fi

# Skip header line
tail -n +2 "$MANIFEST" | while IFS=',' read -r name n area min_sz max_sz seed filepath; do
    dataset="$BENCH_DIR/${name}.json"
    if [ ! -f "$dataset" ]; then
        echo "SKIP: $dataset not found"
        continue
    fi

    logfile="$RESULTS_DIR/${name}.log"
    outfile="$RESULTS_DIR/${name}_submission.txt"

    VIS_ARGS=""
    if [ -n "$VISUALIZE" ]; then
        vis_dir="$RESULTS_DIR/vis_${name}"
        mkdir -p "$vis_dir"
        VIS_ARGS="--visualize-dir $vis_dir"
    fi

    echo -n "  $name (n=$n)... "

    START_S=$SECONDS

    RUST_LOG=info "$SOLVER" \
        --input "$dataset" \
        --output "$outfile" \
        --tau 0.3,0.5,0.7 \
        --k 50,100,200 \
        --spacing 5.0 \
        --profile \
        $VIS_ARGS \
        > "$logfile" 2>&1

    ELAPSED=$((SECONDS - START_S))
    echo "${ELAPSED}s"

    # Parse scores from the log
    grep "Sub-problem" "$logfile" | while read -r line; do
        tau=$(echo "$line" | grep -oP 'τ=\K[0-9.]+')
        k=$(echo "$line" | grep -oP 'k=\K[0-9]+')
        greedy=$(echo "$line" | grep -oP 'greedy=\K[0-9]+')
        final=$(echo "$line" | grep -oP 'final=\K[0-9]+')
        echo "$name,$n,$tau,$k,$greedy,$final,$n,,,${ELAPSED}" >> "$CSV"
    done

done

echo ""
echo "=============================================="
echo "  Benchmark Complete"
echo "  Results: $CSV"
echo "=============================================="
echo ""

# Print summary table
if command -v python3 &>/dev/null; then
python3 - "$CSV" <<'PYEOF'
import sys, csv
from collections import defaultdict

rows = []
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        rows.append(row)

if not rows:
    print("No results found")
    sys.exit(0)

print(f"{'Dataset':<22} {'N':>5} {'τ':>5} {'k':>5} {'Greedy':>8} {'Final':>8} {'Score%':>7}")
print("-" * 68)
for r in rows:
    n = int(r['num_buildings'])
    greedy = int(r['greedy_score'])
    final = int(r['final_score'])
    pct = f"{final/n*100:.1f}%"
    print(f"{r['name']:<22} {n:>5} {r['tau']:>5} {r['k']:>5} {greedy:>8} {final:>8} {pct:>7}")

PYEOF
fi
