#!/usr/bin/env bash
# Deep benchmark: generate datasets of varying size and density, solve each,
# collect timing data and hotspot analysis.
#
# Usage: bash scripts/deep_benchmark.sh
# Output: benchmark_results/ directory with CSV summary and per-run logs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="$PROJECT_DIR/benchmark_results"
DATA_DIR="$RESULTS_DIR/datasets"
LOGS_DIR="$RESULTS_DIR/logs"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
GEN="$PROJECT_DIR/target/release/gen_dataset"
CSV="$RESULTS_DIR/summary.csv"

mkdir -p "$DATA_DIR" "$LOGS_DIR"

# Build release if needed
echo "Building release..."
cd "$PROJECT_DIR"
cargo build --release 2>&1 | tail -1

echo ""
echo "=============================================="
echo "  Deep Benchmark — 100 datasets"
echo "=============================================="
echo ""

# CSV header
echo "run,num_buildings,area,label,spacing,greedy_spu,total_time_s" > "$CSV"

RUN=0

# Dataset configurations: (num_buildings, area, label)
configs=(
    "20 500 small_sparse"
    "50 500 small_dense"
    "50 1000 medium_sparse"
    "100 1000 medium_moderate"
    "200 1500 medium_dense"
    "100 500 dense"
    "200 1000 large_moderate"
    "300 1500 large_sparse"
    "500 2000 large"
    "200 800 very_dense"
)

# Generate datasets with different seeds
echo "Generating 100 datasets..."
for config_idx in "${!configs[@]}"; do
    read -r n area label <<< "${configs[$config_idx]}"
    for seed in $(seq 1 10); do
        RUN=$((RUN + 1))
        dataset="$DATA_DIR/${label}_s${seed}.json"
        if [ ! -f "$dataset" ]; then
            "$GEN" -n "$n" --area "$area" --seed "$seed" --output "$dataset" > /dev/null 2>&1
        fi
    done
done
echo "Generated 100 datasets."
echo ""

# Run solver on each dataset
RUN=0
TOTAL_RUNS=100

for config_idx in "${!configs[@]}"; do
    read -r n area label <<< "${configs[$config_idx]}"

    for seed in $(seq 1 10); do
        RUN=$((RUN + 1))
        dataset="$DATA_DIR/${label}_s${seed}.json"
        logfile="$LOGS_DIR/run_${RUN}_${label}_s${seed}.log"
        outfile="$RESULTS_DIR/submission_${RUN}.txt"

        echo -n "[$RUN/$TOTAL_RUNS] $label seed=$seed (n=$n, area=$area)... "

        START_S=$SECONDS

        RUST_LOG=info "$SOLVER" \
            --input "$dataset" \
            --output "$outfile" \
            --tau 0.3,0.5,0.7 \
            --k 50,100,200 \
            --spacing 5.0 \
            --greedy-spu 2.0 \
            --profile \
            > "$logfile" 2>&1

        ELAPSED=$((SECONDS - START_S))

        echo "${ELAPSED}s"

        echo "$RUN,$n,$area,$label,5.0,2.0,$ELAPSED" >> "$CSV"
    done
done

echo ""
echo "=============================================="
echo "  Benchmark Complete"
echo "=============================================="
echo ""
echo "Results: $CSV"
echo ""

# Analyze with python
python3 - "$CSV" "$LOGS_DIR" <<'PYEOF'
import sys, os, re, csv
from collections import defaultdict

csv_path = sys.argv[1]
logs_dir = sys.argv[2]

# Parse CSV
rows = []
with open(csv_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        row['total_time_s'] = float(row['total_time_s'])
        row['num_buildings'] = int(row['num_buildings'])
        row['area'] = int(row['area'])
        rows.append(row)

# Timing by config
print("=== Timing Summary (seconds) ===")
print(f"{'Label':<20} {'N':>5} {'Area':>6} {'Min':>6} {'Avg':>6} {'Max':>6}")
print("-" * 55)
by_label = defaultdict(list)
for r in rows:
    by_label[r['label']].append(r)
for label, group in by_label.items():
    times = [r['total_time_s'] for r in group]
    n = group[0]['num_buildings']
    area = group[0]['area']
    print(f"{label:<20} {n:>5} {area:>6} {min(times):>6.1f} {sum(times)/len(times):>6.1f} {max(times):>6.1f}")

print()

# Parse phase timing from the largest dataset's last log
print("=== Phase Timing Hotspots (largest dataset) ===")
# Find the log for the largest config
largest_logs = sorted(
    [f for f in os.listdir(logs_dir) if f.startswith("run_")],
    key=lambda f: int(f.split("_")[1])
)
if largest_logs:
    last_log = os.path.join(logs_dir, largest_logs[-1])
    with open(last_log) as f:
        content = f.read()
    # Extract phase timing table
    in_table = False
    for line in content.split('\n'):
        if '┌' in line or '├' in line or '│' in line or '└' in line:
            print(line)
            in_table = True
        elif in_table and line.strip() == '':
            break

print()

# Parse service scores from logs
print("=== Service Score Analysis ===")
scores = defaultdict(list)  # (tau, k) -> list of (score, total)
for logf in sorted(os.listdir(logs_dir)):
    if not logf.startswith("run_"):
        continue
    path = os.path.join(logs_dir, logf)
    with open(path) as f:
        for line in f:
            m = re.search(r'Sub-problem \(τ=([0-9.]+), k=(\d+)\): greedy=(\d+)\s+final=(\d+)', line)
            if m:
                tau, k, greedy, final = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
                # Get total buildings from same log
                scores[(tau, k)].append((greedy, final))

print(f"{'Sub-problem':<15} {'Greedy Avg':>10} {'Final Avg':>10} {'SA Gain':>8}")
print("-" * 48)
for (tau, k) in sorted(scores.keys()):
    greedy_avg = sum(g for g, f in scores[(tau, k)]) / len(scores[(tau, k)])
    final_avg = sum(f for g, f in scores[(tau, k)]) / len(scores[(tau, k)])
    gain = final_avg - greedy_avg
    print(f"τ={tau} k={k:<5} {greedy_avg:>10.1f} {final_avg:>10.1f} {gain:>+8.1f}")

print()

# Lazy greedy effectiveness — count re-evaluations
print("=== Lazy Greedy Effectiveness ===")
total_reevals = 0
total_rounds = 0
for logf in sorted(os.listdir(logs_dir)):
    if not logf.startswith("run_"):
        continue
    path = os.path.join(logs_dir, logf)
    with open(path) as f:
        for line in f:
            m = re.search(r'Re-evaluated (\d+) candidates', line)
            if m:
                total_reevals += int(m.group(1))
                total_rounds += 1

if total_rounds > 0:
    print(f"  Total greedy rounds (across all runs): {total_rounds}")
    print(f"  Total re-evaluations: {total_reevals}")
    print(f"  Average re-evals per round: {total_reevals / total_rounds:.1f}")
else:
    print("  No lazy greedy data found in logs")

PYEOF
