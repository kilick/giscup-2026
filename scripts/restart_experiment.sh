#!/usr/bin/env bash
# 10× 3-min restart experiment.
#
# Runs the solver 10 times with different seeds (180s budget each),
# then aggregates by picking the per-cell MAX across all 10 runs.
# Total wallclock: ~30 min of solver time + ~10 × ~10s verify overhead.
#
# Compare the aggregated best-of-10 score vs the single 1800s run.
#
# Output:
#   data/competition/restart_exp/run_<seed>.txt   — 10 submissions
#   data/competition/restart_exp/run_<seed>.log   — 10 solver logs
#   data/competition/restart_exp/aggregated.tsv   — per-cell best + which seed won
#   data/competition/restart_exp/summary.txt      — final totals

set -euo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
OUTDIR="$PROJECT_DIR/data/competition/restart_exp"
DATASET="$PROJECT_DIR/data/competition/sample.geojson"

BUDGET_SECS=180
N_RUNS=10

# Starting seed; subsequent runs use seed+1, +2, ... +9.
BASE_SEED=${BASE_SEED:-1}

echo "=== 10× restart experiment: ${N_RUNS} runs × ${BUDGET_SECS}s = ${BUDGET_SECS}0s of solver time ===" >&2

# Run N_RUNS independent solver invocations
for i in $(seq 0 $((N_RUNS - 1))); do
    seed=$((BASE_SEED + i))
    out="$OUTDIR/run_seed${seed}.txt"
    log="$OUTDIR/run_seed${seed}.log"

    if [ -f "$out" ]; then
        echo "  [run $((i+1))/${N_RUNS}] seed=$seed (cached, skipping)" >&2
        continue
    fi

    echo "  [run $((i+1))/${N_RUNS}] seed=$seed, budget=${BUDGET_SECS}s ..." >&2
    start=$(date +%s)
    "$SOLVER" \
        --input "$DATASET" \
        --output "$out" \
        --tau 0.25,0.5,0.75 \
        --k 50,500,1000 \
        --time-budget $BUDGET_SECS \
        --seed "$seed" \
        --auto \
        > "$log" 2>&1 || echo "    SOLVER FAILED (seed=$seed)" >&2
    end=$(date +%s)
    echo "    finished in $((end - start))s" >&2
done

# Aggregate: for each (tau, k) cell, find the run with max serviced count
echo "" >&2
echo "=== Aggregating per-cell best across $N_RUNS runs ===" >&2

# Parse RESULT lines from each log, then aggregate in Python
py_script='
import os, sys, glob

logs = glob.glob(sys.argv[1] + "/run_seed*.log")
# parsed[(tau, k)] = [(seed, final)]
parsed = {}
for logpath in logs:
    seed = int(logpath.rsplit("_seed", 1)[1].split(".log")[0])
    with open(logpath) as f:
        for line in f:
            if not line.startswith("RESULT"):
                continue
            parts = line.strip().split()
            tau = parts[1].split("=")[1]
            k = parts[2].split("=")[1]
            final = int(parts[3].split("=")[1])
            parsed.setdefault((tau, k), []).append((seed, final))

# Per-cell best
total_best = 0
total_single_1800 = 0
total_n = 12860
print("tau\tk\tbest_seed\tbest_final\tall_seeds_finals")
for (tau, k), entries in sorted(parsed.items(), key=lambda x: (float(x[0][0]), int(x[0][1]))):
    entries.sort(key=lambda e: -e[1])
    best_seed, best_final = entries[0]
    all_finals = ",".join(str(f) for _, f in sorted(entries))
    print(f"{tau}\t{k}\t{best_seed}\t{best_final}\t{all_finals}")
    total_best += best_final

print()
print(f"# n_runs: {len(logs)}")
print(f"# dataset_n: {total_n}")
print(f"# total_buildings_best_of_{len(logs)}: {total_best}")
print(f"# total_score_normalized: {total_best / total_n:.6f}  (sum of serviced / n across 9 cells)")
print(f"# avg_score: {total_best / (9 * total_n):.4f}")
'

py -c "$py_script" "$OUTDIR" > "$OUTDIR/aggregated.tsv"

# Print summary
echo "" >&2
cat "$OUTDIR/aggregated.tsv" | tee "$OUTDIR/summary.txt" >&2

echo "" >&2
echo "=== done ===" >&2
