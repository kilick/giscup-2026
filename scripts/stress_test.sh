#!/usr/bin/env bash
# Large-dataset stress test: where does the current solver fall over?
#
# Runs the solver on increasingly large datasets with a generous time budget,
# captures: total time, precompute time, peak memory (via /proc/self/status logged
# from the solver if available, else GNU time), final scores per (τ, k) sub-problem.
#
# Goal: identify the dataset size where the current architecture breaks, so we
# know where OptiX needs to rescue us.

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

BIN=./target/release/giscup-2026
OUTDIR=data/experiments/stress
mkdir -p "$OUTDIR"

CSV="$OUTDIR/results.csv"
echo "dataset,n_buildings,tau,k,score,percent,total_s,phase_breakdown" > "$CSV"

# Datasets to test, in increasing order of size
declare -a DATASETS=(
  "data/stress_tests/massive_100k.json 100000"
  "data/stress_tests/stress_200k.json 200000"
  "data/stress_tests/stress_500k.json 500000"
  "data/stress_tests/stress_1m.json 1000000"
)

TIME_BUDGET=300

run_one() {
  local input="$1"
  local n_b="$2"

  if [ ! -f "$input" ]; then
    echo "  SKIP: $input (file does not exist)" >&2
    return
  fi

  local name=$(basename "$input" .json)
  local logfile="$OUTDIR/${name}.log"
  local subfile="$OUTDIR/${name}.txt"

  echo "  Running $input (n=$n_b, ${TIME_BUDGET}s budget) ..." >&2
  local start=$(date +%s)
  RUST_LOG=info "$BIN" \
    --input "$input" \
    --output "$subfile" \
    --tau 0.3,0.5,0.7 \
    --k 50,100,200 \
    --time-budget "$TIME_BUDGET" \
    --auto \
    --profile \
    > "$logfile" 2>&1
  local rc=$?
  local end=$(date +%s)
  local wall=$((end - start))

  if [ $rc -ne 0 ]; then
    echo "    FAIL (rc=$rc) in ${wall}s — see $logfile" >&2
    echo "${name},${n_b},,,,FAIL,${wall}," >> "$CSV"
    return
  fi

  # Extract per-sub-problem scores from results table
  while IFS= read -r row; do
    # Match rows like: ║  τ=0.3 k=50 ║   ... ║  X/Y (Z.Z%) ...
    local tau=$(echo "$row" | grep -oE 'τ=[0-9.]+' | head -1 | tr -d 'τ=')
    local k=$(echo "$row" | grep -oE 'k=[0-9]+' | head -1 | tr -d 'k=')
    local serv_total=$(echo "$row" | grep -oE '[0-9]+/[0-9]+')
    local score=$(echo "$serv_total" | cut -d/ -f1)
    local percent=$(echo "$row" | grep -oE '\([0-9.]+%\)' | tr -d '()%')
    if [ -n "$tau" ] && [ -n "$k" ]; then
      echo "${name},${n_b},${tau},${k},${score},${percent},${wall}," >> "$CSV"
    fi
  done < <(grep -E "τ=[0-9.]+ k=[0-9]+.*[0-9]+/[0-9]+" "$logfile")

  echo "    Done in ${wall}s" >&2
}

echo "Stress test starting at $(date)" >&2
echo "  time_budget=${TIME_BUDGET}s, taus=0.3,0.5,0.7, k=50,100,200, --auto" >&2
echo "" >&2

for ds in "${DATASETS[@]}"; do
  read -r input n_b <<< "$ds"
  run_one "$input" "$n_b"
done

echo "" >&2
echo "Done at $(date). Results in $CSV" >&2
