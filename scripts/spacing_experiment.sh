#!/usr/bin/env bash
# Spacing experiment: does finer candidate spacing improve solver scores?
#
# Runs the solver across (dataset × spacing × tau) combinations with a fixed
# time budget and seed. Captures the final score, candidate count, and total
# wall time. Writes a CSV that can be analyzed for trends.
#
# Usage: bash scripts/spacing_experiment.sh

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

BIN=./target/release/giscup-2026
OUTDIR=data/experiments/spacing
mkdir -p "$OUTDIR"

CSV="$OUTDIR/results.csv"
echo "dataset,n_buildings,spacing,tau,k,n_candidates,greedy,final,total,percent,wall_s,sa_iters,precompute_s" > "$CSV"

# (dataset, n_buildings, min_spacing) — datasets where score is < 100% at default spacing
declare -a CASES=(
  "small_dense 50 0.25"
  "medium_dense 200 0.5"
  "extreme_density 300 0.5"
  "large_dense 500 1.0"
  "corridor_bench_1k 1000 1.0"
)

ALL_SPACINGS=(5.0 2.0 1.0 0.5 0.25)
TAUS=(0.5 0.7)
K=50
TIME_BUDGET=45
SEED=42
MAX_CANDS=10000000  # effectively unlimited

run_one() {
  local dataset="$1"
  local n_b="$2"
  local spacing="$3"
  local tau="$4"

  local logfile="$OUTDIR/${dataset}_s${spacing}_t${tau}.log"
  local subfile="$OUTDIR/${dataset}_s${spacing}_t${tau}.txt"

  printf "  → %-22s spacing=%-4s tau=%s ... " "$dataset" "$spacing" "$tau" >&2
  local start=$(date +%s.%N)
  RUST_LOG=info "$BIN" \
    --input "data/benchmarks/${dataset}.json" \
    --output "$subfile" \
    --tau "$tau" \
    --k "$K" \
    --spacing "$spacing" \
    --seed "$SEED" \
    --time-budget "$TIME_BUDGET" \
    --max-candidates "$MAX_CANDS" \
    > "$logfile" 2>&1
  local rc=$?
  local end=$(date +%s.%N)
  local wall=$(echo "$end - $start" | bc -l)

  if [ $rc -ne 0 ]; then
    echo "FAIL (rc=$rc)" >&2
    echo "${dataset},${n_b},${spacing},${tau},${K},,,,,FAIL,${wall},,," >> "$CSV"
    return
  fi

  # Number of candidates from "Generating ... spacing = X.XX" → next line "N candidates x M buildings"
  local n_cands=$(grep -oE 'Precomputing visibility table: [0-9]+ candidates' "$logfile" | tail -1 | grep -oE '[0-9]+' | head -1)

  # Precompute timestamps: from "Precomputing visibility table: N cand" to "Visibility table built"
  local ts_pre_start=$(grep -E 'Precomputing visibility table: [0-9]+' "$logfile" | tail -1 | grep -oE '\[[^Z]*Z' | tr -d '[]Z')
  local ts_pre_end=$(grep -E 'Visibility table built:' "$logfile" | tail -1 | grep -oE '\[[^Z]*Z' | tr -d '[]Z')
  local pre_s=""
  if [ -n "$ts_pre_start" ] && [ -n "$ts_pre_end" ]; then
    pre_s=$(python3 -c "
from datetime import datetime
a=datetime.fromisoformat('$ts_pre_start')
b=datetime.fromisoformat('$ts_pre_end')
print(f'{(b-a).total_seconds():.2f}')
" 2>/dev/null)
  fi

  # Results table row
  local row=$(grep -E "τ=${tau}.*k=${K}" "$logfile" | tail -1)
  local greedy=$(echo "$row" | awk -F'║' '{gsub(/ /,"",$4); print $4}')
  local final=$(echo "$row" | awk -F'║' '{gsub(/ /,"",$5); print $5}')
  local serv_total=$(echo "$row" | grep -oE '[0-9]+/[0-9]+')
  local total=$(echo "$serv_total" | cut -d/ -f2)
  local percent=$(echo "$row" | grep -oE '\([0-9.]+%\)' | tr -d '()%')

  local sa_iters=$(grep -oE 'SA-timed complete: [0-9]+ iters' "$logfile" | tail -1 | grep -oE '[0-9]+' | head -1)

  printf "final=%s/%s (%s%%) cands=%s pre=%ss iters=%s wall=%.0fs\n" \
    "${final:-?}" "${total:-?}" "${percent:-?}" "${n_cands:-?}" "${pre_s:-?}" "${sa_iters:-?}" "${wall}" >&2
  echo "${dataset},${n_b},${spacing},${tau},${K},${n_cands},${greedy},${final},${total},${percent},${wall},${sa_iters},${pre_s}" >> "$CSV"
}

echo "Spacing experiment starting at $(date)" >&2
echo "  time_budget=${TIME_BUDGET}s seed=${SEED} k=${K}" >&2
echo "" >&2

for case in "${CASES[@]}"; do
  read -r dataset n_b min_spacing <<< "$case"
  echo "Dataset: $dataset (n=$n_b)" >&2

  for spacing in "${ALL_SPACINGS[@]}"; do
    if (( $(echo "$spacing < $min_spacing" | bc -l) )); then
      continue
    fi
    for tau in "${TAUS[@]}"; do
      run_one "$dataset" "$n_b" "$spacing" "$tau"
    done
  done
  echo "" >&2
done

echo "Done at $(date). Results in $CSV" >&2
