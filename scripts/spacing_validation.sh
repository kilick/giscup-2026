#!/usr/bin/env bash
# Multi-seed validation of the spacing finding.
#
# Question: is the +1.4% gain on extreme_density at 2m vs 5m a real signal,
# or just seed noise? Run 5 seeds × 3 spacings × 2 datasets, 120s budget,
# at the τ value where each dataset shows headroom.

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

BIN=./target/release/giscup-2026
OUTDIR=data/experiments/spacing_validation
mkdir -p "$OUTDIR"

CSV="$OUTDIR/results.csv"
echo "dataset,spacing,tau,seed,n_candidates,greedy,final,total,percent,wall_s,sa_iters" > "$CSV"

declare -a CASES=(
  "extreme_density 0.7 50"
  "corridor_bench_1k 0.7 50"
)
SPACINGS=(5.0 2.0 1.0)
SEEDS=(1 2 3)
TIME_BUDGET=60
MAX_CANDS=10000000

run_one() {
  local dataset="$1" tau="$2" k="$3" spacing="$4" seed="$5"
  local logfile="$OUTDIR/${dataset}_s${spacing}_t${tau}_seed${seed}.log"
  local subfile="$OUTDIR/${dataset}_s${spacing}_t${tau}_seed${seed}.txt"

  printf "  → %-22s s=%-4s t=%s seed=%s ... " "$dataset" "$spacing" "$tau" "$seed" >&2
  local start=$(date +%s)
  RUST_LOG=info "$BIN" \
    --input "data/benchmarks/${dataset}.json" \
    --output "$subfile" \
    --tau "$tau" \
    --k "$k" \
    --spacing "$spacing" \
    --seed "$seed" \
    --time-budget "$TIME_BUDGET" \
    --max-candidates "$MAX_CANDS" \
    > "$logfile" 2>&1
  local rc=$?
  local end=$(date +%s)
  local wall=$((end - start))

  if [ $rc -ne 0 ]; then
    echo "FAIL" >&2
    echo "${dataset},${spacing},${tau},${seed},,,,,FAIL,${wall}," >> "$CSV"
    return
  fi

  # Count actual candidates from "evaluating all N candidates" line
  local n_cands=$(grep -oE 'evaluating all [0-9]+ candidates' "$logfile" | head -1 | grep -oE '[0-9]+' | head -1)
  if [ -z "$n_cands" ]; then
    n_cands=$(grep -oE 'Precomputing visibility table: [0-9]+ candidates' "$logfile" | tail -1 | grep -oE '[0-9]+' | head -1)
  fi

  local row=$(grep -E "τ=${tau}.*k=${k}" "$logfile" | tail -1)
  local greedy=$(echo "$row" | awk -F'║' '{gsub(/ /,"",$4); print $4}')
  local final=$(echo "$row" | awk -F'║' '{gsub(/ /,"",$5); print $5}')
  local serv_total=$(echo "$row" | grep -oE '[0-9]+/[0-9]+')
  local total=$(echo "$serv_total" | cut -d/ -f2)
  local percent=$(echo "$row" | grep -oE '\([0-9.]+%\)' | tr -d '()%')
  local sa_iters=$(grep -oE 'SA-timed complete: [0-9]+ iters' "$logfile" | tail -1 | grep -oE '[0-9]+' | head -1)

  printf "final=%s/%s (%s%%) cands=%s wall=%ds\n" \
    "${final:-?}" "${total:-?}" "${percent:-?}" "${n_cands:-?}" "$wall" >&2
  echo "${dataset},${spacing},${tau},${seed},${n_cands},${greedy},${final},${total},${percent},${wall},${sa_iters}" >> "$CSV"
}

echo "Spacing validation starting at $(date)" >&2
echo "  time_budget=${TIME_BUDGET}s, k=50, multi-seed" >&2

for case in "${CASES[@]}"; do
  read -r dataset tau k <<< "$case"
  echo "" >&2
  echo "Dataset: $dataset (τ=$tau, k=$k)" >&2
  for spacing in "${SPACINGS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_one "$dataset" "$tau" "$k" "$spacing" "$seed"
    done
  done
done

echo "" >&2
echo "Done at $(date). Results: $CSV" >&2
