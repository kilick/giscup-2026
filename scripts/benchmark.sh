#!/usr/bin/env bash
# GIS Cup 2026 — primary benchmark
#
# Runs the solver against the official sample.geojson with the real
# competition (τ, k) grid and verifies every sub-problem against the
# standalone verify binary.  This is the canonical "is the solver
# improving?" measurement — every change should be evaluated against
# the most recent run of this script.
#
# Usage:
#   bash scripts/benchmark.sh                            # 30 min full sweep
#   bash scripts/benchmark.sh --budget 600               # 10 min sweep
#   bash scripts/benchmark.sh --quick                    # 60s smoke test
#   bash scripts/benchmark.sh --name v3 --taus 0.5 --ks 50  # focused single-cell run
#
# Output:
#   data/competition/results/<name>.{txt,log}    submission + solver log
#   data/competition/results/<name>_verify.txt   standalone verify output
#   data/competition/results/<name>_summary.tsv  parsed per-(τ,k) scores
#
# (τ, k) grid per https://sigspatial2026.sigspatial.org/giscup.html:
#   τ ∈ {0.25, 0.5, 0.75}
#   k ∈ {50, 500, 1000}

set -uo pipefail

export PATH="/c/msys64/mingw64/bin:$HOME/.cargo/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOLVER="$PROJECT_DIR/target/release/giscup-2026"
VERIFIER="$PROJECT_DIR/target/release/verify"

DATASET="$PROJECT_DIR/data/competition/sample.geojson"
TAUS="0.25,0.5,0.75"
KS="50,500,1000"
BUDGET=1800
NAME="sample"
TILE_TARGET=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --budget) BUDGET="$2"; shift 2 ;;
    --quick) BUDGET=60; shift ;;
    --input) DATASET="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --taus) TAUS="$2"; shift 2 ;;
    --ks) KS="$2"; shift 2 ;;
    --tile-target) TILE_TARGET="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--budget SECONDS] [--quick] [--input PATH] [--name LABEL]"
      echo "       [--taus TAU,...] [--ks K,...] [--tile-target N]"
      exit 0
      ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

EXTRA_SOLVER_ARGS=()
if [ -n "$TILE_TARGET" ]; then
  EXTRA_SOLVER_ARGS+=(--tile-target "$TILE_TARGET")
fi

if [ ! -f "$DATASET" ]; then
  echo "ERROR: dataset not found at $DATASET" >&2
  echo "Download with:" >&2
  echo "  curl -fsSL -o data/competition/sample.geojson \\" >&2
  echo "    https://sigspatial2026.sigspatial.org/img/GIS-cup-sample-dataset.geojson" >&2
  exit 1
fi

OUTDIR="$PROJECT_DIR/data/competition/results"
mkdir -p "$OUTDIR"

echo "Building release..."
(cd "$PROJECT_DIR" && cargo build --release --bin giscup-2026 --bin verify) 2>&1 | tail -3

SUB_FILE="$OUTDIR/${NAME}.txt"
LOG_FILE="$OUTDIR/${NAME}.log"
VERIFY_FILE="$OUTDIR/${NAME}_verify.txt"
SUMMARY_FILE="$OUTDIR/${NAME}_summary.tsv"

echo ""
echo "================================================================"
echo "  GIS Cup 2026 — Competition Benchmark"
echo "================================================================"
echo "  Dataset:    $DATASET"
echo "  τ values:   $TAUS"
echo "  k values:   $KS"
echo "  Budget:     ${BUDGET}s ($(( BUDGET / 60 )) min)"
echo "  Output:     $OUTDIR/${NAME}*"
echo ""

START=$(date +%s)
RUST_LOG=info "$SOLVER" \
  --input "$DATASET" \
  --output "$SUB_FILE" \
  --tau "$TAUS" \
  --k "$KS" \
  --time-budget "$BUDGET" \
  --auto \
  --profile \
  "${EXTRA_SOLVER_ARGS[@]}" \
  > "$LOG_FILE" 2>&1
RC=$?
END=$(date +%s)
WALL=$((END - START))

if [ $RC -ne 0 ]; then
  echo "Solver FAILED with rc=$RC after ${WALL}s — see $LOG_FILE" >&2
  exit 1
fi

echo "Solver finished in ${WALL}s. Verifying submission..."

"$VERIFIER" \
  --input "$DATASET" \
  --submission "$SUB_FILE" \
  --tau "$TAUS" \
  --k "$KS" \
  > "$VERIFY_FILE" 2>&1
VRC=$?

# Parse summary from verifier output. Each sub-problem block looks like:
#   ━━━ Sub-problem N of M: τ=0.5, k=50 ━━━
#     Claimed score:  X/N
#     Verified score: Y/N
#     Coverage: Z.Z%
#     PASS: ... | DISCREPANCY: ...
printf "tau\tk\tclaimed\tverified\tn\tcoverage_pct\tresult\n" > "$SUMMARY_FILE"

awk '
  /Sub-problem/ {
    if (tau != "" && claimed != "" && verified != "") {
      pct = (verified + 0) / (n + 0) * 100
      printf "%s\t%s\t%s\t%s\t%s\t%.2f\t%s\n", tau, k, claimed, verified, n, pct, result
    }
    tau=""; k=""; claimed=""; verified=""; n=""; result="?"
    # τ is multi-byte UTF-8 so character offsets are tricky in awk —
    # just match the numeric portion directly.
    if (match($0, /=[0-9]+\.[0-9]+/) > 0) tau = substr($0, RSTART+1, RLENGTH-1)
    if (match($0, /k=[0-9]+/)  > 0)        k   = substr($0, RSTART+2, RLENGTH-2)
  }
  /Claimed score:/ {
    if (match($0, /[0-9]+\/[0-9]+/) > 0) {
      s = substr($0, RSTART, RLENGTH)
      sp = index(s, "/")
      claimed = substr(s, 1, sp-1)
      n = substr(s, sp+1)
    }
  }
  /Verified score:/ {
    if (match($0, /[0-9]+\/[0-9]+/) > 0) {
      s = substr($0, RSTART, RLENGTH)
      sp = index(s, "/")
      verified = substr(s, 1, sp-1)
    }
  }
  /PASS:/ { result = "PASS" }
  /DISCREPANCY:/ { result = "FAIL" }
  END {
    if (tau != "" && claimed != "" && verified != "") {
      pct = (verified + 0) / (n + 0) * 100
      printf "%s\t%s\t%s\t%s\t%s\t%.2f\t%s\n", tau, k, claimed, verified, n, pct, result
    }
  }
' "$VERIFY_FILE" >> "$SUMMARY_FILE"

echo ""
echo "================================================================"
echo "  Results: ${NAME}"
echo "================================================================"
echo ""
printf "%-6s %-6s %10s %10s %8s %s\n" "tau" "k" "claimed" "verified" "%" "result"
printf "%-6s %-6s %10s %10s %8s %s\n" "----" "----" "----------" "----------" "--------" "------"

while IFS=$'\t' read -r tau k claimed verified n pct result; do
  [ "$tau" = "tau" ] && continue
  printf "%-6s %-6s %10s %10s %7s%% %s\n" "$tau" "$k" "$claimed" "$verified" "$pct" "$result"
done < "$SUMMARY_FILE"

total_verified=$(awk -F'\t' 'NR>1 {s+=$4} END {print s+0}' "$SUMMARY_FILE")
fail_count=$(awk -F'\t' 'NR>1 && $7 != "PASS" {c++} END {print c+0}' "$SUMMARY_FILE")

echo ""
echo "Total verified across all sub-problems: $total_verified"
echo "Wall time:                              ${WALL}s ($(( WALL / 60 )) min $(( WALL % 60 )) sec)"

if [ "$fail_count" -gt 0 ]; then
  echo "Verifier failures:                      $fail_count sub-problems"
  echo ""
  echo "WARNING: at least one sub-problem failed verification — see $VERIFY_FILE"
  exit 2
fi

if [ "$VRC" -ne 0 ]; then
  echo "Verifier exited with rc=$VRC — see $VERIFY_FILE"
  exit 2
fi

echo "All sub-problems verified PASS."
