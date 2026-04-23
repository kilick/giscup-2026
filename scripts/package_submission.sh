#!/usr/bin/env bash
# Package submission zip for GIS Cup 2026.
#
# Creates a zip containing:
#   - SUBMISSION.md (build & run instructions)
#   - src/          (Rust source)
#   - Cargo.toml, Cargo.lock
#   - kernels/      (CUDA source, optional)
#   - submission.txt (the actual solver output; must exist at repo root or be passed in)
#
# Usage:
#   bash scripts/package_submission.sh submission.txt [output_zip]
#
# Example:
#   bash scripts/package_submission.sh submission.txt giscup_2026_submission.zip

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <submission.txt> [output.zip]" >&2
    exit 1
fi

SUBMISSION_TXT="$1"
OUT_ZIP="${2:-giscup_2026_submission.zip}"

if [ ! -f "$SUBMISSION_TXT" ]; then
    echo "ERROR: submission file not found: $SUBMISSION_TXT" >&2
    exit 1
fi

# Basic submission format check: must contain 9 "tau=X k=Y" headers
n_headers=$(grep -c "^tau=" "$SUBMISSION_TXT" || echo 0)
if [ "$n_headers" -ne 9 ]; then
    echo "WARNING: expected 9 sub-problems in submission, got $n_headers" >&2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_DIR"

STAGING=$(mktemp -d)
trap "rm -rf $STAGING" EXIT

echo "Staging to $STAGING ..." >&2

# Copy source tree (no target/, no data/, no .git)
mkdir -p "$STAGING/giscup-2026"
cp -r src "$STAGING/giscup-2026/"
cp Cargo.toml Cargo.lock "$STAGING/giscup-2026/"
cp SUBMISSION.md "$STAGING/giscup-2026/"
if [ -d kernels ]; then
    cp -r kernels "$STAGING/giscup-2026/"
fi
if [ -d benches ]; then
    cp -r benches "$STAGING/giscup-2026/"
fi

# Copy the submission file to the top of the zip (not inside giscup-2026/)
cp "$SUBMISSION_TXT" "$STAGING/submission.txt"

# Create zip
rm -f "$OUT_ZIP"
( cd "$STAGING" && zip -r "$PROJECT_DIR/$OUT_ZIP" submission.txt giscup-2026 >/dev/null )

size=$(du -h "$OUT_ZIP" | cut -f1)
echo "Created $OUT_ZIP ($size)" >&2
echo "Contents:" >&2
unzip -l "$OUT_ZIP" | tail -20 >&2
