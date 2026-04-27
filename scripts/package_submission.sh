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

# Basic submission format check: must contain 9 "(tau, k)" short headers
# (each sub-problem is 3 lines: "(tau, k)", comma-separated antennas,
# comma-separated building IDs; the header line matches ^\([0-9.]+, [0-9]+\)$)
n_headers=$(grep -Ec "^\([0-9.]+, [0-9]+\)$" "$SUBMISSION_TXT" 2>/dev/null | tr -d '\n' || echo 0)
if [ "${n_headers:-0}" != "9" ]; then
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
# Ship the orchestration scripts that produced the submission so the
# judge or reviewer can reproduce. The hybrid runner is the recommended
# competition-day invocation (see SUBMISSION.md).
mkdir -p "$STAGING/giscup-2026/scripts"
cp scripts/hybrid_run.sh "$STAGING/giscup-2026/scripts/"
cp scripts/merge_submissions.py "$STAGING/giscup-2026/scripts/"

# Copy the submission file to the top of the zip (not inside giscup-2026/)
cp "$SUBMISSION_TXT" "$STAGING/submission.txt"

# Create zip. Prefer `zip` if available; fall back to PowerShell Compress-Archive
# (always available on Windows with MSYS2).
rm -f "$OUT_ZIP"
OUT_ZIP_ABS="$PROJECT_DIR/$OUT_ZIP"

if command -v zip >/dev/null 2>&1; then
    ( cd "$STAGING" && zip -r "$OUT_ZIP_ABS" submission.txt giscup-2026 >/dev/null )
else
    echo "zip not found, using PowerShell Compress-Archive..." >&2
    # Convert to Windows path for PowerShell
    STAGING_WIN=$(cygpath -w "$STAGING" 2>/dev/null || echo "$STAGING")
    OUT_WIN=$(cygpath -w "$OUT_ZIP_ABS" 2>/dev/null || echo "$OUT_ZIP_ABS")
    powershell.exe -NoProfile -Command \
        "Compress-Archive -Path '$STAGING_WIN\\submission.txt','$STAGING_WIN\\giscup-2026' -DestinationPath '$OUT_WIN' -Force" \
        >/dev/null 2>&1
fi

if [ ! -f "$OUT_ZIP_ABS" ]; then
    echo "ERROR: zip not created at $OUT_ZIP_ABS" >&2
    exit 1
fi

size=$(du -h "$OUT_ZIP_ABS" | cut -f1)
echo "Created $OUT_ZIP ($size)" >&2
echo "Contents:" >&2
if command -v unzip >/dev/null 2>&1; then
    unzip -l "$OUT_ZIP_ABS" | tail -25 >&2
else
    OUT_WIN=$(cygpath -w "$OUT_ZIP_ABS" 2>/dev/null || echo "$OUT_ZIP_ABS")
    powershell.exe -NoProfile -Command \
        "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
         \$zip = [System.IO.Compression.ZipFile]::OpenRead('$OUT_WIN'); \
         \$zip.Entries | Select-Object FullName,Length,CompressedLength | Format-Table -AutoSize; \
         \$zip.Dispose()" 2>&1 | head -40 >&2
fi
