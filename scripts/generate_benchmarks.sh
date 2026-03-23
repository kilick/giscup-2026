#!/usr/bin/env bash
# Generate a fixed set of benchmark datasets that emulate possible competition
# scenarios. These are deterministic (seeded) and should NOT be regenerated —
# they serve as a stable baseline for measuring accuracy and latency across
# code changes.
#
# Usage: bash scripts/generate_benchmarks.sh
# Output: data/benchmarks/ directory with datasets and a manifest

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$PROJECT_DIR/data/benchmarks"
GEN="$PROJECT_DIR/target/release/gen_dataset"

mkdir -p "$OUT_DIR"

# Build generator
echo "Building release..."
cd "$PROJECT_DIR"
cargo build --release --bin gen_dataset 2>&1 | tail -1

echo ""
echo "=============================================="
echo "  Generating Fixed Benchmark Datasets"
echo "=============================================="
echo ""

# Dataset configurations designed to cover a range of competition-like scenarios:
#
# 1. Tiny: fast sanity check (should be trivial to solve)
# 2-3. Small: moderate density, tests basic greedy
# 4-5. Medium: 200-300 buildings, moderate to dense — tests lazy greedy
# 6-7. Large: 500 buildings, sparse to dense — tests scaling
# 8. Very large: 750 buildings — stress test for competition upper bound
# 9-10. Extreme density: many buildings in small area — tests occlusion handling
#
# Each uses a fixed seed for reproducibility.

configs=(
    # name                  num_buildings area   min_size max_size seed
    "tiny_sanity            20            400    8        20       100"
    "small_sparse           50            800    10       25       101"
    "small_dense            50            400    8        20       102"
    "medium_sparse          200           1500   10       30       103"
    "medium_dense           200           800    8        25       104"
    "medium_mixed           300           1200   8        30       105"
    "large_sparse           500           2500   10       35       106"
    "large_dense            500           1500   8        25       107"
    "very_large             750           2500   8        30       108"
    "extreme_density        300           600    6        18       109"
)

# Write manifest header
MANIFEST="$OUT_DIR/manifest.csv"
echo "name,num_buildings,area,min_size,max_size,seed,file" > "$MANIFEST"

for config in "${configs[@]}"; do
    read -r name n area min_sz max_sz seed <<< "$config"
    outfile="$OUT_DIR/${name}.json"

    echo -n "  $name (n=$n, area=$area, sizes=$min_sz-$max_sz, seed=$seed)... "

    "$GEN" \
        -n "$n" \
        --area "$area" \
        --min-size "$min_sz" \
        --max-size "$max_sz" \
        --seed "$seed" \
        --output "$outfile" 2>&1 | tail -1

    echo "done"

    echo "$name,$n,$area,$min_sz,$max_sz,$seed,$outfile" >> "$MANIFEST"
done

echo ""
echo "=============================================="
echo "  Generated $(echo "${configs[@]}" | wc -w) datasets"
echo "  Manifest: $MANIFEST"
echo "  Directory: $OUT_DIR"
echo "=============================================="
