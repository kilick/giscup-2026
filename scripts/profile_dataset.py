"""Profile a building dataset (GeoJSON or flat-JSON) for sanity-checking the
synthetic generator against the official sample.

Reports counts, vertex distribution, size distribution, and bbox.

Usage:
  python3 scripts/profile_dataset.py <path>
"""

import json
import math
import sys
from collections import Counter


def shoelace_area(ring):
    n = len(ring)
    s = 0.0
    for i in range(n - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    path = sys.argv[1]
    with open(path) as f:
        data = json.load(f)

    # Sniff format
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        rings = []
        for feat in data["features"]:
            coords = feat["geometry"]["coordinates"]
            rings.append(coords[0])
    elif isinstance(data, list):
        rings = [b["coordinates"] for b in data]
        # Append closing dup if missing for fair vertex count comparison
        rings = [
            r + [r[0]] if r[0] != r[-1] else r
            for r in rings
        ]
    else:
        print(f"Unknown format: {type(data)}", file=sys.stderr)
        sys.exit(1)

    n = len(rings)
    print(f"buildings: {n}")

    # Vertex distribution
    vert_counts = Counter(len(r) for r in rings)
    print(f"\nVertex count distribution (incl closing dup):")
    total_unique = sum(vert_counts.values())
    cumulative = 0
    for v in sorted(vert_counts):
        c = vert_counts[v]
        cumulative += c
        pct = c / total_unique * 100
        cum_pct = cumulative / total_unique * 100
        bar = "#" * int(pct / 2)
        print(f"  {v:3d} verts: {c:6d} ({pct:5.1f}%, cum {cum_pct:5.1f}%) {bar}")

    # Bin into shape categories
    rect = vert_counts.get(5, 0)
    l_shape = vert_counts.get(7, 0)
    tu = vert_counts.get(9, 0)
    complex11 = vert_counts.get(11, 0)
    complex_13_19 = sum(c for v, c in vert_counts.items() if 13 <= v <= 19)
    complex_20p = sum(c for v, c in vert_counts.items() if v >= 20)
    print(f"\nShape categories:")
    print(f"  Rectangle (5):  {rect:6d}  ({rect/n*100:5.1f}%)  [sample target 46.2%]")
    print(f"  L-shape   (7):  {l_shape:6d}  ({l_shape/n*100:5.1f}%)  [sample target 24.3%]")
    print(f"  T or U    (9):  {tu:6d}  ({tu/n*100:5.1f}%)  [sample target 17.7%]")
    print(f"  Complex  (11):  {complex11:6d}  ({complex11/n*100:5.1f}%)  [sample target  6.6%]")
    print(f"  Complex (13-19):{complex_13_19:6d}  ({complex_13_19/n*100:5.1f}%)  [sample target  3.9%]")
    print(f"  Complex  (20+): {complex_20p:6d}  ({complex_20p/n*100:5.1f}%)  [sample target  0.7%]")

    # Bbox
    xs = []
    ys = []
    widths = []
    heights = []
    areas = []
    for ring in rings:
        rxs = [p[0] for p in ring]
        rys = [p[1] for p in ring]
        xs.extend(rxs)
        ys.extend(rys)
        widths.append(max(rxs) - min(rxs))
        heights.append(max(rys) - min(rys))
        areas.append(shoelace_area(ring))

    print(f"\nBounding box:")
    print(f"  x: [{min(xs):.1f}, {max(xs):.1f}]  span {max(xs) - min(xs):.1f} m")
    print(f"  y: [{min(ys):.1f}, {max(ys):.1f}]  span {max(ys) - min(ys):.1f} m")
    bbox_area_km2 = (max(xs) - min(xs)) * (max(ys) - min(ys)) / 1e6
    print(f"  area: {bbox_area_km2:.2f} km2  ->  density {n / bbox_area_km2:.0f} bldg/km2")

    def percentiles(arr, qs=(25, 50, 75, 90, 99)):
        s = sorted(arr)
        return [s[int(len(s) * q / 100)] for q in qs]

    print(f"\nWidth percentiles (m):")
    p = percentiles(widths)
    print(f"  p25={p[0]:.1f}  p50={p[1]:.1f}  p75={p[2]:.1f}  p90={p[3]:.1f}  p99={p[4]:.1f}  max={max(widths):.1f}")
    print(f"  [sample targets: p25=13, p50=18, p75=23, p90=28, p99=66, max=412]")

    print(f"\nFootprint area (m2):")
    p = percentiles(areas)
    print(f"  p25={p[0]:.0f}  p50={p[1]:.0f}  p75={p[2]:.0f}  p90={p[3]:.0f}  p99={p[4]:.0f}  max={max(areas):.0f}")

    cat_huge = sum(1 for a in areas if a > 10000)
    cat_large = sum(1 for a in areas if 1000 <= a <= 10000)
    cat_medium = sum(1 for a in areas if 100 <= a < 1000)
    cat_small = sum(1 for a in areas if 10 <= a < 100)
    cat_tiny = sum(1 for a in areas if a < 10)
    print(f"\nSize categories:")
    print(f"  HUGE  (>10K m2):  {cat_huge:6d} ({cat_huge/n*100:5.2f}%)  [sample target 0.16%]")
    print(f"  Large (1K-10K):   {cat_large:6d} ({cat_large/n*100:5.2f}%)  [sample target 4.6%]")
    print(f"  Medium(100-1K):   {cat_medium:6d} ({cat_medium/n*100:5.2f}%)  [sample target 82.0%]")
    print(f"  Small (10-100):   {cat_small:6d} ({cat_small/n*100:5.2f}%)  [sample target 13.2%]")
    print(f"  Tiny  (<10 m2):   {cat_tiny:6d} ({cat_tiny/n*100:5.2f}%)  [sample target 0.10%]")


if __name__ == "__main__":
    main()
