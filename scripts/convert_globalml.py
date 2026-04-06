#!/usr/bin/env python3
"""Convert GlobalMLBuildingFootprints CSV to our JSON format.

Usage:
    python scripts/convert_globalml.py data/real_buildings/us_020101303.csv \
        --output data/real_buildings/us_suburbs.json --max-buildings 2000
"""
import json
import sys
import math
import argparse

def latlon_to_meters(lat, lon, ref_lat, ref_lon):
    """Simple equirectangular projection to meters."""
    R = 6371000  # Earth radius in meters
    x = (lon - ref_lon) * math.pi / 180 * R * math.cos(ref_lat * math.pi / 180)
    y = (lat - ref_lat) * math.pi / 180 * R
    return x, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input CSV file (GeoJSON lines)")
    parser.add_argument("--output", "-o", default="data/real_buildings/converted.json")
    parser.add_argument("--max-buildings", "-n", type=int, default=2000)
    args = parser.parse_args()

    buildings = []
    ref_lat = ref_lon = None

    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                feat = json.loads(line)
            except json.JSONDecodeError:
                continue

            geom = feat.get("geometry", {})
            if geom.get("type") != "Polygon":
                continue

            coords = geom["coordinates"]
            if not coords or not coords[0]:
                continue

            ring = coords[0]
            # Remove closing vertex if duplicate of first
            if len(ring) > 1 and ring[0] == ring[-1]:
                ring = ring[:-1]

            if len(ring) < 3:
                continue

            # Set reference point from first building
            if ref_lat is None:
                ref_lon = sum(c[0] for c in ring) / len(ring)
                ref_lat = sum(c[1] for c in ring) / len(ring)

            # Project to meters
            projected = []
            for lon, lat in ring:
                x, y = latlon_to_meters(lat, lon, ref_lat, ref_lon)
                projected.append([round(x, 4), round(y, 4)])

            buildings.append({
                "id": len(buildings),
                "coordinates": projected
            })

            if len(buildings) >= args.max_buildings:
                break

    # Write output
    with open(args.output, "w") as f:
        json.dump(buildings, f)

    print(f"Converted {len(buildings)} buildings to {args.output}")

    # Stats
    vert_counts = [len(b["coordinates"]) for b in buildings]
    print(f"  Vertices: min={min(vert_counts)}, max={max(vert_counts)}, "
          f"mean={sum(vert_counts)/len(vert_counts):.1f}")
    concave = sum(1 for v in vert_counts if v > 4)
    print(f"  Concave (>4 vertices): {concave}/{len(buildings)} ({100*concave/len(buildings):.1f}%)")

if __name__ == "__main__":
    main()
