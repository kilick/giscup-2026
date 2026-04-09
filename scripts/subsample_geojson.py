"""Subsample a GeoJSON FeatureCollection to a target feature count.

Picks a spatially-contiguous block by clustering features into a small spatial
grid and keeping the densest contiguous region.  This preserves the building
density / occlusion structure of the original dataset, which matters for the
LP optimality estimate (a uniformly random subset would scatter buildings and
reduce inter-building occlusion artificially).

Usage:
  python3 scripts/subsample_geojson.py <input.geojson> <output.geojson> <n_features>
"""

import json
import sys


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    in_path, out_path, n_target = sys.argv[1], sys.argv[2], int(sys.argv[3])

    with open(in_path) as f:
        gj = json.load(f)

    features = gj["features"]
    print(f"loaded {len(features)} features from {in_path}", file=sys.stderr)

    # Compute centroid per feature (avg of polygon vertices)
    centroids = []
    for feat in features:
        coords = feat["geometry"]["coordinates"]
        # Polygon: coords[0] is the outer ring
        ring = coords[0]
        cx = sum(p[0] for p in ring) / len(ring)
        cy = sum(p[1] for p in ring) / len(ring)
        centroids.append((cx, cy))

    # Bounding box
    min_x = min(c[0] for c in centroids)
    max_x = max(c[0] for c in centroids)
    min_y = min(c[1] for c in centroids)
    max_y = max(c[1] for c in centroids)
    print(f"bbox: [{min_x:.1f}, {min_y:.1f}] → [{max_x:.1f}, {max_y:.1f}]", file=sys.stderr)

    # Strategy: scan a sliding window of the right size and pick the most-dense one.
    # The window is a fraction of the bbox sized so that the total area contains
    # ~n_target features.  For uniform density, that's sqrt(n_target / n_total).
    n_total = len(features)
    fraction = (n_target / n_total) ** 0.5
    win_w = (max_x - min_x) * fraction
    win_h = (max_y - min_y) * fraction

    # Try a 5x5 grid of windows, pick the one with feature count closest to n_target
    best_indices = None
    best_count = 0
    best_distance = float("inf")
    for i in range(5):
        for j in range(5):
            cx0 = min_x + (max_x - min_x - win_w) * i / 4.0
            cy0 = min_y + (max_y - min_y - win_h) * j / 4.0
            cx1 = cx0 + win_w
            cy1 = cy0 + win_h
            indices = [
                idx for idx, (x, y) in enumerate(centroids)
                if cx0 <= x <= cx1 and cy0 <= y <= cy1
            ]
            distance = abs(len(indices) - n_target)
            if distance < best_distance:
                best_distance = distance
                best_indices = indices
                best_count = len(indices)

    # If no window gave exactly n_target, trim or expand
    if best_count > n_target:
        best_indices = best_indices[:n_target]
    print(f"selected {len(best_indices)} features (target {n_target})", file=sys.stderr)

    # Re-id buildings 0..len-1 (the solver expects sequential ids)
    new_features = []
    for new_id, idx in enumerate(best_indices):
        feat = features[idx].copy()
        # Rewrite the id property if present
        if "properties" in feat and feat["properties"] is not None:
            feat["properties"] = {**feat["properties"], "id": new_id}
        else:
            feat["properties"] = {"id": new_id}
        new_features.append(feat)

    out_gj = {**gj, "features": new_features}
    with open(out_path, "w") as f:
        json.dump(out_gj, f)
    print(f"wrote {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
