//! Visibility computation: determine what fraction of a building's perimeter
//! is visible from a given antenna point.
//!
//! The core approach:
//! 1. For a query point (antenna) and a target building, we want to know which
//!    portions of the target's boundary are visible.
//! 2. A point on the boundary is visible if the line segment from the antenna
//!    to that point does not pass through the interior of any building.
//! 3. We use an angular sweep approach: from the antenna's perspective, sort
//!    all relevant occluder edges by angle, then for each edge of the target
//!    building, determine what portions are blocked.

use crate::geometry::*;
use rstar::RTree;

/// For a given antenna position and a target building, compute what fraction
/// of the target building's perimeter is visible, considering occlusion by
/// all buildings in `buildings`.
///
/// Returns a value in [0.0, 1.0].
pub fn compute_coverage(
    antenna: Point,
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    let perimeter = target.perimeter();
    if perimeter < EPS {
        return 0.0;
    }

    let mut visible_length = 0.0;

    // For each edge of the target building, compute what fraction is visible
    for edge in target.edges() {
        visible_length += visible_length_of_edge(antenna, edge, target.id, buildings, rtree);
    }

    (visible_length / perimeter).min(1.0)
}

/// Compute the visible length of a single edge from an antenna position.
///
/// We sample the edge and do exact intersection tests. For each sub-segment,
/// we check if the midpoint is visible; if so, we count that sub-segment length.
///
/// A more sophisticated approach uses exact interval computation, but sampling
/// is simpler to implement and sufficient for competition accuracy.
fn visible_length_of_edge(
    antenna: Point,
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    let edge_len = edge.length();
    if edge_len < EPS {
        return 0.0;
    }

    // Adaptive sampling: more samples for longer edges
    let num_samples = ((edge_len * 2.0).ceil() as usize).max(8).min(128);

    let mut visible_count = 0usize;

    for i in 0..num_samples {
        // Sample at the midpoint of each sub-interval
        let t = (i as f64 + 0.5) / num_samples as f64;
        let sample = edge.at(t);

        if is_visible(antenna, sample, target_id, buildings, rtree) {
            visible_count += 1;
        }
    }

    edge_len * (visible_count as f64) / (num_samples as f64)
}

/// Check if point `target` is visible from `antenna`, i.e. the line segment
/// between them does not pass through the interior of any building.
///
/// Uses the R-tree to prune buildings whose bounding boxes don't intersect
/// the query segment's bounding box.
pub fn is_visible(
    antenna: Point,
    target: Point,
    target_building_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> bool {
    // Bounding box of the query segment
    let min_x = antenna.x.min(target.x) - EPS;
    let min_y = antenna.y.min(target.y) - EPS;
    let max_x = antenna.x.max(target.x) + EPS;
    let max_y = antenna.y.max(target.y) + EPS;

    let query_aabb = rstar::AABB::from_corners([min_x, min_y], [max_x, max_y]);

    // Phase 1: edge-crossing check.
    // A sight line is blocked if it crosses any building edge strictly in the
    // interior of BOTH the edge (0 < u < 1) and the sight line (0 < t < 1).
    // Tangent touches (vertex or collinear edge) are NOT blocked per the spec.
    for envelope in rtree.locate_in_envelope_intersecting(&query_aabb) {
        let building = &buildings[envelope.polygon_id];
        for edge in building.edges() {
            if segment_crosses_interior(antenna, target, edge.a, edge.b) {
                return false;
            }
        }
    }

    // Phase 2: midpoint interior check.
    //
    // The edge-crossing check misses the case where BOTH endpoints of the
    // sight line lie on the boundary of the same CONVEX building:
    //   - the entry crossing is at t ≈ 0 (excluded by the strict t > EPS test)
    //   - the exit crossing is at t ≈ 1 (excluded by t < 1 - EPS)
    //   - the interior of the segment still passes through the building body.
    //
    // Fix: check if the midpoint of the sight line is strictly inside the
    // target building.
    //
    // Guard: skip this check when the segment lies along one of the building's
    // edges (collinear with it).  In that case the entire segment is on the
    // boundary — no interior crossing — and `contains` is unreliable for
    // boundary points.
    let dist = antenna.dist(target);
    if dist > EPS && target_building_id < buildings.len() {
        let target_bld = &buildings[target_building_id];
        let on_edge = target_bld.edges().any(|e| {
            // Both points lie on the LINE containing this edge?
            e.a.cross(e.b, antenna).abs() < 1e-6 && e.a.cross(e.b, target).abs() < 1e-6
        });
        if !on_edge {
            let mid = antenna.lerp(target, 0.5);
            if target_bld.contains(mid) {
                return false;
            }
        }
    }

    true
}

/// Compute coverage for all buildings from a set of antenna positions.
///
/// Returns a Vec where entry[i] = coverage of buildings[i] from the antenna set.
pub fn compute_all_coverages(
    antennas: &[Point],
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> Vec<f64> {
    buildings
        .iter()
        .map(|building| {
            // Coverage from the antenna set is the union of visibility from each antenna.
            // For now, we compute per-antenna coverage and take the max as an approximation.
            // TODO: Properly compute union coverage (a point is visible if visible from ANY antenna).
            // The correct approach is to compute visibility intervals per edge from each antenna,
            // then union the intervals.
            let mut best = 0.0_f64;
            for &antenna in antennas {
                let cov = compute_coverage(antenna, building, buildings, rtree);
                best = best.max(cov);
            }
            best
        })
        .collect()
}

/// Properly compute the coverage of a building from a SET of antennas.
///
/// A point on the boundary is visible if it's visible from ANY antenna.
/// We compute visible intervals from each antenna on each edge, then union them.
pub fn compute_coverage_from_set(
    antennas: &[Point],
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    let perimeter = target.perimeter();
    if perimeter < EPS {
        return 0.0;
    }

    let mut visible_length = 0.0;

    for edge in target.edges() {
        visible_length +=
            visible_length_of_edge_from_set(antennas, edge, target.id, buildings, rtree);
    }

    (visible_length / perimeter).min(1.0)
}

/// Compute visible length of an edge from a SET of antennas (union).
fn visible_length_of_edge_from_set(
    antennas: &[Point],
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    let edge_len = edge.length();
    if edge_len < EPS {
        return 0.0;
    }

    let num_samples = ((edge_len * 2.0).ceil() as usize).max(8).min(128);
    let mut visible_count = 0usize;

    for i in 0..num_samples {
        let t = (i as f64 + 0.5) / num_samples as f64;
        let sample = edge.at(t);

        // Visible if visible from ANY antenna
        let visible = antennas
            .iter()
            .any(|&ant| is_visible(ant, sample, target_id, buildings, rtree));

        if visible {
            visible_count += 1;
        }
    }

    edge_len * (visible_count as f64) / (num_samples as f64)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_square(id: usize, x: f64, y: f64, size: f64) -> Polygon {
        Polygon::new(
            id,
            vec![
                Point::new(x, y),
                Point::new(x + size, y),
                Point::new(x + size, y + size),
                Point::new(x, y + size),
            ],
        )
    }

    #[test]
    fn test_unobstructed_visibility() {
        // Single building, antenna on its boundary — should see most of it
        let building = make_square(0, 0.0, 0.0, 10.0);
        let buildings = vec![building.clone()];
        let rtree = RTree::bulk_load(
            buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect(),
        );

        // Antenna at midpoint of bottom edge
        let antenna = Point::new(5.0, 0.0);
        let cov = compute_coverage(antenna, &buildings[0], &buildings, &rtree);

        // Should see a good portion of the building (at least the bottom edge + parts of sides)
        assert!(cov > 0.2, "Coverage should be > 0.2, got {}", cov);
    }

    #[test]
    fn test_blocked_visibility() {
        // Two buildings: antenna on building 0, building 1 behind building 2 (blocker)
        let b0 = make_square(0, 0.0, 0.0, 2.0);   // antenna building
        let blocker = make_square(1, 5.0, 0.0, 2.0); // blocker
        let target = make_square(2, 10.0, 0.0, 2.0); // target behind blocker

        let buildings = vec![b0, blocker, target];
        let rtree = RTree::bulk_load(
            buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect(),
        );

        let antenna = Point::new(2.0, 1.0); // right side of b0
        let cov = compute_coverage(antenna, &buildings[2], &buildings, &rtree);

        // Target should be mostly blocked by the blocker
        assert!(cov < 0.5, "Coverage should be < 0.5 (blocked), got {}", cov);
    }
}
