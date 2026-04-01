//! Visibility computation: determine what fraction of a building's perimeter
//! is visible from a given antenna point.
//!
//! ## Adaptive sampling
//!
//! Visibility along a building edge can change at most O(n_buildings) times
//! (once per occluder edge entering/leaving the line of sight).  We exploit
//! this by doing a coarse uniform sweep first, then binary-searching for the
//! exact transition point wherever visibility flips.  This gives sub-unit arc
//! accuracy with far fewer `is_visible` calls than brute-force uniform sampling
//! at the same resolution.
//!
//! The default minimum arc resolution is [`DEFAULT_MIN_ARC`] metres.

use crate::geometry::*;
use rstar::RTree;

/// Minimum arc length (in coordinate units) to resolve during adaptive sampling.
/// Binary search stops when the bracket shrinks below this threshold.
pub const DEFAULT_MIN_ARC: f64 = 0.1;

/// For a given antenna position and a target building, compute what fraction
/// of the target building's perimeter is visible, considering occlusion by
/// all buildings in `buildings`.
///
/// Uses adaptive binary-search sampling (see module doc).  Returns [0, 1].
#[cfg(test)]
pub fn compute_coverage(
    antenna: Point,
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    compute_coverage_adaptive(antenna, target, buildings, rtree, DEFAULT_MIN_ARC)
}

/// Like [`compute_coverage`] but with an explicit minimum arc resolution.
#[cfg(test)]
pub fn compute_coverage_adaptive(
    antenna: Point,
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    min_arc: f64,
) -> f64 {
    let perimeter = target.perimeter();
    if perimeter < EPS {
        return 0.0;
    }

    let mut visible_length = 0.0;
    for edge in target.edges() {
        visible_length +=
            visible_length_of_edge(antenna, edge, target.id, buildings, rtree, min_arc);
    }

    (visible_length / perimeter).min(1.0)
}

// ---------------------------------------------------------------------------
// Adaptive edge-visibility computation
// ---------------------------------------------------------------------------

/// Compute the visible arc length of a single edge using adaptive binary search.
///
/// ### Algorithm
/// 1. Evaluate at `initial_n` uniformly-spaced boundary points to get a coarse
///    visibility map (`initial_n` ≈ edge_len / (10 * min_arc), clamped to [4, 32]).
/// 2. For every adjacent pair whose visibility differs, binary-search the
///    transition parameter to within `min_arc / edge_len`.
/// 3. Accumulate the lengths of all visible intervals.
#[cfg(test)]
fn visible_length_of_edge(
    antenna: Point,
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    min_arc: f64,
) -> f64 {
    let edge_len = edge.length();
    if edge_len < EPS {
        return 0.0;
    }

    let min_arc = min_arc.max(EPS);
    let min_dt = min_arc / edge_len; // parameter-space resolution

    // --- Step 1: coarse uniform sweep ----------------------------------------
    // Sample at n+1 boundary points (t = 0, 1/n, 2/n, ..., 1) so that each
    // coarse interval is ≤ 10 * min_arc long.
    let initial_n = ((edge_len / (10.0 * min_arc)).ceil() as usize).clamp(4, 32);
    let ts: Vec<f64> = (0..=initial_n)
        .map(|i| i as f64 / initial_n as f64)
        .collect();
    // Clamp t slightly away from 1.0 to avoid sampling exactly at the next vertex.
    let vis: Vec<bool> = ts
        .iter()
        .map(|&t| {
            let pt = edge.at(t.min(1.0 - 1e-12));
            is_visible(antenna, pt, target_id, buildings, rtree)
        })
        .collect();

    // --- Step 2: binary-search at every transition ---------------------------
    // Build a refined list of (t, visible) events.  Between two coarse points
    // with different visibility we insert the transition point.
    let mut events: Vec<(f64, bool)> = Vec::with_capacity(initial_n * 2);
    events.push((ts[0], vis[0]));

    for i in 0..initial_n {
        let (t_lo, t_hi) = (ts[i], ts[i + 1]);
        let (v_lo, v_hi) = (vis[i], vis[i + 1]);

        if v_lo != v_hi {
            let t_trans = binary_search_transition(
                antenna, edge, target_id, buildings, rtree,
                t_lo, t_hi, v_lo, min_dt,
            );
            events.push((t_trans, v_hi));
        }
        events.push((t_hi, v_hi));
    }

    // --- Step 3: integrate visible arc length --------------------------------
    let mut visible_len = 0.0;
    for w in events.windows(2) {
        let (t0, v0) = w[0];
        let (t1, _) = w[1];
        if v0 {
            visible_len += (t1 - t0) * edge_len;
        }
    }
    visible_len
}

/// Binary search for the parameter t ∈ [t_lo, t_hi] where visibility flips.
///
/// `vis_lo` is the known visibility at `t_lo`.  We search until the bracket
/// is narrower than `min_dt` and return the midpoint.
#[cfg(test)]
#[inline]
fn binary_search_transition(
    antenna: Point,
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    mut t_lo: f64,
    mut t_hi: f64,
    vis_lo: bool,
    min_dt: f64,
) -> f64 {
    while t_hi - t_lo > min_dt {
        let t_mid = (t_lo + t_hi) * 0.5;
        let pt_mid = edge.at(t_mid);
        if is_visible(antenna, pt_mid, target_id, buildings, rtree) == vis_lo {
            t_lo = t_mid;
        } else {
            t_hi = t_mid;
        }
    }
    (t_lo + t_hi) * 0.5
}

/// Check if point `target` is visible from `antenna`, i.e. the line segment
/// between them does not pass through the interior of any building.
///
/// Uses the R-tree to prune buildings whose bounding boxes don't intersect
/// the query segment's bounding box.
pub fn is_visible(
    antenna: Point,
    target: Point,
    _target_building_id: usize,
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

    // Phase 2: multi-point interior check against ALL nearby buildings.
    //
    // Phase 1 misses cases where the sight line enters/exits a building
    // through vertices or endpoints (t ≈ 0 or t ≈ 1 excluded by the strict
    // interior test). This happens when:
    //   (a) Both endpoints lie on the same building (self-occlusion through
    //       a convex building — the original Phase 2 case).
    //   (b) The sight line passes through the antenna's own building to reach
    //       an adjacent building sharing an edge (cross-building occlusion).
    //   (c) The sight line passes through a building by entering and exiting
    //       through vertices (vertex-to-vertex pass-through).
    //
    // Fix: sample the sight line at t = 1/4, 1/2, 3/4 and check each sample
    // against ALL buildings in the AABB query. If any sample is strictly
    // inside any building, the sight line is blocked.
    //
    // Guards:
    //   1. Skip a building when both endpoints lie on the same edge (collinear
    //      sight line — segment is on the boundary, `contains` is unreliable).
    //   2. Skip a (building, sample) pair when the sample point is on the
    //      building boundary (vertex or edge). `contains` returns unreliable
    //      results for boundary points — but if the line only touches the
    //      boundary, Phase 1 already handled it correctly.
    let dist = antenna.dist(target);
    if dist > EPS {
        let samples = [
            antenna.lerp(target, 0.25),
            antenna.lerp(target, 0.5),
            antenna.lerp(target, 0.75),
        ];
        for envelope in rtree.locate_in_envelope_intersecting(&query_aabb) {
            let bld = &buildings[envelope.polygon_id];
            // Guard 1: both endpoints on same edge → collinear, skip building
            let on_same_edge = bld.edges().any(|e| {
                antenna.dist(e.closest_point(antenna)) < 1e-6
                    && target.dist(e.closest_point(target)) < 1e-6
            });
            if on_same_edge { continue; }
            for &pt in &samples {
                // Guard 2: sample point on building boundary → skip
                let on_boundary = bld.edges().any(|e| {
                    pt.dist(e.closest_point(pt)) < 1e-6
                });
                if !on_boundary && bld.contains(pt) {
                    return false;
                }
            }
        }
    }

    true
}

/// Properly compute the coverage of a building from a SET of antennas.
///
/// A point on the boundary is visible if it's visible from ANY antenna.
/// Uses adaptive binary-search sampling per edge (see module doc).
pub fn compute_coverage_from_set(
    antennas: &[Point],
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> f64 {
    compute_coverage_from_set_adaptive(antennas, target, buildings, rtree, DEFAULT_MIN_ARC)
}

/// Like [`compute_coverage_from_set`] but with an explicit minimum arc resolution.
pub fn compute_coverage_from_set_adaptive(
    antennas: &[Point],
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    min_arc: f64,
) -> f64 {
    let perimeter = target.perimeter();
    if perimeter < EPS {
        return 0.0;
    }

    let mut visible_length = 0.0;
    for edge in target.edges() {
        visible_length +=
            visible_length_of_edge_from_set(antennas, edge, target.id, buildings, rtree, min_arc);
    }

    (visible_length / perimeter).min(1.0)
}

/// Compute visible arc length of one edge from a SET of antennas using adaptive sampling.
///
/// A point is visible if ANY antenna can see it.  We still use the binary-search
/// transition technique but the visibility predicate queries all antennas.
fn visible_length_of_edge_from_set(
    antennas: &[Point],
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    min_arc: f64,
) -> f64 {
    let edge_len = edge.length();
    if edge_len < EPS {
        return 0.0;
    }
    if antennas.is_empty() {
        return 0.0;
    }

    // Closure: is this parameter-point visible from any antenna?
    let any_visible = |t: f64| -> bool {
        let pt = edge.at(t.min(1.0 - 1e-12));
        antennas.iter().any(|&ant| is_visible(ant, pt, target_id, buildings, rtree))
    };

    let min_dt = (min_arc / edge_len).max(EPS);
    let initial_n = ((edge_len / (10.0 * min_arc)).ceil() as usize).clamp(4, 32);
    let ts: Vec<f64> = (0..=initial_n).map(|i| i as f64 / initial_n as f64).collect();
    let vis: Vec<bool> = ts.iter().map(|&t| any_visible(t)).collect();

    // Inject transition points via binary search.
    let mut events: Vec<(f64, bool)> = Vec::with_capacity(initial_n * 2);
    events.push((ts[0], vis[0]));
    for i in 0..initial_n {
        let (t_lo, t_hi) = (ts[i], ts[i + 1]);
        let (v_lo, v_hi) = (vis[i], vis[i + 1]);
        if v_lo != v_hi {
            // Binary search using the any_visible predicate.
            let mut lo = t_lo;
            let mut hi = t_hi;
            while hi - lo > min_dt {
                let mid = (lo + hi) * 0.5;
                if any_visible(mid) == v_lo { lo = mid; } else { hi = mid; }
            }
            events.push(((lo + hi) * 0.5, v_hi));
        }
        events.push((t_hi, v_hi));
    }

    let mut visible_len = 0.0;
    for w in events.windows(2) {
        let (t0, v0) = w[0];
        let (t1, _) = w[1];
        if v0 { visible_len += (t1 - t0) * edge_len; }
    }
    visible_len
}

/// Visible segment on a building edge, parameterized by t ∈ [0, 1].
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct VisibleSegment {
    pub t_start: f64,
    pub t_end: f64,
}

/// Per-edge visibility data for a building: which portions of each edge are
/// visible from the given set of antennas.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct EdgeVisibility {
    /// For each edge (by index), the visible segments as (t_start, t_end) ranges.
    pub edges: Vec<Vec<VisibleSegment>>,
}

/// Compute per-edge visibility segments for a building from a set of antennas.
/// Returns the visible t-ranges on each edge for SVG visualization.
#[allow(dead_code)]
pub fn compute_edge_visibility(
    antennas: &[Point],
    target: &Polygon,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> EdgeVisibility {
    let mut edges = Vec::new();
    for edge in target.edges() {
        let segs = visible_segments_of_edge(antennas, edge, target.id, buildings, rtree, DEFAULT_MIN_ARC);
        edges.push(segs);
    }
    EdgeVisibility { edges }
}

/// Compute the visible t-parameter ranges on a single edge.
#[allow(dead_code)]
fn visible_segments_of_edge(
    antennas: &[Point],
    edge: Segment,
    target_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    min_arc: f64,
) -> Vec<VisibleSegment> {
    let edge_len = edge.length();
    if edge_len < EPS || antennas.is_empty() {
        return Vec::new();
    }

    let any_visible = |t: f64| -> bool {
        let pt = edge.at(t.min(1.0 - 1e-12));
        antennas.iter().any(|&ant| is_visible(ant, pt, target_id, buildings, rtree))
    };

    let min_dt = (min_arc / edge_len).max(EPS);
    let initial_n = ((edge_len / (10.0 * min_arc)).ceil() as usize).clamp(4, 32);
    let ts: Vec<f64> = (0..=initial_n).map(|i| i as f64 / initial_n as f64).collect();
    let vis: Vec<bool> = ts.iter().map(|&t| any_visible(t)).collect();

    let mut events: Vec<(f64, bool)> = Vec::with_capacity(initial_n * 2);
    events.push((ts[0], vis[0]));
    for i in 0..initial_n {
        let (t_lo, t_hi) = (ts[i], ts[i + 1]);
        let (v_lo, v_hi) = (vis[i], vis[i + 1]);
        if v_lo != v_hi {
            let mut lo = t_lo;
            let mut hi = t_hi;
            while hi - lo > min_dt {
                let mid = (lo + hi) * 0.5;
                if any_visible(mid) == v_lo { lo = mid; } else { hi = mid; }
            }
            events.push(((lo + hi) * 0.5, v_hi));
        }
        events.push((t_hi, v_hi));
    }

    // Extract contiguous visible ranges from the event list.
    // events[i] = (t, visible): from t_i to t_{i+1}, visibility state is v_i.
    let mut segments = Vec::new();
    let mut seg_start: Option<f64> = None;

    for i in 0..events.len().saturating_sub(1) {
        let (t_i, v_i) = events[i];
        let (t_next, _) = events[i + 1];
        if v_i {
            // This interval is visible — start or extend a segment.
            if seg_start.is_none() {
                seg_start = Some(t_i);
            }
            // The visible range extends to t_next.
        } else {
            // This interval is not visible — close any open segment at t_i.
            if let Some(start) = seg_start.take() {
                if t_i > start + EPS {
                    segments.push(VisibleSegment { t_start: start, t_end: t_i });
                }
            }
        }
        let _ = t_next;
    }
    // Close any open segment at the last event's t value.
    if let Some(start) = seg_start {
        if let Some(&(t_last, _)) = events.last() {
            if t_last > start + EPS {
                segments.push(VisibleSegment { t_start: start, t_end: t_last });
            }
        }
    }

    segments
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

    #[test]
    fn test_adaptive_sampling_half_visible_edge() {
        // Antenna at (0, 0).  Target building: a tall thin rectangle at x=10,
        // y from -10 to 10.  A blocker covers the lower half (y < 0).
        //
        //   Blocker: x=[8,12], y=[-10,0]   (covers lower half of target's left edge)
        //   Target:  x=[10,11], y=[-10,10]
        //   Antenna: (0, 5)  — unobstructed view of target's left edge above y=0,
        //                       blocked below y=0 by the blocker.
        //
        // The left edge of the target runs from (10,-10) to (10,10), length=20.
        // The lower half (y<0, t∈[0,0.5]) is blocked; upper half (y>0, t∈[0.5,1]) visible.
        // Expected coverage of that edge ≈ 50%.
        //
        // Adaptive sampling should find the transition near t=0.5 and report ~10/20 = 50%.
        let blocker = Polygon::new(0, vec![
            Point::new(8.0, -10.0),
            Point::new(12.0, -10.0),
            Point::new(12.0, 0.0),
            Point::new(8.0, 0.0),
        ]);
        let target = Polygon::new(1, vec![
            Point::new(10.0, -10.0),
            Point::new(11.0, -10.0),
            Point::new(11.0, 10.0),
            Point::new(10.0, 10.0),
        ]);
        let buildings = vec![blocker, target.clone()];
        let rtree = RTree::bulk_load(
            buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect(),
        );

        let antenna = Point::new(0.0, 5.0);
        let cov = compute_coverage_adaptive(antenna, &target, &buildings, &rtree, 0.05);

        // The left edge (length 20) contributes ≈10 visible, right/top/bottom edges
        // are blocked or tiny.  Overall coverage should be in the rough range [0.2, 0.6].
        assert!(
            cov > 0.1 && cov < 0.7,
            "Expected partial coverage ~0.2–0.6, got {:.4}",
            cov
        );
    }

    #[test]
    fn test_adaptive_matches_fine_uniform_for_open_building() {
        // Single isolated building; antenna directly facing one edge.
        // Both coarse (min_arc=1.0) and fine (min_arc=0.05) should agree to within 5%.
        let building = make_square(0, 10.0, 0.0, 10.0);
        let buildings = vec![building.clone()];
        let rtree = RTree::bulk_load(
            buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect(),
        );
        let antenna = Point::new(0.0, 5.0);

        let cov_coarse = compute_coverage_adaptive(antenna, &building, &buildings, &rtree, 1.0);
        let cov_fine   = compute_coverage_adaptive(antenna, &building, &buildings, &rtree, 0.05);

        let diff = (cov_coarse - cov_fine).abs();
        assert!(
            diff < 0.05,
            "Coarse and fine adaptive should agree within 5%, got {:.4} vs {:.4}",
            cov_coarse, cov_fine
        );
    }
}
