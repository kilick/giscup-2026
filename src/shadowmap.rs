//! 1D shadow map for fast approximate visibility determination.
//!
//! Inspired by 2D game lighting: from a query point, rasterize all building
//! edges into a 1D depth buffer indexed by polar angle. Each bin stores the
//! nearest blocker distance. To test if a target point is visible, compute
//! its polar coordinates and compare distance against the shadow map.
//!
//! This replaces thousands of `is_visible()` calls per candidate with a
//! single O(E) shadow map construction + O(1) per query.

use crate::geometry::{Point, Polygon, EPS};
use std::f64::consts::PI;

/// Number of angular bins. 3600 = 0.1° resolution.
const N_BINS: usize = 3600;
const BIN_WIDTH: f64 = 2.0 * PI / N_BINS as f64;

/// A 1D shadow map built from a query point.
pub struct ShadowMap {
    /// Nearest blocker distance per angular bin. f64::MAX = no blocker.
    depth: [f32; N_BINS],
    /// The query point this shadow map was built from.
    origin: Point,
}

impl ShadowMap {
    /// Build a shadow map from `origin`, considering all building edges as occluders.
    ///
    /// For each building edge, compute its angular span from `origin` and
    /// rasterize the distance into the depth buffer (keeping the minimum).
    pub fn build(origin: Point, buildings: &[Polygon], own_building_id: usize) -> Self {
        let mut depth = [f32::MAX; N_BINS];

        for building in buildings {
            // Skip the building the antenna sits on — its edges don't block
            // visibility to the outside (the antenna is on the boundary).
            // However, for OTHER buildings, all edges are potential occluders.
            if building.id == own_building_id {
                continue;
            }

            for edge in building.edges() {
                let len = edge.length();
                if len < EPS {
                    continue;
                }

                // Compute angular span of this edge from origin
                let angle_a = angle_from(origin, edge.a);
                let angle_b = angle_from(origin, edge.b);

                // Rasterize edge into shadow map bins
                rasterize_edge(
                    origin, edge.a, edge.b, angle_a, angle_b,
                    &mut depth,
                );
            }
        }

        Self { depth, origin }
    }

    /// Test if `target` is approximately visible from the shadow map origin.
    ///
    /// Returns true if the target distance is less than or equal to the
    /// nearest blocker distance at the target's angle (with a small margin).
    #[inline]
    pub fn is_visible(&self, target: Point) -> bool {
        let dx = target.x - self.origin.x;
        let dy = target.y - self.origin.y;
        let dist = (dx * dx + dy * dy).sqrt() as f32;
        let angle = dy.atan2(dx);
        let bin = angle_to_bin(angle);
        // Add a small margin to avoid false negatives at the exact blocker distance
        dist <= self.depth[bin] + 0.5
    }

    /// Test visibility with angular margin: check the target bin and its
    /// immediate neighbors to reduce discretization errors.
    #[inline]
    pub fn is_visible_safe(&self, target: Point) -> bool {
        let dx = target.x - self.origin.x;
        let dy = target.y - self.origin.y;
        let dist = (dx * dx + dy * dy).sqrt() as f32;
        let angle = dy.atan2(dx);
        let bin = angle_to_bin(angle);
        let margin = 2.0_f32;

        // Check center bin and 2 neighbors on each side (5 bins total)
        // to reduce false negatives from angular discretization.
        let mut min_depth = self.depth[bin];
        for offset in 1..=2 {
            min_depth = min_depth.min(self.depth[(bin + offset) % N_BINS]);
            min_depth = min_depth.min(self.depth[(bin + N_BINS - offset) % N_BINS]);
        }

        dist <= min_depth + margin
    }
}

/// Convert a 2D angle (radians) to a bin index in [0, N_BINS).
#[inline]
fn angle_to_bin(angle: f64) -> usize {
    // Normalize angle to [0, 2π)
    let a = if angle < 0.0 { angle + 2.0 * PI } else { angle };
    let bin = (a / BIN_WIDTH) as usize;
    bin.min(N_BINS - 1)
}

/// Compute angle from origin to point, in radians (-π, π].
#[inline]
fn angle_from(origin: Point, p: Point) -> f64 {
    (p.y - origin.y).atan2(p.x - origin.x)
}

/// Rasterize a building edge into the shadow map depth buffer.
///
/// Instead of computing angular spans (error-prone with wrap-around),
/// simply test every bin whose ray could intersect this edge. We iterate
/// over bins between the edge endpoints' angles, properly handling wrap.
fn rasterize_edge(
    origin: Point,
    a: Point,
    b: Point,
    angle_a: f64,
    angle_b: f64,
    depth: &mut [f32; N_BINS],
) {
    // Normalize both angles to [0, 2π)
    let norm = |a: f64| -> f64 { if a < 0.0 { a + 2.0 * PI } else { a } };
    let na = norm(angle_a);
    let nb = norm(angle_b);

    let bin_a = (na / BIN_WIDTH) as usize;
    let bin_b = (nb / BIN_WIDTH) as usize;
    let bin_a = bin_a.min(N_BINS - 1);
    let bin_b = bin_b.min(N_BINS - 1);

    // Determine sweep direction: go the short way around
    let diff = (nb - na + 2.0 * PI) % (2.0 * PI);
    let n_bins_span = if diff <= PI {
        // CCW from a to b
        ((diff / BIN_WIDTH).ceil() as usize).max(1)
    } else {
        // CW from a to b (shorter to go the other way)
        (((2.0 * PI - diff) / BIN_WIDTH).ceil() as usize).max(1)
    };

    // Clamp to avoid iterating more than half the circle
    let n_bins_span = n_bins_span.min(N_BINS / 2 + 1);

    let start_bin = if diff <= PI { bin_a } else { bin_b };
    let edge_dx = b.x - a.x;
    let edge_dy = b.y - a.y;

    for step in 0..=n_bins_span {
        let bin = (start_bin + step) % N_BINS;

        // Ray direction for this bin
        let angle = (bin as f64 + 0.5) * BIN_WIDTH;
        let ray_dx = angle.cos();
        let ray_dy = angle.sin();

        // Intersect ray from origin with edge segment a→b
        let denom = ray_dx * edge_dy - ray_dy * edge_dx;
        if denom.abs() < 1e-12 {
            continue; // parallel
        }

        let ox = a.x - origin.x;
        let oy = a.y - origin.y;

        let t = (ox * edge_dy - oy * edge_dx) / denom;
        let u = (ox * ray_dy - oy * ray_dx) / denom;

        if t > 0.0 && u >= -0.01 && u <= 1.01 {
            let dist = t as f32;
            if dist > 0.0 && dist < depth[bin] {
                depth[bin] = dist;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Polygon;

    #[test]
    fn shadow_map_blocks_behind_building() {
        // A single square building at (10,0)-(20,0)-(20,10)-(10,10)
        let building = Polygon::new(0, vec![
            Point::new(10.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
        ]);
        let buildings = vec![building];

        // Antenna at origin, not on any building
        let sm = ShadowMap::build(Point::new(0.0, 5.0), &buildings, usize::MAX);

        // Point between antenna and building — should be visible
        assert!(sm.is_visible(Point::new(5.0, 5.0)));

        // Point behind the building — should be blocked
        assert!(!sm.is_visible(Point::new(25.0, 5.0)));
    }

    #[test]
    fn shadow_map_does_not_block_own_building() {
        // Antenna on building 0, checking visibility to building 1
        let b0 = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ]);
        let b1 = Polygon::new(1, vec![
            Point::new(20.0, 0.0),
            Point::new(30.0, 0.0),
            Point::new(30.0, 10.0),
            Point::new(20.0, 10.0),
        ]);
        let buildings = vec![b0, b1];

        // Antenna on building 0's right edge
        let sm = ShadowMap::build(Point::new(10.0, 5.0), &buildings, 0);

        // Should see building 1 (own building not blocking)
        assert!(sm.is_visible(Point::new(20.0, 5.0)));
    }
}
