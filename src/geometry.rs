//! Core geometry primitives and operations.
//!
//! All operations use f64 (IEEE 754 doubles) as required by the competition spec.

use std::fmt;

/// Tolerance for floating-point comparisons.
pub const EPS: f64 = 1e-9;

// ---------------------------------------------------------------------------
// Point
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Squared distance to another point.
    #[inline]
    pub fn dist_sq(self, other: Point) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    /// Euclidean distance to another point.
    #[inline]
    pub fn dist(self, other: Point) -> f64 {
        self.dist_sq(other).sqrt()
    }

    /// Angle from this point to another, in radians [-π, π].
    #[inline]
    #[allow(dead_code)]
    pub fn angle_to(self, other: Point) -> f64 {
        (other.y - self.y).atan2(other.x - self.x)
    }

    /// Cross product of vectors (self→a) × (self→b).
    #[inline]
    pub fn cross(self, a: Point, b: Point) -> f64 {
        (a.x - self.x) * (b.y - self.y) - (a.y - self.y) * (b.x - self.x)
    }

    /// Dot product of vectors (self→a) · (self→b).
    #[inline]
    #[allow(dead_code)]
    pub fn dot(self, a: Point, b: Point) -> f64 {
        (a.x - self.x) * (b.x - self.x) + (a.y - self.y) * (b.y - self.y)
    }

    /// Linearly interpolate between self and other.  t=0 → self, t=1 → other.
    #[inline]
    pub fn lerp(self, other: Point, t: f64) -> Point {
        Point::new(
            self.x + t * (other.x - self.x),
            self.y + t * (other.y - self.y),
        )
    }
}

impl fmt::Debug for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({},{})", self.x, self.y)
    }
}

// ---------------------------------------------------------------------------
// Segment
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub a: Point,
    pub b: Point,
}

impl Segment {
    pub fn new(a: Point, b: Point) -> Self {
        Self { a, b }
    }

    /// Length of the segment.
    #[inline]
    pub fn length(self) -> f64 {
        self.a.dist(self.b)
    }

    /// Point at parameter t along the segment.  t=0 → a, t=1 → b.
    #[inline]
    pub fn at(self, t: f64) -> Point {
        self.a.lerp(self.b, t)
    }

    /// Closest point on this segment to a query point.
    pub fn closest_point(self, p: Point) -> Point {
        let d = Point::new(self.b.x - self.a.x, self.b.y - self.a.y);
        let len_sq = d.x * d.x + d.y * d.y;
        if len_sq < EPS * EPS {
            return self.a;
        }
        let t = ((p.x - self.a.x) * d.x + (p.y - self.a.y) * d.y) / len_sq;
        let t = t.clamp(0.0, 1.0);
        self.at(t)
    }
}

// ---------------------------------------------------------------------------
// Segment-segment intersection
// ---------------------------------------------------------------------------

/// Result of a segment-segment intersection test.
#[derive(Debug, Clone)]
pub enum Intersection {
    /// No intersection.
    None,
    /// Segments intersect at a single point.  `t` and `u` are the parameters
    /// on segments AB and CD respectively.
    Point { t: f64, u: f64 },
    /// Segments are collinear and overlap.
    Collinear,
}

/// Test whether segment AB intersects segment CD.
///
/// Returns parameters (t, u) such that A + t*(B-A) = C + u*(D-C).
/// The intersection is in the *interior* of both segments when 0 < t < 1
/// and 0 < u < 1 (strictly).
pub fn segment_intersection(a: Point, b: Point, c: Point, d: Point) -> Intersection {
    let r = Point::new(b.x - a.x, b.y - a.y);
    let s = Point::new(d.x - c.x, d.y - c.y);
    let denom = r.x * s.y - r.y * s.x; // cross(r, s)

    let qp = Point::new(c.x - a.x, c.y - a.y);

    if denom.abs() < EPS {
        // Parallel — check if collinear
        let cross_qp_r = qp.x * r.y - qp.y * r.x;
        if cross_qp_r.abs() < EPS {
            return Intersection::Collinear;
        }
        return Intersection::None;
    }

    let t = (qp.x * s.y - qp.y * s.x) / denom;
    let u = (qp.x * r.y - qp.y * r.x) / denom;

    Intersection::Point { t, u }
}

/// Check whether segment PQ passes through the **interior** of segment AB.
///
/// "Interior" means strictly between the endpoints (excluding tangent touches
/// at endpoints, consistent with the competition's visibility definition).
pub fn segment_crosses_interior(p: Point, q: Point, a: Point, b: Point) -> bool {
    match segment_intersection(p, q, a, b) {
        Intersection::Point { t, u } => {
            // Both parameters strictly in (0, 1) means a proper crossing.
            // We use a small epsilon so that tangent/endpoint touches are NOT
            // counted as blocking (matching the problem's Definition 1).
            t > EPS && t < 1.0 - EPS && u > EPS && u < 1.0 - EPS
        }
        Intersection::Collinear => false, // Tangent / overlapping boundary — not blocking
        Intersection::None => false,
    }
}

// ---------------------------------------------------------------------------
// Polygon (building footprint)
// ---------------------------------------------------------------------------

/// A simple polygon representing a building footprint.
///
/// Vertices are stored in order (either CW or CCW).  The polygon is implicitly
/// closed: an edge connects `vertices[n-1]` back to `vertices[0]`.
#[derive(Clone, Debug)]
pub struct Polygon {
    pub id: usize,
    pub vertices: Vec<Point>,
}

impl Polygon {
    pub fn new(id: usize, vertices: Vec<Point>) -> Self {
        Self { id, vertices }
    }

    /// Number of edges.
    #[allow(dead_code)]
    pub fn num_edges(&self) -> usize {
        self.vertices.len()
    }

    /// Get the i-th edge as a Segment.
    #[allow(dead_code)]
    pub fn edge(&self, i: usize) -> Segment {
        let n = self.vertices.len();
        Segment::new(self.vertices[i], self.vertices[(i + 1) % n])
    }

    /// Iterator over all edges.
    pub fn edges(&self) -> impl Iterator<Item = Segment> + '_ {
        let n = self.vertices.len();
        (0..n).map(move |i| Segment::new(self.vertices[i], self.vertices[(i + 1) % n]))
    }

    /// Total perimeter length.
    pub fn perimeter(&self) -> f64 {
        self.edges().map(|e| e.length()).sum()
    }

    /// Signed area (positive if CCW, negative if CW).
    #[allow(dead_code)]
    pub fn signed_area(&self) -> f64 {
        let n = self.vertices.len();
        let mut area = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            area += self.vertices[i].x * self.vertices[j].y;
            area -= self.vertices[j].x * self.vertices[i].y;
        }
        area * 0.5
    }

    /// Axis-aligned bounding box: (min_x, min_y, max_x, max_y).
    pub fn bbox(&self) -> (f64, f64, f64, f64) {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for v in &self.vertices {
            min_x = min_x.min(v.x);
            min_y = min_y.min(v.y);
            max_x = max_x.max(v.x);
            max_y = max_y.max(v.y);
        }
        (min_x, min_y, max_x, max_y)
    }

    /// Centroid of the polygon.
    #[allow(dead_code)]
    pub fn centroid(&self) -> Point {
        let n = self.vertices.len() as f64;
        let sx: f64 = self.vertices.iter().map(|v| v.x).sum();
        let sy: f64 = self.vertices.iter().map(|v| v.y).sum();
        Point::new(sx / n, sy / n)
    }

    /// Check if a point lies strictly inside the polygon (ray casting).
    pub fn contains(&self, p: Point) -> bool {
        let n = self.vertices.len();
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let vi = self.vertices[i];
            let vj = self.vertices[j];
            if ((vi.y > p.y) != (vj.y > p.y))
                && (p.x < (vj.x - vi.x) * (p.y - vi.y) / (vj.y - vi.y) + vi.x)
            {
                inside = !inside;
            }
            j = i;
        }
        inside
    }
}

// ---------------------------------------------------------------------------
// R-tree integration
// ---------------------------------------------------------------------------

use rstar::{RTreeObject, AABB};

/// Wrapper for inserting polygons into an R-tree by their bounding box.
#[derive(Clone, Debug)]
pub struct PolygonEnvelope {
    pub polygon_id: usize,
    pub bbox: AABB<[f64; 2]>,
}

impl RTreeObject for PolygonEnvelope {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        self.bbox
    }
}

impl PolygonEnvelope {
    pub fn from_polygon(poly: &Polygon) -> Self {
        let (min_x, min_y, max_x, max_y) = poly.bbox();
        Self {
            polygon_id: poly.id,
            bbox: AABB::from_corners([min_x, min_y], [max_x, max_y]),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_distance() {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(3.0, 4.0);
        assert!((a.dist(b) - 5.0).abs() < EPS);
    }

    #[test]
    fn test_cross_product() {
        let o = Point::new(0.0, 0.0);
        let a = Point::new(1.0, 0.0);
        let b = Point::new(0.0, 1.0);
        assert!((o.cross(a, b) - 1.0).abs() < EPS);
    }

    #[test]
    fn test_segment_intersection() {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(2.0, 2.0);
        let c = Point::new(0.0, 2.0);
        let d = Point::new(2.0, 0.0);
        match segment_intersection(a, b, c, d) {
            Intersection::Point { t, u } => {
                assert!((t - 0.5).abs() < EPS);
                assert!((u - 0.5).abs() < EPS);
            }
            _ => panic!("Expected point intersection"),
        }
    }

    #[test]
    fn test_segment_tangent_not_blocking() {
        // Line from (0,0) to (2,0) and point touching at (1,0) going up
        let p = Point::new(0.0, 1.0);
        let q = Point::new(2.0, 1.0);
        let a = Point::new(1.0, 1.0); // endpoint on the line
        let b = Point::new(1.0, 2.0);
        // This should NOT count as crossing the interior
        assert!(!segment_crosses_interior(p, q, a, b));
    }

    #[test]
    fn test_polygon_contains() {
        let square = Polygon::new(
            0,
            vec![
                Point::new(0.0, 0.0),
                Point::new(2.0, 0.0),
                Point::new(2.0, 2.0),
                Point::new(0.0, 2.0),
            ],
        );
        assert!(square.contains(Point::new(1.0, 1.0)));
        assert!(!square.contains(Point::new(3.0, 1.0)));
    }

    #[test]
    fn test_polygon_perimeter() {
        let square = Polygon::new(
            0,
            vec![
                Point::new(0.0, 0.0),
                Point::new(1.0, 0.0),
                Point::new(1.0, 1.0),
                Point::new(0.0, 1.0),
            ],
        );
        assert!((square.perimeter() - 4.0).abs() < EPS);
    }
}
