//! Shared SVG rendering library for GIS Cup 2026.
//!
//! Provides a coordinate transform from world space to SVG pixel space,
//! and a top-level `render_svg` function for building datasets and solver
//! results.

use crate::geometry::{Point, Polygon};
use crate::visibility::EdgeVisibility;
use std::fmt::Write as FmtWrite;

// ---------------------------------------------------------------------------
// Color scheme
// ---------------------------------------------------------------------------

/// Color palette for SVG output.
pub struct SvgColors {
    pub background: &'static str,
    pub building_default: &'static str,
    pub building_serviced: &'static str,
    pub building_stroke_default: &'static str,
    pub building_stroke_serviced: &'static str,
    pub antenna: &'static str,
    pub antenna_stroke: &'static str,
}

impl Default for SvgColors {
    /// Dark theme defaults.
    fn default() -> Self {
        Self {
            background: "#1a1a2e",
            building_default: "#4a6fa5",
            building_serviced: "#2d7a4f",
            building_stroke_default: "#7ba3d4",
            building_stroke_serviced: "#5aba80",
            antenna: "#ff4444",
            antenna_stroke: "#ffffff",
        }
    }
}

// ---------------------------------------------------------------------------
// Transform: world → SVG pixels
// ---------------------------------------------------------------------------

/// Affine transform from world coordinates to SVG pixel coordinates.
///
/// SVG origin is top-left; world origin is bottom-left.  The Y axis is
/// flipped during the transform.
pub struct SvgTransform {
    min_x: f64,
    min_y: f64,
    scale: f64,
    pad: f64,
    draw_h: f64,
}

impl SvgTransform {
    /// Build a transform that fits all `buildings` into a `canvas_size × canvas_size`
    /// pixel canvas with `padding` pixels of whitespace on each side.
    pub fn new(buildings: &[Polygon], canvas_size: usize, padding: f64) -> Self {
        let draw = canvas_size as f64 - padding * 2.0;
        let mut mn_x = f64::INFINITY;
        let mut mn_y = f64::INFINITY;
        let mut mx_x = f64::NEG_INFINITY;
        let mut mx_y = f64::NEG_INFINITY;
        for poly in buildings {
            for v in &poly.vertices {
                mn_x = mn_x.min(v.x);
                mn_y = mn_y.min(v.y);
                mx_x = mx_x.max(v.x);
                mx_y = mx_y.max(v.y);
            }
        }
        let w = (mx_x - mn_x).max(1.0);
        let h = (mx_y - mn_y).max(1.0);
        let scale = (draw / w).min(draw / h);
        Self { min_x: mn_x, min_y: mn_y, scale, pad: padding, draw_h: draw }
    }

    /// Map a world X coordinate to SVG pixel X.
    #[inline]
    pub fn wx_to_svg(&self, wx: f64) -> f64 {
        self.pad + (wx - self.min_x) * self.scale
    }

    /// Map a world Y coordinate to SVG pixel Y (Y axis flipped).
    #[inline]
    pub fn wy_to_svg(&self, wy: f64) -> f64 {
        self.pad + self.draw_h - (wy - self.min_y) * self.scale
    }

    /// Map a world `Point` to an SVG `(px, py)` pixel pair.
    #[inline]
    pub fn point_to_svg(&self, p: Point) -> (f64, f64) {
        (self.wx_to_svg(p.x), self.wy_to_svg(p.y))
    }

    /// Build an SVG path data string for a polygon: `"M x,y L x,y ... Z"`.
    pub fn poly_path(&self, poly: &Polygon) -> String {
        let mut out = String::new();
        for (i, v) in poly.vertices.iter().enumerate() {
            let (px, py) = self.point_to_svg(*v);
            if i == 0 {
                write!(out, "M {:.2},{:.2}", px, py).unwrap();
            } else {
                write!(out, " L {:.2},{:.2}", px, py).unwrap();
            }
        }
        out.push_str(" Z");
        out
    }
}

// ---------------------------------------------------------------------------
// render_svg
// ---------------------------------------------------------------------------

/// Render buildings and an optional solver result to an SVG string.
///
/// * `buildings`     — all building polygons
/// * `antennas`      — antenna positions (drawn as red dots)
/// * `serviced_ids`  — building IDs that are considered "serviced" (drawn green)
/// * `canvas_size`   — output canvas dimension in pixels (square)
/// * `padding`       — padding around the scene in pixels
/// * `colors`        — color palette
/// * `title`         — title text rendered at top-left
pub fn render_svg(
    buildings: &[Polygon],
    antennas: &[Point],
    serviced_ids: &[usize],
    canvas_size: usize,
    padding: f64,
    colors: &SvgColors,
    title: &str,
) -> String {
    let t = SvgTransform::new(buildings, canvas_size, padding);
    let c = canvas_size;

    // Build a fast lookup set for serviced IDs.
    let serviced_set: std::collections::HashSet<usize> =
        serviced_ids.iter().cloned().collect();

    let mut s = String::with_capacity(64 * 1024);

    // SVG header
    write!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{c}\" height=\"{c}\" viewBox=\"0 0 {c} {c}\">\n"
    )
    .unwrap();

    // Background
    write!(
        s,
        "  <rect width=\"{c}\" height=\"{c}\" fill=\"{bg}\"/>\n",
        bg = colors.background
    )
    .unwrap();

    // Buildings
    for poly in buildings {
        let path = t.poly_path(poly);
        let (fill, stroke) = if serviced_set.contains(&poly.id) {
            (colors.building_serviced, colors.building_stroke_serviced)
        } else {
            (colors.building_default, colors.building_stroke_default)
        };
        write!(
            s,
            "  <path d=\"{path}\" fill=\"{fill}\" fill-opacity=\"0.85\" stroke=\"{stroke}\" stroke-width=\"1\"/>\n"
        )
        .unwrap();
    }

    // Antenna dots
    let antenna_r = (canvas_size as f64 * 4.0 / 900.0).max(2.0);
    let glow_r = antenna_r * 2.0;
    for ant in antennas {
        let (ax, ay) = t.point_to_svg(*ant);
        // Glow halo
        write!(
            s,
            "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"{glow_r:.1}\" fill=\"{ant_color}\" fill-opacity=\"0.3\"/>\n",
            ant_color = colors.antenna
        )
        .unwrap();
        // Solid dot
        write!(
            s,
            "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"{antenna_r:.1}\" fill=\"{ant_color}\" stroke=\"{ant_stroke}\" stroke-width=\"1.2\"/>\n",
            ant_color = colors.antenna,
            ant_stroke = colors.antenna_stroke
        )
        .unwrap();
    }

    // Title text
    if !title.is_empty() {
        // Escape XML special chars in the title
        let safe_title = title
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        write!(
            s,
            "  <text x=\"14\" y=\"20\" fill=\"#cccccc\" font-size=\"13\" font-family=\"monospace\" dominant-baseline=\"middle\">{safe_title}</text>\n"
        )
        .unwrap();
    }

    s.push_str("</svg>\n");
    s
}

/// Render buildings with illuminated edge highlights showing which portions
/// of each building's perimeter are visible from the placed antennas.
///
/// * `edge_vis`   — per-building edge visibility (indexed same as `buildings`)
/// * `coverages`  — per-building coverage fraction (0.0–1.0)
/// * `tau`        — threshold for "serviced" status
pub fn render_svg_with_coverage(
    buildings: &[Polygon],
    antennas: &[Point],
    serviced_ids: &[usize],
    edge_vis: &[EdgeVisibility],
    coverages: &[f64],
    tau: f64,
    canvas_size: usize,
    padding: f64,
    colors: &SvgColors,
    title: &str,
) -> String {
    let t = SvgTransform::new(buildings, canvas_size, padding);
    let c = canvas_size;

    let serviced_set: std::collections::HashSet<usize> =
        serviced_ids.iter().cloned().collect();

    let mut s = String::with_capacity(128 * 1024);

    // SVG header
    write!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{c}\" height=\"{c}\" viewBox=\"0 0 {c} {c}\">\n"
    ).unwrap();

    // Background
    write!(s, "  <rect width=\"{c}\" height=\"{c}\" fill=\"{bg}\"/>\n", bg = colors.background).unwrap();

    // Buildings (filled polygons)
    for poly in buildings {
        let path = t.poly_path(poly);
        let (fill, stroke) = if serviced_set.contains(&poly.id) {
            (colors.building_serviced, colors.building_stroke_serviced)
        } else {
            (colors.building_default, colors.building_stroke_default)
        };
        write!(
            s,
            "  <path d=\"{path}\" fill=\"{fill}\" fill-opacity=\"0.85\" stroke=\"{stroke}\" stroke-width=\"0.5\"/>\n"
        ).unwrap();
    }

    // Edge illumination highlights + collect visible segment endpoints for sight lines
    let vis_color_serviced = "#7dff7d";
    let vis_color_partial = "#ffcc44";
    let vis_width = (canvas_size as f64 * 3.0 / 900.0).max(1.5);

    // Collect all visible segment endpoints per building (in world coords)
    let mut building_vis_endpoints: Vec<Vec<Point>> = vec![Vec::new(); buildings.len()];

    for (bi, poly) in buildings.iter().enumerate() {
        if bi >= edge_vis.len() {
            break;
        }
        let ev = &edge_vis[bi];
        let vis_color = if serviced_set.contains(&poly.id) {
            vis_color_serviced
        } else {
            vis_color_partial
        };
        for (ei, edge) in poly.edges().enumerate() {
            if ei >= ev.edges.len() {
                break;
            }
            for seg in &ev.edges[ei] {
                let p1 = edge.at(seg.t_start);
                let p2 = edge.at(seg.t_end);
                building_vis_endpoints[bi].push(p1);
                building_vis_endpoints[bi].push(p2);
                let (x1, y1) = t.point_to_svg(p1);
                let (x2, y2) = t.point_to_svg(p2);
                write!(
                    s,
                    "  <line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{vis_color}\" stroke-width=\"{vis_width:.1}\" stroke-opacity=\"0.9\" stroke-linecap=\"round\"/>\n"
                ).unwrap();
            }
        }
    }

    // Sight lines: thin lines from the nearest antenna to the start/end
    // of each visible segment on each building.
    let sight_line_opacity = "0.15";
    let sight_line_width = "0.4";
    for (bi, endpoints) in building_vis_endpoints.iter().enumerate() {
        let sl_color = if bi < buildings.len() && serviced_set.contains(&buildings[bi].id) {
            vis_color_serviced
        } else {
            vis_color_partial
        };
        for &ep in endpoints {
            // Find nearest antenna
            let mut best_ant = None;
            let mut best_dist_sq = f64::MAX;
            for &ant in antennas {
                let dx = ant.x - ep.x;
                let dy = ant.y - ep.y;
                let d2 = dx * dx + dy * dy;
                if d2 < best_dist_sq {
                    best_dist_sq = d2;
                    best_ant = Some(ant);
                }
            }
            if let Some(ant) = best_ant {
                let (ax, ay) = t.point_to_svg(ant);
                let (ex, ey) = t.point_to_svg(ep);
                write!(
                    s,
                    "  <line x1=\"{ax:.2}\" y1=\"{ay:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"{sl_color}\" stroke-width=\"{sight_line_width}\" stroke-opacity=\"{sight_line_opacity}\"/>\n"
                ).unwrap();
            }
        }
    }

    // Antenna dots
    let antenna_r = (canvas_size as f64 * 4.0 / 900.0).max(2.0);
    let glow_r = antenna_r * 2.0;
    for ant in antennas {
        let (ax, ay) = t.point_to_svg(*ant);
        write!(
            s,
            "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"{glow_r:.1}\" fill=\"{ac}\" fill-opacity=\"0.3\"/>\n",
            ac = colors.antenna
        ).unwrap();
        write!(
            s,
            "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"{antenna_r:.1}\" fill=\"{ac}\" stroke=\"{as_}\" stroke-width=\"1.2\"/>\n",
            ac = colors.antenna,
            as_ = colors.antenna_stroke
        ).unwrap();
    }

    // Coverage labels: show coverage % at each building's centroid.
    // Bold if the building meets the tau threshold.
    let label_size = (canvas_size as f64 * 7.0 / 900.0).max(5.0).min(10.0);
    for (bi, poly) in buildings.iter().enumerate() {
        let cov = if bi < coverages.len() { coverages[bi] } else { 0.0 };
        let cx = poly.vertices.iter().map(|v| v.x).sum::<f64>() / poly.vertices.len() as f64;
        let cy = poly.vertices.iter().map(|v| v.y).sum::<f64>() / poly.vertices.len() as f64;
        let (px, py) = t.point_to_svg(Point::new(cx, cy));
        let pct = (cov * 100.0).min(100.0);
        let is_serviced = serviced_set.contains(&poly.id);
        let font_weight = if is_serviced { "bold" } else { "normal" };
        let fill_color = if is_serviced { "#ffffff" } else { "#cccccc" };
        write!(
            s,
            "  <text x=\"{px:.1}\" y=\"{py:.1}\" fill=\"{fill_color}\" font-size=\"{label_size:.0}\" font-family=\"monospace\" font-weight=\"{font_weight}\" text-anchor=\"middle\" dominant-baseline=\"middle\" stroke=\"#000000\" stroke-width=\"0.3\" paint-order=\"stroke\">{pct:.0}%</text>\n"
        ).unwrap();
    }

    // Title
    if !title.is_empty() {
        let safe_title = title.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        write!(
            s,
            "  <text x=\"14\" y=\"20\" fill=\"#cccccc\" font-size=\"13\" font-family=\"monospace\" dominant-baseline=\"middle\">{safe_title}</text>\n"
        ).unwrap();
    }

    // Legend
    let ly = canvas_size as f64 - 14.0;
    write!(s, "  <line x1=\"10\" y1=\"{ly:.0}\" x2=\"22\" y2=\"{ly:.0}\" stroke=\"{vis_color_serviced}\" stroke-width=\"3\" stroke-linecap=\"round\"/>\n").unwrap();
    write!(s, "  <text x=\"28\" y=\"{ly:.0}\" fill=\"#ccc\" font-size=\"11\" font-family=\"sans-serif\" dominant-baseline=\"middle\">visible (serviced)  τ={tau}</text>\n").unwrap();
    let ly2 = ly - 16.0;
    write!(s, "  <line x1=\"10\" y1=\"{ly2:.0}\" x2=\"22\" y2=\"{ly2:.0}\" stroke=\"{vis_color_partial}\" stroke-width=\"3\" stroke-linecap=\"round\"/>\n").unwrap();
    write!(s, "  <text x=\"28\" y=\"{ly2:.0}\" fill=\"#ccc\" font-size=\"11\" font-family=\"sans-serif\" dominant-baseline=\"middle\">visible (not serviced)</text>\n").unwrap();

    s.push_str("</svg>\n");
    s
}
