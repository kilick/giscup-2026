//! Input parsing and output formatting for the GIS Cup submission.
//!
//! Input format: building footprints from the GlobalMLBuildingFootprints dataset,
//! projected into a planar coordinate system. Expected to be JSON or similar.
//!
//! Output format (per the problem spec):
//! For each of the 9 sub-problems, three lines:
//!   1. (τ, k)
//!   2. Comma-separated list of k coordinates: (x1,y1),(x2,y2),...
//!   3. Comma-separated list of serviced building IDs

use crate::geometry::{Point, Polygon, EPS};
use log::info;
use serde::Deserialize;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

// ---------------------------------------------------------------------------
// Input parsing
// ---------------------------------------------------------------------------

/// A building footprint as it might appear in the input file.
/// We support both GeoJSON-like and simple coordinate-list formats.
#[derive(Deserialize, Debug)]
pub struct BuildingRecord {
    /// Building ID (may be string or integer in input).
    pub id: Option<serde_json::Value>,
    /// Coordinates as a list of [x, y] pairs.
    pub coordinates: Vec<[f64; 2]>,
}

/// Parsed input dataset.
pub struct Dataset {
    pub buildings: Vec<Polygon>,
    /// Original building IDs from the input file, for use in submission output.
    /// Index-aligned with `buildings`: `original_ids[i]` is the original ID of `buildings[i]`.
    pub original_ids: Vec<String>,
}

/// Clean up polygon vertices:
/// 1. Strip duplicate closing vertex (GeoJSON repeats first vertex at end).
/// 2. Enforce CCW winding order (reverse if CW).
fn normalize_polygon(poly: &mut Polygon) {
    // Strip closing duplicate vertex
    if poly.vertices.len() > 3 {
        let first = poly.vertices[0];
        let last = poly.vertices[poly.vertices.len() - 1];
        if (first.x - last.x).abs() < EPS && (first.y - last.y).abs() < EPS {
            poly.vertices.pop();
        }
    }
    // Enforce CCW winding (positive signed area)
    if poly.signed_area() < 0.0 {
        poly.vertices.reverse();
    }
}

/// Parse buildings from a JSON file containing an array of building records.
pub fn parse_json(path: &Path) -> io::Result<Dataset> {
    let content = fs::read_to_string(path)?;
    let records: Vec<BuildingRecord> =
        serde_json::from_str(&content).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut buildings = Vec::with_capacity(records.len());
    let mut original_ids = Vec::with_capacity(records.len());

    for (idx, rec) in records.into_iter().enumerate() {
        let orig_id = match rec.id {
            Some(serde_json::Value::Number(n)) => n.to_string(),
            Some(serde_json::Value::String(s)) => s,
            _ => idx.to_string(),
        };
        original_ids.push(orig_id);

        let vertices: Vec<Point> = rec
            .coordinates
            .into_iter()
            .map(|[x, y]| Point::new(x, y))
            .collect();
        let mut poly = Polygon::new(idx, vertices);
        normalize_polygon(&mut poly);
        buildings.push(poly);
    }

    let n_total = buildings.len();
    info!("Parsed {n_total} buildings from JSON");
    Ok(Dataset { buildings, original_ids })
}

/// Parse buildings from a simple CSV/TSV format:
///   building_id, x1, y1, x2, y2, x3, y3, ...
/// One building per line.
pub fn parse_csv(path: &Path) -> io::Result<Dataset> {
    let content = fs::read_to_string(path)?;
    let mut buildings = Vec::new();
    let mut original_ids = Vec::new();
    let mut seq_idx: usize = 0;

    for (line_idx, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 7 {
            // Need at least id + 3 vertices (6 coords)
            continue;
        }

        let orig_id = parts[0].to_string();
        let coords: Vec<f64> = parts[1..]
            .iter()
            .filter_map(|s| s.parse().ok())
            .collect();

        let vertices: Vec<Point> = coords
            .chunks(2)
            .filter(|c| c.len() == 2)
            .map(|c| Point::new(c[0], c[1]))
            .collect();

        if vertices.len() >= 3 {
            original_ids.push(orig_id);
            let mut poly = Polygon::new(seq_idx, vertices);
            normalize_polygon(&mut poly);
            buildings.push(poly);
            seq_idx += 1;
        }
    }

    Ok(Dataset { buildings, original_ids })
}

/// Auto-detect format and parse.
pub fn parse_input(path: &Path) -> io::Result<Dataset> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "json" | "geojson" => parse_json(path),
        "csv" | "tsv" | "txt" => parse_csv(path),
        _ => {
            // Try JSON first, then CSV
            parse_json(path).or_else(|_| parse_csv(path))
        }
    }
}

// ---------------------------------------------------------------------------
// Output formatting
// ---------------------------------------------------------------------------

/// A sub-problem result.
pub struct SubProblemResult {
    pub tau: f64,
    pub k: usize,
    pub antennas: Vec<Point>,
    pub serviced_building_ids: Vec<String>,
}

/// Write the competition submission output.
pub fn write_submission<W: Write>(
    writer: &mut W,
    results: &[SubProblemResult],
) -> io::Result<()> {
    for result in results {
        // Line 1: (τ, k)
        writeln!(writer, "({}, {})", result.tau, result.k)?;

        // Line 2: comma-separated coordinates
        let coords: Vec<String> = result
            .antennas
            .iter()
            .map(|p| format!("({},{})", p.x, p.y))
            .collect();
        writeln!(writer, "{}", coords.join(","))?;

        // Line 3: comma-separated building IDs
        writeln!(writer, "{}", result.serviced_building_ids.join(","))?;
    }

    Ok(())
}

/// Write submission to a file.
pub fn write_submission_file(path: &Path, results: &[SubProblemResult]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    write_submission(&mut file, results)
}
