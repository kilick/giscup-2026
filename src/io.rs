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

use crate::geometry::{Point, Polygon};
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
    pub id: Option<usize>,
    /// Coordinates as a list of [x, y] pairs.
    pub coordinates: Vec<[f64; 2]>,
}

/// Parsed input dataset.
pub struct Dataset {
    pub buildings: Vec<Polygon>,
}

/// Parse buildings from a JSON file containing an array of building records.
pub fn parse_json(path: &Path) -> io::Result<Dataset> {
    let content = fs::read_to_string(path)?;
    let records: Vec<BuildingRecord> =
        serde_json::from_str(&content).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let buildings: Vec<Polygon> = records
        .into_iter()
        .enumerate()
        .map(|(idx, rec)| {
            let id = rec.id.unwrap_or(idx);
            let vertices: Vec<Point> = rec
                .coordinates
                .into_iter()
                .map(|[x, y]| Point::new(x, y))
                .collect();
            Polygon::new(id, vertices)
        })
        .collect();

    Ok(Dataset { buildings })
}

/// Parse buildings from a simple CSV/TSV format:
///   building_id, x1, y1, x2, y2, x3, y3, ...
/// One building per line.
pub fn parse_csv(path: &Path) -> io::Result<Dataset> {
    let content = fs::read_to_string(path)?;
    let mut buildings = Vec::new();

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

        let id: usize = parts[0].parse().unwrap_or(line_idx);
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
            buildings.push(Polygon::new(id, vertices));
        }
    }

    Ok(Dataset { buildings })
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
    pub serviced_building_ids: Vec<usize>,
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
        let ids: Vec<String> = result
            .serviced_building_ids
            .iter()
            .map(|id| id.to_string())
            .collect();
        writeln!(writer, "{}", ids.join(","))?;
    }

    Ok(())
}

/// Write submission to a file.
pub fn write_submission_file(path: &Path, results: &[SubProblemResult]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    write_submission(&mut file, results)
}
