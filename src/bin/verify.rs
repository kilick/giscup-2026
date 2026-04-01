//! Submission verifier for GIS Cup 2026.
//!
//! Independently verifies a submission file against the input buildings:
//! 1. Parses submission antenna positions and claimed serviced buildings
//! 2. Verifies all antennas are on building perimeters (within tolerance)
//! 3. Independently computes coverage using exact `is_visible()` + adaptive
//!    arc length
//! 4. Reports claimed vs verified scores and any discrepancies
//!
//! Usage:
//!   cargo run --bin verify -- --input data/test.json --submission submission.txt \
//!     --tau 0.3,0.5,0.7 --k 50,100,200

use clap::Parser;
use giscup_2026::geometry::{Point, Polygon, PolygonEnvelope};
use giscup_2026::visibility::compute_coverage_from_set;
use rstar::RTree;
use std::collections::HashSet;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "verify")]
#[command(about = "Verify a GIS Cup 2026 submission against input buildings")]
struct Args {
    /// Path to the building footprints input file.
    #[arg(short, long)]
    input: PathBuf,

    /// Path to the submission file to verify.
    #[arg(short, long)]
    submission: PathBuf,

    /// Threshold values (comma-separated, must match submission order).
    #[arg(short, long, value_delimiter = ',')]
    tau: Vec<f64>,

    /// Number of antennas values (comma-separated, must match submission order).
    #[arg(short, long, value_delimiter = ',')]
    k: Vec<usize>,

    /// Tolerance for on-perimeter check (distance in coordinate units).
    #[arg(long, default_value = "0.001")]
    tolerance: f64,

    /// Verbose: print per-building coverage details for discrepancies.
    #[arg(long, default_value = "false")]
    verbose: bool,
}

/// A parsed sub-problem from the submission file.
struct SubmissionEntry {
    tau: f64,
    k: usize,
    antennas: Vec<Point>,
    claimed_building_ids: Vec<String>,
}

/// Parse the submission file.
///
/// Format per sub-problem (3 lines):
///   Line 1: (τ, k)
///   Line 2: (x1,y1),(x2,y2),...
///   Line 3: id1,id2,...
fn parse_submission(path: &std::path::Path) -> Result<Vec<SubmissionEntry>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read submission: {}", e))?;

    let lines: Vec<&str> = content.lines().collect();
    if lines.len() % 3 != 0 {
        return Err(format!(
            "Submission has {} lines, expected multiple of 3",
            lines.len()
        ));
    }

    let mut entries = Vec::new();
    for chunk in lines.chunks(3) {
        let header = chunk[0].trim();
        let coords_line = chunk[1].trim();
        let ids_line = chunk[2].trim();

        // Parse header: (τ, k)
        let header = header.trim_start_matches('(').trim_end_matches(')');
        let parts: Vec<&str> = header.split(',').map(|s| s.trim()).collect();
        if parts.len() != 2 {
            return Err(format!("Invalid header: {:?}", chunk[0]));
        }
        let tau: f64 = parts[0]
            .parse()
            .map_err(|_| format!("Invalid tau: {:?}", parts[0]))?;
        let k: usize = parts[1]
            .parse()
            .map_err(|_| format!("Invalid k: {:?}", parts[1]))?;

        // Parse antennas: (x1,y1),(x2,y2),...
        let antennas = parse_antenna_coords(coords_line)?;

        // Parse building IDs
        let claimed_building_ids: Vec<String> = if ids_line.is_empty() {
            Vec::new()
        } else {
            ids_line.split(',').map(|s| s.trim().to_string()).collect()
        };

        entries.push(SubmissionEntry {
            tau,
            k,
            antennas,
            claimed_building_ids,
        });
    }

    Ok(entries)
}

/// Parse antenna coordinates from a line like "(x1,y1),(x2,y2),..."
fn parse_antenna_coords(line: &str) -> Result<Vec<Point>, String> {
    if line.is_empty() {
        return Ok(Vec::new());
    }

    let mut antennas = Vec::new();
    let mut chars = line.chars().peekable();

    while chars.peek().is_some() {
        // Skip whitespace and commas between coordinate pairs
        while chars.peek().map_or(false, |c| *c == ',' || c.is_whitespace()) {
            chars.next();
        }
        if chars.peek().is_none() {
            break;
        }

        // Expect '('
        if chars.next() != Some('(') {
            return Err(format!("Expected '(' in antenna coordinates"));
        }

        // Read x value (up to ',')
        let mut x_str = String::new();
        while chars.peek().map_or(false, |c| *c != ',') {
            x_str.push(chars.next().unwrap());
        }
        chars.next(); // skip ','

        // Read y value (up to ')')
        let mut y_str = String::new();
        while chars.peek().map_or(false, |c| *c != ')') {
            y_str.push(chars.next().unwrap());
        }
        chars.next(); // skip ')'

        let x: f64 = x_str
            .trim()
            .parse()
            .map_err(|_| format!("Invalid x coordinate: {:?}", x_str))?;
        let y: f64 = y_str
            .trim()
            .parse()
            .map_err(|_| format!("Invalid y coordinate: {:?}", y_str))?;

        antennas.push(Point::new(x, y));
    }

    Ok(antennas)
}

/// Check if a point is on the perimeter of any building, within tolerance.
/// Returns the building index if found, or None.
fn point_on_perimeter(
    point: Point,
    buildings: &[Polygon],
    tolerance: f64,
) -> Option<usize> {
    let tol_sq = tolerance * tolerance;

    for (bid, building) in buildings.iter().enumerate() {
        for edge in building.edges() {
            // Distance from point to segment
            let dist_sq = point_to_segment_dist_sq(point, edge.a, edge.b);
            if dist_sq <= tol_sq {
                return Some(bid);
            }
        }
    }
    None
}

/// Squared distance from point P to segment AB.
fn point_to_segment_dist_sq(p: Point, a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;

    if len_sq < 1e-15 {
        // Degenerate segment (a == b)
        let ex = p.x - a.x;
        let ey = p.y - a.y;
        return ex * ex + ey * ey;
    }

    // Project P onto AB, clamped to [0, 1]
    let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq;
    let t = t.max(0.0).min(1.0);

    let proj_x = a.x + t * dx;
    let proj_y = a.y + t * dy;
    let ex = p.x - proj_x;
    let ey = p.y - proj_y;
    ex * ex + ey * ey
}

fn main() {
    env_logger::init();
    let args = Args::parse();

    // ── Parse input ──────────────────────────────────────────────────────
    println!("Loading buildings from {:?}...", args.input);
    let dataset =
        giscup_2026::io::parse_input(&args.input).expect("Failed to parse input file");
    let buildings = dataset.buildings;
    let original_ids = dataset.original_ids;
    let n = buildings.len();
    println!("Loaded {} buildings", n);

    // Build ID lookup: original_id -> internal index
    let id_to_idx: std::collections::HashMap<&str, usize> = original_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    // Build R-tree for visibility checks
    let envelopes: Vec<PolygonEnvelope> = buildings
        .iter()
        .map(|b| PolygonEnvelope::from_polygon(b))
        .collect();
    let rtree = RTree::bulk_load(envelopes);

    // ── Parse submission ─────────────────────────────────────────────────
    println!("Parsing submission from {:?}...", args.submission);
    let entries = parse_submission(&args.submission).expect("Failed to parse submission");
    println!("Found {} sub-problems in submission", entries.len());

    // Build expected (tau, k) pairs
    let mut expected: Vec<(f64, usize)> = Vec::new();
    for &tau in &args.tau {
        for &k in &args.k {
            expected.push((tau, k));
        }
    }

    // ── Verify each sub-problem ──────────────────────────────────────────
    let mut all_ok = true;
    let mut total_claimed = 0usize;
    let mut total_verified = 0usize;

    for (ei, entry) in entries.iter().enumerate() {
        println!();
        println!(
            "━━━ Sub-problem {} of {}: τ={}, k={} ━━━",
            ei + 1,
            entries.len(),
            entry.tau,
            entry.k
        );

        // Check expected (tau, k) match
        if ei < expected.len() {
            let (exp_tau, exp_k) = expected[ei];
            if (entry.tau - exp_tau).abs() > 1e-6 || entry.k != exp_k {
                println!(
                    "  WARNING: expected (τ={}, k={}), got (τ={}, k={})",
                    exp_tau, exp_k, entry.tau, entry.k
                );
                all_ok = false;
            }
        }

        // Check antenna count
        if entry.antennas.len() > entry.k {
            println!(
                "  ERROR: {} antennas exceed k={}",
                entry.antennas.len(),
                entry.k
            );
            all_ok = false;
        } else {
            println!("  Antennas: {}/{}", entry.antennas.len(), entry.k);
        }

        // Verify all antennas are on building perimeters
        let mut on_perimeter_count = 0;
        let mut off_perimeter = Vec::new();
        for (ai, &ant) in entry.antennas.iter().enumerate() {
            if point_on_perimeter(ant, &buildings, args.tolerance).is_some() {
                on_perimeter_count += 1;
            } else {
                off_perimeter.push(ai);
            }
        }
        if off_perimeter.is_empty() {
            println!(
                "  Perimeter check: all {} antennas on building perimeters (tol={})",
                on_perimeter_count, args.tolerance
            );
        } else {
            println!(
                "  ERROR: {} antennas NOT on any building perimeter (tol={}):",
                off_perimeter.len(),
                args.tolerance
            );
            for &ai in off_perimeter.iter().take(10) {
                let ant = entry.antennas[ai];
                println!("    antenna #{}: ({}, {})", ai, ant.x, ant.y);
            }
            if off_perimeter.len() > 10 {
                println!("    ... and {} more", off_perimeter.len() - 10);
            }
            all_ok = false;
        }

        // Independently compute coverage for all buildings
        println!("  Computing verified coverage (exact is_visible)...");
        let mut verified_serviced: Vec<usize> = Vec::new();
        for (bid, building) in buildings.iter().enumerate() {
            let coverage =
                compute_coverage_from_set(&entry.antennas, building, &buildings, &rtree);
            if coverage >= entry.tau {
                verified_serviced.push(bid);
            }
        }
        let verified_score = verified_serviced.len();
        let verified_ids: HashSet<usize> = verified_serviced.iter().copied().collect();

        // Compare claimed vs verified
        let claimed_score = entry.claimed_building_ids.len();
        let claimed_indices: HashSet<usize> = entry
            .claimed_building_ids
            .iter()
            .filter_map(|id| id_to_idx.get(id.as_str()).copied())
            .collect();

        // Find discrepancies
        let false_positives: Vec<usize> = claimed_indices
            .difference(&verified_ids)
            .copied()
            .collect();
        let false_negatives: Vec<usize> = verified_ids
            .difference(&claimed_indices)
            .copied()
            .collect();
        let unknown_ids: Vec<&str> = entry
            .claimed_building_ids
            .iter()
            .filter(|id| !id_to_idx.contains_key(id.as_str()))
            .map(|s| s.as_str())
            .collect();

        total_claimed += claimed_score;
        total_verified += verified_score;

        println!("  Claimed score:  {}/{}", claimed_score, n);
        println!("  Verified score: {}/{}", verified_score, n);
        println!(
            "  Coverage: {:.1}%",
            verified_score as f64 / n as f64 * 100.0
        );

        if !unknown_ids.is_empty() {
            println!(
                "  WARNING: {} claimed building IDs not found in input",
                unknown_ids.len()
            );
            if args.verbose {
                for id in unknown_ids.iter().take(10) {
                    println!("    unknown ID: {}", id);
                }
            }
            all_ok = false;
        }

        if !false_positives.is_empty() {
            println!(
                "  DISCREPANCY: {} buildings claimed but NOT verified (false positives)",
                false_positives.len()
            );
            if args.verbose {
                for &bid in false_positives.iter().take(10) {
                    let cov = compute_coverage_from_set(
                        &entry.antennas,
                        &buildings[bid],
                        &buildings,
                        &rtree,
                    );
                    println!(
                        "    building {} ({}): coverage={:.4}, needed={}",
                        bid, original_ids[bid], cov, entry.tau
                    );
                }
            }
            all_ok = false;
        }

        if !false_negatives.is_empty() {
            println!(
                "  NOTE: {} buildings verified but NOT claimed (missed opportunities)",
                false_negatives.len()
            );
        }

        if false_positives.is_empty() && unknown_ids.is_empty() {
            println!("  PASS: all claimed buildings verified correctly");
        }
    }

    // ── Summary ──────────────────────────────────────────────────────────
    println!();
    println!("════════════════════════════════════════════════════════════");
    println!("VERIFICATION SUMMARY");
    println!("════════════════════════════════════════════════════════════");
    println!("Sub-problems:   {}", entries.len());
    println!("Total claimed:  {}", total_claimed);
    println!("Total verified: {}", total_verified);
    if total_claimed > 0 {
        let accuracy = total_verified as f64 / total_claimed as f64 * 100.0;
        println!("Accuracy:       {:.1}%", accuracy);
    }

    if all_ok {
        println!("Result:         PASS — all scores verified correctly");
        std::process::exit(0);
    } else {
        println!("Result:         FAIL — discrepancies found (see above)");
        std::process::exit(1);
    }
}
