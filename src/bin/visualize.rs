//! SVG visualizer for GIS Cup 2026 datasets and solver results.
//!
//! Modes:
//!   1. Dataset only  — shows all buildings
//!   2. With results  — colors buildings by coverage status, overlays antennas
//!
//! Usage:
//!   # Just the dataset
//!   cargo run --bin visualize -- --input data/sample.json --output data/sample.svg
//!
//!   # Dataset + solver results
//!   cargo run --bin visualize -- --input data/sample.json \
//!       --submission data/submission.txt --tau 0.5 --k 5 \
//!       --output data/result.svg

use clap::Parser;
use serde::Deserialize;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(name = "visualize")]
#[command(about = "Render building dataset and solver results as SVG")]
struct Args {
    /// Building footprints JSON (input to the solver).
    #[arg(short, long)]
    input: PathBuf,

    /// Solver submission file (optional; enables result overlay).
    #[arg(long)]
    submission: Option<PathBuf>,

    /// Which sub-problem τ value to visualize. Required with --submission.
    #[arg(long)]
    tau: Option<f64>,

    /// Which sub-problem k value to visualize. Required with --submission.
    #[arg(long)]
    k: Option<usize>,

    /// Output SVG file.
    #[arg(short, long, default_value = "data/vis.svg")]
    output: PathBuf,

    /// Canvas size in pixels (square).
    #[arg(long, default_value = "900")]
    canvas: u32,

    /// Padding around the scene (pixels).
    #[arg(long, default_value = "30")]
    padding: u32,
}

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct BuildingRecord {
    id: Option<usize>,
    coordinates: Vec<[f64; 2]>,
}

struct Building {
    id: usize,
    coords: Vec<[f64; 2]>,
}

struct SubProblem {
    tau: f64,
    k: usize,
    antennas: Vec<[f64; 2]>,
    serviced_ids: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Submission parsing
// ---------------------------------------------------------------------------

fn parse_submission(text: &str) -> Vec<SubProblem> {
    let mut result = Vec::new();
    let mut lines = text.lines().peekable();
    while let Some(header) = lines.next() {
        let header = header.trim();
        if header.is_empty() {
            continue;
        }
        let inner = header.trim_start_matches('(').trim_end_matches(')');
        let mut parts = inner.splitn(2, ',');
        let tau: f64 = parts.next().unwrap_or("0").trim().parse().unwrap_or(0.0);
        let k: usize = parts.next().unwrap_or("0").trim().parse().unwrap_or(0);

        let coord_line = lines.next().unwrap_or("").trim();
        let antennas = parse_coord_list(coord_line);

        let id_line = lines.next().unwrap_or("").trim();
        let serviced_ids: Vec<usize> = id_line
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();

        result.push(SubProblem { tau, k, antennas, serviced_ids });
    }
    result
}

fn parse_coord_list(s: &str) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(open) = rest.find('(') {
        let close = rest[open..].find(')').map(|i| open + i).unwrap_or(rest.len());
        let inner = &rest[open + 1..close];
        let mut it = inner.splitn(2, ',');
        if let (Some(xs), Some(ys)) = (it.next(), it.next()) {
            if let (Ok(x), Ok(y)) = (xs.trim().parse::<f64>(), ys.trim().parse::<f64>()) {
                out.push([x, y]);
            }
        }
        rest = &rest[close + 1..];
    }
    out
}

// ---------------------------------------------------------------------------
// Transform: world → SVG pixels
// ---------------------------------------------------------------------------

struct Transform {
    min_x: f64,
    min_y: f64,
    scale: f64,
    pad: f64,
    draw_h: f64,
}

impl Transform {
    fn new(buildings: &[Building], canvas: u32, padding: u32) -> Self {
        let pad = padding as f64;
        let draw = canvas as f64 - pad * 2.0;
        let (mut mn_x, mut mn_y) = (f64::INFINITY, f64::INFINITY);
        let (mut mx_x, mut mx_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for b in buildings {
            for &[x, y] in &b.coords {
                mn_x = mn_x.min(x); mn_y = mn_y.min(y);
                mx_x = mx_x.max(x); mx_y = mx_y.max(y);
            }
        }
        let w = (mx_x - mn_x).max(1.0);
        let h = (mx_y - mn_y).max(1.0);
        let scale = (draw / w).min(draw / h);
        Self { min_x: mn_x, min_y: mn_y, scale, pad, draw_h: draw }
    }

    fn pt(&self, x: f64, y: f64) -> (f64, f64) {
        let px = self.pad + (x - self.min_x) * self.scale;
        let py = self.pad + self.draw_h - (y - self.min_y) * self.scale;
        (px, py)
    }
}

// ---------------------------------------------------------------------------
// SVG rendering
// ---------------------------------------------------------------------------

const ANTENNA_COLORS: &[&str] = &[
    "#ff6b6b", "#ffd93d", "#6bcb77", "#4d96ff",
    "#ff922b", "#cc5de8", "#20c997", "#f06595",
    "#74c0fc", "#a9e34b",
];

fn render_svg(buildings: &[Building], sub: Option<&SubProblem>, t: &Transform, canvas: u32) -> String {
    let mut s = String::new();
    let c = canvas;

    // Header
    writeln!(s, r##"<svg xmlns="http://www.w3.org/2000/svg" width="{c}" height="{c}" viewBox="0 0 {c} {c}">"##).unwrap();
    writeln!(s, r##"  <rect width="{c}" height="{c}" fill="#1a1a2e"/>"##).unwrap();

    let serviced: std::collections::HashSet<usize> = sub
        .map(|sp| sp.serviced_ids.iter().cloned().collect())
        .unwrap_or_default();

    // Buildings
    for b in buildings {
        let pts: String = b.coords.iter().map(|&[x, y]| {
            let (px, py) = t.pt(x, y);
            format!("{px:.2},{py:.2} ")
        }).collect();
        let (fill, stroke, opacity) = if sub.is_none() {
            ("#4a6fa5", "#7ba3d4", "0.85")
        } else if serviced.contains(&b.id) {
            ("#2d7a4f", "#5aba80", "0.90")
        } else {
            ("#7a2d2d", "#ba5050", "0.75")
        };
        writeln!(s,
            "  <polygon points=\"{pts}\" fill=\"{fill}\" fill-opacity=\"{opacity}\" stroke=\"{stroke}\" stroke-width=\"1\"/>"
        ).unwrap();
    }

    // Antenna overlay
    if let Some(sp) = sub {
        // Centroids for service lines
        let centroids: Vec<(usize, f64, f64)> = buildings.iter()
            .filter(|b| serviced.contains(&b.id))
            .map(|b| {
                let cx = b.coords.iter().map(|v| v[0]).sum::<f64>() / b.coords.len() as f64;
                let cy = b.coords.iter().map(|v| v[1]).sum::<f64>() / b.coords.len() as f64;
                let (px, py) = t.pt(cx, cy);
                (b.id, px, py)
            })
            .collect();

        // Lines: each antenna → all serviced buildings (thin, semi-transparent)
        for (ai, ant) in sp.antennas.iter().enumerate() {
            let (ax, ay) = t.pt(ant[0], ant[1]);
            let color = ANTENNA_COLORS[ai % ANTENNA_COLORS.len()];
            for &(_, bx, by) in &centroids {
                writeln!(s,
                    "  <line x1=\"{ax:.2}\" y1=\"{ay:.2}\" x2=\"{bx:.2}\" y2=\"{by:.2}\" stroke=\"{color}\" stroke-width=\"0.4\" stroke-opacity=\"0.2\"/>"
                ).unwrap();
            }
        }

        // Antenna markers
        for (ai, ant) in sp.antennas.iter().enumerate() {
            let (ax, ay) = t.pt(ant[0], ant[1]);
            let color = ANTENNA_COLORS[ai % ANTENNA_COLORS.len()];
            let label = format!("A{}", ai + 1);
            // Glow
            writeln!(s, "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"9\" fill=\"{color}\" fill-opacity=\"0.25\"/>").unwrap();
            // Dot
            writeln!(s, "  <circle cx=\"{ax:.2}\" cy=\"{ay:.2}\" r=\"5\" fill=\"{color}\" stroke=\"white\" stroke-width=\"1.2\"/>").unwrap();
            // Label
            writeln!(s, "  <text x=\"{ax:.2}\" y=\"{ay:.2}\" fill=\"white\" font-size=\"9\" font-family=\"monospace\" text-anchor=\"middle\" dominant-baseline=\"middle\">{label}</text>").unwrap();
        }
    }

    // Legend
    let ly = canvas as f64 - 14.0;
    if sub.is_some() {
        let sp = sub.unwrap();
        let n_ok = serviced.len();
        let n_no = buildings.len() - n_ok;
        let n_ant = sp.antennas.len();
        let tau = sp.tau;
        let k = sp.k;
        writeln!(s, "  <rect x=\"10\" y=\"{:.0}\" width=\"12\" height=\"12\" fill=\"#2d7a4f\" rx=\"2\"/>", ly - 6.0).unwrap();
        writeln!(s, "  <text x=\"26\" y=\"{ly:.0}\" fill=\"#ccc\" font-size=\"11\" font-family=\"sans-serif\" dominant-baseline=\"middle\">Serviced {n_ok} | Not {n_no} | Antennas {n_ant} | \u{03c4}={tau} k={k}</text>").unwrap();
    } else {
        let n = buildings.len();
        writeln!(s, "  <rect x=\"10\" y=\"{:.0}\" width=\"12\" height=\"12\" fill=\"#4a6fa5\" rx=\"2\"/>", ly - 6.0).unwrap();
        writeln!(s, "  <text x=\"26\" y=\"{ly:.0}\" fill=\"#ccc\" font-size=\"11\" font-family=\"sans-serif\" dominant-baseline=\"middle\">{n} buildings</text>").unwrap();
    }

    writeln!(s, "</svg>").unwrap();
    s
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args = Args::parse();

    let content = fs::read_to_string(&args.input)
        .unwrap_or_else(|e| panic!("Cannot read {:?}: {e}", args.input));
    let records: Vec<BuildingRecord> = serde_json::from_str(&content).expect("Invalid building JSON");
    let buildings: Vec<Building> = records.into_iter().enumerate()
        .map(|(i, r)| Building { id: r.id.unwrap_or(i), coords: r.coordinates })
        .collect();
    println!("Loaded {} buildings", buildings.len());

    // Parse the optional submission file. sub_owned keeps the value alive so
    // we can hand out a reference to it via sub.
    let sub_owned: Option<SubProblem> = if let Some(path) = &args.submission {
        let text = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("Cannot read {:?}: {e}", path));
        let tau = args.tau.expect("--tau required with --submission");
        let k = args.k.expect("--k required with --submission");
        let sp = parse_submission(&text)
            .into_iter()
            .find(|sp| (sp.tau - tau).abs() < 1e-6 && sp.k == k)
            .unwrap_or_else(|| panic!("Sub-problem τ={tau} k={k} not found in submission"));
        println!("Sub-problem τ={} k={}: {} antennas, {} serviced",
            sp.tau, sp.k, sp.antennas.len(), sp.serviced_ids.len());
        Some(sp)
    } else {
        None
    };
    let sub: Option<&SubProblem> = sub_owned.as_ref();

    let t = Transform::new(&buildings, args.canvas, args.padding);
    let svg = render_svg(&buildings, sub, &t, args.canvas);

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(&args.output, &svg).expect("Failed to write SVG");
    println!("Written to {:?}", args.output);
}
