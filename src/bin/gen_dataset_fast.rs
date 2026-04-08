//! Fast grid-based dataset generator for stress tests and synthetic benchmarks.
//!
//! Places buildings on a perturbed regular grid in O(n) — no rejection sampling
//! — so it scales to millions of buildings.
//!
//! With `--mimic-sample`, the size and shape distribution is calibrated to the
//! official GIS Cup 2026 sample dataset (12860 buildings, 4.6 km × 4.6 km
//! urban area, 46% rectangles, 24% L-shapes, 18% T/U shapes, 12% complex,
//! median building 18 m). This is the closest we can get to "realistic"
//! synthetic data without copying the actual sample.
//!
//! Usage:
//!   cargo run --release --bin gen_dataset_fast -- -n 12860 --area 4600 \
//!     --mimic-sample -o data/synthetic/sample_like.json

use clap::Parser;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "gen_dataset_fast")]
struct Args {
    #[arg(short = 'n', long, default_value = "100000")]
    num_buildings: usize,

    #[arg(long, default_value = "10000.0")]
    area: f64,

    #[arg(long, default_value = "8.0")]
    min_size: f64,

    #[arg(long, default_value = "25.0")]
    max_size: f64,

    /// Random rotation per building (radians, max).
    #[arg(long, default_value = "1.5708")]
    max_rotation: f64,

    /// Position jitter as fraction of cell size (0 = exact grid, 0.4 = max).
    #[arg(long, default_value = "0.3")]
    jitter: f64,

    /// Calibrate size and shape distribution to match the official GIS Cup
    /// sample dataset. Overrides --min-size and --max-size; selects from a
    /// log-normal-ish bucketed size distribution and a mixture of rectangle,
    /// L, T, and U shapes weighted to match the sample's vertex count
    /// histogram (46% rect / 24% L / 18% T or U / 12% complex).
    #[arg(long, default_value = "false")]
    mimic_sample: bool,

    #[arg(long, default_value = "1")]
    seed: u64,

    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct BuildingRecord {
    id: usize,
    coordinates: Vec<[f64; 2]>,
}

/// Sample a building footprint size from the empirical distribution of the
/// official sample dataset (median 18 m, p90 28 m, p99 66 m, max 412 m).
/// Returns (width, height).
fn sample_size(rng: &mut ChaCha8Rng) -> (f64, f64) {
    let r: f64 = rng.gen();
    // Bucket weights match the empirical CDF observed on sample.geojson:
    //   p25 = 13, p50 = 18, p75 = 23, p90 = 28, p99 = 66
    let (lo, hi) = if r < 0.25 {
        (8.0, 13.0)
    } else if r < 0.50 {
        (13.0, 18.0)
    } else if r < 0.75 {
        (18.0, 23.0)
    } else if r < 0.90 {
        (23.0, 28.0)
    } else if r < 0.99 {
        (28.0, 66.0)
    } else {
        (66.0, 200.0) // long tail; capped to avoid the 1-in-12860 outliers
    };
    let w = rng.gen_range(lo..hi);
    // Aspect ratio: most buildings are roughly square but allow some elongation
    let aspect = 0.6 + rng.gen::<f64>() * 0.8; // 0.6 to 1.4
    let h = w * aspect;
    (w, h)
}

/// Pick a building shape: 0=rect, 1=L, 2=T, 3=U.
/// Probabilities calibrated to the sample dataset's vertex count distribution.
fn sample_shape(rng: &mut ChaCha8Rng) -> u8 {
    let r: f64 = rng.gen();
    if r < 0.46 { 0 }       // rectangle (5 verts: 46.2%)
    else if r < 0.70 { 1 }  // L (7 verts: 24.3%)
    else if r < 0.82 { 2 }  // T (9 verts: 8.9%)
    else if r < 0.88 { 3 }  // U (9 verts: 8.9%)
    else { 1 }              // complex → fall back to L (covers 11+ vert tail)
}

/// Build the local-space (centered, axis-aligned) vertex list for a shape.
/// CCW order. Returns 4-9 vertices depending on shape.
fn build_local_shape(shape: u8, w: f64, h: f64) -> Vec<[f64; 2]> {
    let hw = w * 0.5;
    let hh = h * 0.5;
    match shape {
        0 => vec![
            [-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh],
        ],
        1 => {
            // L-shape: full rectangle minus the upper-right quadrant
            let nw = hw * 0.5; // notch width
            let nh = hh * 0.5;
            vec![
                [-hw, -hh],
                [hw, -hh],
                [hw, nh],
                [nw, nh],
                [nw, hh],
                [-hw, hh],
            ]
        }
        2 => {
            // T-shape: full top, narrow stem on bottom
            let stem = hw * 0.4;
            vec![
                [-stem, -hh],
                [stem, -hh],
                [stem, 0.0],
                [hw, 0.0],
                [hw, hh],
                [-hw, hh],
                [-hw, 0.0],
                [-stem, 0.0],
            ]
        }
        _ => {
            // U-shape: full bottom, top with center cut out
            let gap = hw * 0.4;
            let gap_depth = hh * 0.6;
            vec![
                [-hw, -hh],
                [hw, -hh],
                [hw, hh],
                [gap, hh],
                [gap, hh - gap_depth],
                [-gap, hh - gap_depth],
                [-gap, hh],
                [-hw, hh],
            ]
        }
    }
}

fn main() {
    let args = Args::parse();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("Failed to create output directory");
        }
    }

    // Choose grid dimensions so n cells fit in the area.
    let cells_per_side = (args.num_buildings as f64).sqrt().ceil() as usize;
    let cell_size = args.area / cells_per_side as f64;
    let effective_max = if args.mimic_sample { 66.0 } else { args.max_size };
    let safety = 1.6_f64;
    let safe_jitter = if cell_size < safety * effective_max {
        0.05_f64
    } else {
        args.jitter
    };

    let max_jitter = cell_size * safe_jitter * 0.5;

    println!(
        "Grid: {}x{} cells, cell_size={:.1}m, max_jitter={:.1}m, mode={}",
        cells_per_side, cells_per_side, cell_size, max_jitter,
        if args.mimic_sample { "mimic-sample" } else { "uniform" }
    );
    if cell_size < effective_max + 1.0 {
        eprintln!(
            "WARNING: cell_size ({:.1}) < typical max building size ({:.1}) — \
             overlaps possible. Increase --area to spread buildings out.",
            cell_size, effective_max
        );
    }

    let mut buildings: Vec<BuildingRecord> = Vec::with_capacity(args.num_buildings);
    let mut id = 0usize;

    'outer: for gy in 0..cells_per_side {
        let cy_base = (gy as f64 + 0.5) * cell_size;
        for gx in 0..cells_per_side {
            if id >= args.num_buildings {
                break 'outer;
            }
            let cx = (gx as f64 + 0.5) * cell_size + rng.gen_range(-max_jitter..max_jitter);
            let cy = cy_base + rng.gen_range(-max_jitter..max_jitter);

            let (w, h) = if args.mimic_sample {
                sample_size(&mut rng)
            } else {
                let w = rng.gen_range(args.min_size..args.max_size);
                let h = rng.gen_range(args.min_size..args.max_size);
                (w, h)
            };
            let shape = if args.mimic_sample { sample_shape(&mut rng) } else { 0 };
            let angle = rng.gen_range(0.0..args.max_rotation);

            let local = build_local_shape(shape, w, h);
            let (sa, ca) = angle.sin_cos();
            let coords: Vec<[f64; 2]> = local.iter().map(|&[lx, ly]| {
                [cx + lx * ca - ly * sa, cy + lx * sa + ly * ca]
            }).collect();

            buildings.push(BuildingRecord { id, coordinates: coords });
            id += 1;
        }
    }

    println!("Generated {} buildings", buildings.len());
    let writer = BufWriter::new(File::create(&args.output).expect("create output"));
    serde_json::to_writer(writer, &buildings).expect("serialize");
    println!(
        "Wrote {} ({} bytes)",
        args.output.display(),
        fs::metadata(&args.output).map(|m| m.len()).unwrap_or(0)
    );
}
