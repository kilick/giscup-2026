//! Fast grid-based dataset generator for large stress tests.
//!
//! Places buildings on a perturbed regular grid — no rejection sampling, so it
//! scales linearly to millions of buildings. Used for testing the solver's
//! scaling behavior beyond what the rejection-sampling generator can produce
//! in reasonable time.
//!
//! Usage:
//!   cargo run --release --bin gen_dataset_fast -- -n 500000 --area 80000 -o data/stress_tests/stress_500k.json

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

    #[arg(long, default_value = "1")]
    seed: u64,

    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct BuildingRecord {
    id: usize,
    coordinates: [[f64; 2]; 4],
}

fn main() {
    let args = Args::parse();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("Failed to create output directory");
        }
    }

    // Choose grid dimensions so n cells fit in the area, with each cell big
    // enough to contain a max-size building plus some clearance.
    let cells_per_side = (args.num_buildings as f64).sqrt().ceil() as usize;
    let cell_size = args.area / cells_per_side as f64;
    let safety = 1.6_f64; // ensure rotated max-size building + jitter fits with margin
    let safe_jitter = if cell_size < safety * args.max_size {
        // Tight grid — reduce jitter to avoid collisions with neighbors
        0.05_f64
    } else {
        args.jitter
    };

    let max_jitter = cell_size * safe_jitter * 0.5;

    println!(
        "Grid: {}x{} cells, cell_size={:.1}m, max_jitter={:.1}m, max_size={:.0}m",
        cells_per_side, cells_per_side, cell_size, max_jitter, args.max_size
    );
    if cell_size < args.max_size + 1.0 {
        eprintln!(
            "WARNING: cell_size ({:.1}) < max_size ({:.1}) — overlaps possible. \
             Increase --area or reduce --max-size.",
            cell_size, args.max_size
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
            let w = rng.gen_range(args.min_size..args.max_size);
            let h = rng.gen_range(args.min_size..args.max_size);
            let angle = rng.gen_range(0.0..args.max_rotation);

            let (sa, ca) = angle.sin_cos();
            let hw = w * 0.5;
            let hh = h * 0.5;
            // Four corners of the rotated rectangle (CCW).
            let coords = [
                [cx - hw * ca + hh * sa, cy - hw * sa - hh * ca],
                [cx + hw * ca + hh * sa, cy + hw * sa - hh * ca],
                [cx + hw * ca - hh * sa, cy + hw * sa + hh * ca],
                [cx - hw * ca - hh * sa, cy - hw * sa + hh * ca],
            ];

            buildings.push(BuildingRecord { id, coordinates: coords });
            id += 1;
        }
    }

    println!("Generated {} buildings", buildings.len());
    // Stream straight to disk to avoid materializing the full JSON in memory
    // (~200 MB at 1M buildings).
    let writer = BufWriter::new(File::create(&args.output).expect("create output"));
    serde_json::to_writer(writer, &buildings).expect("serialize");
    println!(
        "Wrote {} ({} bytes)",
        args.output.display(),
        fs::metadata(&args.output).map(|m| m.len()).unwrap_or(0)
    );
}
