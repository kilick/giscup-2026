//! Synthetic dataset generator for GIS Cup 2026.
//!
//! Produces a JSON file of building footprints that can be fed directly into
//! the solver.  Buildings are convex polygons (rectangles optionally rotated)
//! placed randomly in a 2D area without overlapping.
//!
//! Usage:
//!   cargo run --bin gen_dataset -- --num-buildings 200 --output data/sample.json
//!   cargo run --bin gen_dataset -- -n 500 --area 2000 --min-size 8 --max-size 40 --seed 42

use clap::Parser;
use rand::prelude::*;
use rand::SeedableRng;
use rand_distr::Uniform;
use serde::Serialize;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(name = "gen_dataset")]
#[command(about = "Generate a synthetic building footprint dataset for GIS Cup 2026")]
struct Args {
    /// Number of buildings to generate.
    #[arg(short = 'n', long, default_value = "100")]
    num_buildings: usize,

    /// Side length of the square area (buildings placed in [0, area] x [0, area]).
    #[arg(long, default_value = "1000.0")]
    area: f64,

    /// Minimum building side length.
    #[arg(long, default_value = "10.0")]
    min_size: f64,

    /// Maximum building side length.
    #[arg(long, default_value = "30.0")]
    max_size: f64,

    /// Allow rotated (non-axis-aligned) buildings.
    #[arg(long, default_value = "true")]
    rotate: bool,

    /// Random seed (omit for a random seed).
    #[arg(long)]
    seed: Option<u64>,

    /// Output JSON file path.
    #[arg(short, long, default_value = "data/sample.json")]
    output: PathBuf,

    /// Maximum attempts to place each building without overlapping.
    #[arg(long, default_value = "200")]
    max_attempts: usize,

    /// Number of spatial clusters (0 = uniform random, default).
    /// Buildings cluster around random centers with Gaussian distribution.
    /// Each cluster has its own dominant orientation (simulating street grids).
    #[arg(long, default_value = "0")]
    clusters: usize,

    /// Cluster spread as fraction of area (0.05 = tight, 0.2 = loose).
    #[arg(long, default_value = "0.1")]
    cluster_spread: f64,
}

// ---------------------------------------------------------------------------
// Output format (matches io::BuildingRecord)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct BuildingRecord {
    id: usize,
    coordinates: Vec<[f64; 2]>,
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// An axis-aligned or rotated rectangle, represented as 4 vertices (CCW).
struct Rect {
    vertices: [[f64; 2]; 4],
    /// Centre and half-extents kept for future perturbation / SAT refinement.
    #[allow(dead_code)] cx: f64,
    #[allow(dead_code)] cy: f64,
    #[allow(dead_code)] half_w: f64,
    #[allow(dead_code)] half_h: f64,
    angle: f64,
}

impl Rect {
    fn new(cx: f64, cy: f64, w: f64, h: f64, angle: f64) -> Self {
        let (sa, ca) = angle.sin_cos();
        let hw = w / 2.0;
        let hh = h / 2.0;
        // Four corners in local space, rotated and translated
        let corners = [
            [-hw, -hh],
            [hw, -hh],
            [hw, hh],
            [-hw, hh],
        ];
        let vertices = corners.map(|[lx, ly]| {
            [cx + lx * ca - ly * sa, cy + lx * sa + ly * ca]
        });
        Self { vertices, cx, cy, half_w: hw, half_h: hh, angle }
    }

    /// Axis-aligned bounding box.
    fn aabb(&self) -> [f64; 4] {
        let xs = self.vertices.map(|v| v[0]);
        let ys = self.vertices.map(|v| v[1]);
        [
            xs.iter().cloned().fold(f64::INFINITY, f64::min),
            ys.iter().cloned().fold(f64::INFINITY, f64::min),
            xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        ]
    }

    /// SAT (Separating Axis Theorem) overlap test with another rect.
    fn overlaps(&self, other: &Rect) -> bool {
        sat_overlap(self, other)
    }
}

/// Project all vertices onto axis (ax, ay), return (min, max).
fn project(verts: &[[f64; 2]], ax: f64, ay: f64) -> (f64, f64) {
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &[x, y] in verts {
        let d = x * ax + y * ay;
        mn = mn.min(d);
        mx = mx.max(d);
    }
    (mn, mx)
}

/// Generate a concave building footprint (L-shape, T-shape, or U-shape).
/// Returns vertices in CCW order, centered at (cx, cy) and rotated by angle.
fn gen_concave_building(
    cx: f64, cy: f64, w: f64, h: f64, angle: f64,
    shape_type: u8, // 0=L, 1=T, 2=U
) -> Vec<[f64; 2]> {
    let hw = w / 2.0;
    let hh = h / 2.0;
    // notch_frac controls how much of the building is "cut out" (0.3-0.5)
    let nf = 0.4;

    // Generate local-space vertices (CCW) for each shape type
    let local_verts: Vec<[f64; 2]> = match shape_type {
        0 => {
            // L-shape: rectangle with upper-right corner cut out
            // 6 vertices
            vec![
                [-hw, -hh],
                [hw, -hh],
                [hw, -hh + hh * (1.0 - nf)],
                [-hw + hw * (1.0 - nf), -hh + hh * (1.0 - nf)],
                [-hw + hw * (1.0 - nf), hh],
                [-hw, hh],
            ]
        }
        1 => {
            // T-shape: rectangle with both bottom corners cut out
            // 8 vertices
            let arm_w = hw * nf;
            vec![
                [-arm_w, -hh],
                [arm_w, -hh],
                [arm_w, -hh + hh],
                [hw, -hh + hh],
                [hw, hh],
                [-hw, hh],
                [-hw, -hh + hh],
                [-arm_w, -hh + hh],
            ]
        }
        _ => {
            // U-shape: rectangle with center-top cut out
            // 8 vertices
            let gap_w = hw * nf;
            let gap_h = hh * nf;
            vec![
                [-hw, -hh],
                [hw, -hh],
                [hw, hh],
                [gap_w, hh],
                [gap_w, hh - gap_h],
                [-gap_w, hh - gap_h],
                [-gap_w, hh],
                [-hw, hh],
            ]
        }
    };

    // Rotate and translate
    let (sa, ca) = angle.sin_cos();
    local_verts.iter().map(|&[lx, ly]| {
        [cx + lx * ca - ly * sa, cy + lx * sa + ly * ca]
    }).collect()
}

fn sat_overlap(a: &Rect, b: &Rect) -> bool {
    // Test 4 axes: normals of each edge of both rectangles
    let axes: [[f64; 2]; 4] = {
        let (sa, ca) = a.angle.sin_cos();
        let (sb, cb) = b.angle.sin_cos();
        [[ca, sa], [-sa, ca], [cb, sb], [-sb, cb]]
    };
    for [ax, ay] in axes {
        let (a_min, a_max) = project(&a.vertices, ax, ay);
        let (b_min, b_max) = project(&b.vertices, ax, ay);
        if a_max <= b_min || b_max <= a_min {
            return false; // Separating axis found — no overlap
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args = Args::parse();

    // Create output directory if needed
    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("Failed to create output directory");
        }
    }

    let seed = args.seed.unwrap_or_else(|| rand::thread_rng().gen());
    println!("Seed: {seed}");

    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);

    let size_dist = Uniform::new(args.min_size, args.max_size);
    let pos_dist = Uniform::new(0.0_f64, args.area);

    // Generate cluster centers and per-cluster properties
    let n_clusters = args.clusters;
    struct ClusterInfo {
        cx: f64,
        cy: f64,
        spread: f64,
        angle: f64,         // dominant street grid orientation
        angle_jitter: f64,  // variation around dominant angle (radians)
        size_scale: f64,    // buildings in dense clusters tend to be smaller
    }

    let cluster_infos: Vec<ClusterInfo> = if n_clusters > 0 {
        (0..n_clusters).map(|_| {
            let spread = args.area * args.cluster_spread * (0.5 + rng.gen::<f64>());
            let angle = rng.gen::<f64>() * PI / 2.0; // random street grid orientation
            let angle_jitter = 0.05 + rng.gen::<f64>() * 0.1; // 3-9 degrees variation
            let size_scale = 0.5 + rng.gen::<f64>() * 1.0; // 0.5x to 1.5x building size
            ClusterInfo {
                cx: pos_dist.sample(&mut rng),
                cy: pos_dist.sample(&mut rng),
                spread,
                angle,
                angle_jitter,
                size_scale,
            }
        }).collect()
    } else {
        vec![]
    };

    if n_clusters > 0 {
        println!("Clusters: {} centers, spread={:.0}-{:.0}",
            n_clusters,
            cluster_infos.iter().map(|c| c.spread).fold(f64::MAX, f64::min),
            cluster_infos.iter().map(|c| c.spread).fold(f64::MIN, f64::max));
    }

    let mut placed: Vec<Rect> = Vec::new();
    let mut buildings: Vec<BuildingRecord> = Vec::new();

    let mut attempts_total = 0usize;

    while buildings.len() < args.num_buildings {
        let mut placed_this = false;

        for _ in 0..args.max_attempts {
            attempts_total += 1;

            let (cx, cy, angle, size_scale) = if n_clusters > 0 {
                // Pick a random cluster (weighted by spread — larger clusters get more buildings)
                let cluster = &cluster_infos[rng.gen_range(0..n_clusters)];
                // Sample position from 2D Gaussian around cluster center
                let dx: f64 = rng.sample::<f64, _>(rand_distr::StandardNormal) * cluster.spread;
                let dy: f64 = rng.sample::<f64, _>(rand_distr::StandardNormal) * cluster.spread;
                let cx = (cluster.cx + dx).clamp(0.0, args.area);
                let cy = (cluster.cy + dy).clamp(0.0, args.area);
                // Orientation: cluster's dominant angle + small jitter
                let angle = cluster.angle
                    + rng.sample::<f64, _>(rand_distr::StandardNormal) * cluster.angle_jitter;
                (cx, cy, angle, cluster.size_scale)
            } else {
                // Uniform random
                let angle = if args.rotate { rng.gen::<f64>() * PI / 2.0 } else { 0.0 };
                (pos_dist.sample(&mut rng), pos_dist.sample(&mut rng), angle, 1.0)
            };

            let w = size_dist.sample(&mut rng) * size_scale;
            let h = size_dist.sample(&mut rng) * size_scale;

            let rect = Rect::new(cx, cy, w, h, angle);

            // Check AABB is within bounds
            let [min_x, min_y, max_x, max_y] = rect.aabb();
            if min_x < 0.0 || min_y < 0.0 || max_x > args.area || max_y > args.area {
                continue;
            }

            // Check for overlap with all placed buildings (with a small gap)
            let gap = 2.0;
            let padded = Rect::new(cx, cy, w + gap * 2.0, h + gap * 2.0, angle);
            if placed.iter().any(|p| padded.overlaps(p)) {
                continue;
            }

            // Accept — 40% of buildings are concave (L/T/U shapes)
            let id = buildings.len();
            let concave_roll: f64 = rng.gen();
            let coords: Vec<[f64; 2]> = if concave_roll < 0.40 {
                // Generate a concave shape using the same bounding rect for overlap testing
                let shape_type = (rng.gen_range(0u8..3)) as u8;
                gen_concave_building(cx, cy, w, h, angle, shape_type)
            } else {
                rect.vertices.iter().map(|&v| v).collect()
            };
            buildings.push(BuildingRecord { id, coordinates: coords });
            placed.push(rect); // Use the bounding rect for overlap checking
            placed_this = true;
            break;
        }

        if !placed_this {
            eprintln!(
                "Warning: could only place {} of {} buildings (area too dense)",
                buildings.len(),
                args.num_buildings
            );
            break;
        }
    }

    println!(
        "Placed {} buildings in {:.0}x{:.0} area ({} total placement attempts)",
        buildings.len(),
        args.area,
        args.area,
        attempts_total,
    );

    let json = serde_json::to_string_pretty(&buildings).expect("JSON serialization failed");
    fs::write(&args.output, json).expect("Failed to write output file");
    println!("Written to {:?}", args.output);
}
