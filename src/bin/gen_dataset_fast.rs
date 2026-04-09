//! Fast grid-based dataset generator for stress tests and synthetic benchmarks.
//!
//! Places buildings on a perturbed regular grid in O(n) — no rejection sampling
//! — so it scales to millions of buildings.
//!
//! With `--mimic-sample`, the size and shape distribution is calibrated to the
//! official GIS Cup 2026 sample dataset (12860 buildings, ~4.6 km × 4.6 km
//! urban area, 46% rectangles, 24% L-shapes, 18% T/U shapes, 12% complex,
//! median building 18 m).
//!
//! Usage:
//!   # 1× the sample dataset (~12860 buildings, 4.6 km square)
//!   cargo run --release --bin gen_dataset_fast -- \
//!     --scale-from-sample 1 -o data/synthetic/sample_1x.geojson
//!
//!   # 100× scaled-up (~1.3M buildings, 46 km square, same density)
//!   cargo run --release --bin gen_dataset_fast -- \
//!     --scale-from-sample 100 -o data/synthetic/sample_100x.geojson
//!
//!   # Custom: 50K buildings, 7 km square, mimic-sample profile
//!   cargo run --release --bin gen_dataset_fast -- \
//!     -n 50000 --area 7000 --mimic-sample -o data/foo.json

use clap::Parser;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

/// Sample dataset profile constants. These match data/competition/sample.geojson.
const SAMPLE_N_BUILDINGS: usize = 12_860;
const SAMPLE_AREA_M: f64 = 4_600.0;
const SAMPLE_ORIGIN_X: f64 = 480_000.0;
const SAMPLE_ORIGIN_Y: f64 = 3_766_000.0;

/// 1 MB write buffer — at 100× scale the output is ~470 MB so the default
/// 8 KB buffer would mean ~60K syscalls; this brings it under 500.
const WRITE_BUF_BYTES: usize = 1 << 20;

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
    /// L, T, U, and complex multi-notched shapes weighted to match the sample's
    /// vertex count histogram (46% rect / 24% L / 18% T or U / 12% complex).
    #[arg(long, default_value = "false")]
    mimic_sample: bool,

    /// Shortcut: generate N× the sample dataset, preserving density. Sets
    /// num_buildings = 12860 × N, area = 4600 × sqrt(N), origin = sample's UTM
    /// origin, and enables --mimic-sample. Use 1 for sample-equivalent, 10 or
    /// 100 for scaled stress tests.
    #[arg(long)]
    scale_from_sample: Option<usize>,

    /// Coordinate origin offset as "x,y". Defaults to (0,0) unless
    /// --scale-from-sample is set, in which case it defaults to the sample
    /// dataset's UTM origin. Set explicitly to override either default.
    #[arg(long, value_parser = parse_origin)]
    origin: Option<(f64, f64)>,

    #[arg(long, default_value = "1")]
    seed: u64,

    /// Output path. Format is sniffed from the extension: `.geojson` writes
    /// a GeoJSON FeatureCollection (matches the official sample format);
    /// anything else writes the legacy flat-JSON `[{id, coordinates}]` array.
    #[arg(short, long)]
    output: PathBuf,
}

/// Sample a building footprint size from the empirical distribution of the
/// official sample dataset (target bbox-width percentiles after rotation:
/// p25=13, p50=18, p75=23, p90=28, p99=66, max≈412).
///
/// The buckets below are calibrated so that, after applying random aspect
/// ratio and random rotation in `main`, the resulting bounding-box widths
/// match the sample distribution.  Pre-rotation bucket bounds are smaller
/// than the targets because rotation + aspect inflation widens the bbox by
/// ~20–50% vs the polygon side length.
///
/// Returns (width, height) in meters of the unrotated, axis-aligned base.
fn sample_size(rng: &mut ChaCha8Rng) -> (f64, f64) {
    let r: f64 = rng.gen();
    let (lo, hi) = if r < 0.001 {
        (3.0, 5.0)        // 0.1% tiny tail (sample has 13 buildings <10 m²)
    } else if r < 0.10 {
        (8.0, 11.0)       // small but mostly area > 80 m²
    } else if r < 0.30 {
        (11.0, 14.0)
    } else if r < 0.55 {
        (14.0, 17.0)
    } else if r < 0.80 {
        (17.0, 21.0)
    } else if r < 0.92 {
        (21.0, 27.0)
    } else if r < 0.99 {
        (27.0, 50.0)
    } else {
        (50.0, 100.0)     // sub-1% long tail; the sample's 200+ m outliers are
                          // too disruptive on a uniform grid, so we cap at 100m
    };
    let w = rng.gen_range(lo..hi);
    // Aspect ratio: kept tight (most sample buildings are roughly square).
    let aspect = 0.75 + rng.gen::<f64>() * 0.5; // 0.75 to 1.25
    (w, w * aspect)
}

/// Shape category to generate. The complex variants carry edge-notch and
/// corner-notch counts so the same enum drives both shape selection and the
/// per-shape vertex count.
///
/// Vertex math (unique verts, NOT counting closing duplicate):
///   * Rectangle base = 4
///   * Each corner notch replaces 1 corner with 3 verts → +2 verts
///   * Each edge notch replaces 1 edge with 4 in-edge verts → +4 verts
#[derive(Clone, Copy)]
enum Shape {
    Rect,
    L,
    T,
    U,
    /// Complex multi-notched rectangle. (edge_notches, corner_notches).
    /// Total unique verts = 4 + 4*edge_notches + 2*corner_notches.
    Complex(u8, u8),
}

/// Pick a building shape weighted to the sample dataset's vertex distribution.
///   46.2% rect       (5 verts incl closing dup, 4 unique)
///   24.3% L          (7 verts, 6 unique)
///   17.7% T or U     (9 verts, 8 unique)
///   11.3% complex 11+ verts, broken into tiers:
///       6.6% 11-vert   (10 unique = base + 1 edge + 1 corner notch)
///       3.9% 13-vert   (12 unique = base + 2 edge notches)
///       0.7% 15-21+    (14-20 unique = base + more notches)
fn sample_shape(rng: &mut ChaCha8Rng) -> Shape {
    let r: f64 = rng.gen();
    if r < 0.462 {
        Shape::Rect
    } else if r < 0.705 {
        Shape::L
    } else if r < 0.7935 {
        Shape::T
    } else if r < 0.882 {
        Shape::U
    } else if r < 0.948 {
        Shape::Complex(1, 1) // 11-vert tier
    } else if r < 0.987 {
        Shape::Complex(2, 0) // 13-vert tier
    } else if r < 0.994 {
        Shape::Complex(2, 1) // 15-vert tier
    } else if r < 0.998 {
        Shape::Complex(3, 0) // 17-vert tier
    } else {
        Shape::Complex(3, 2) // 19-21-vert tier (rare 20+ outliers)
    }
}

/// Fill `out` with the local-space (centered, axis-aligned) CCW vertex list
/// for `shape`. Reuses the buffer to avoid per-building allocation.
fn build_local_shape(
    shape: Shape,
    w: f64,
    h: f64,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<[f64; 2]>,
) {
    out.clear();
    let hw = w * 0.5;
    let hh = h * 0.5;
    match shape {
        Shape::Rect => {
            out.extend_from_slice(&[
                [-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh],
            ]);
        }
        Shape::L => {
            // Full rectangle minus the upper-right quadrant.
            let nw = hw * 0.5;
            let nh = hh * 0.5;
            out.extend_from_slice(&[
                [-hw, -hh],
                [hw, -hh],
                [hw, nh],
                [nw, nh],
                [nw, hh],
                [-hw, hh],
            ]);
        }
        Shape::T => {
            // Full top, narrow stem on bottom.
            let stem = hw * 0.4;
            out.extend_from_slice(&[
                [-stem, -hh],
                [stem, -hh],
                [stem, 0.0],
                [hw, 0.0],
                [hw, hh],
                [-hw, hh],
                [-hw, 0.0],
                [-stem, 0.0],
            ]);
        }
        Shape::U => {
            // Full bottom, top with center cut out.
            let gap = hw * 0.4;
            let gap_depth = hh * 0.6;
            out.extend_from_slice(&[
                [-hw, -hh],
                [hw, -hh],
                [hw, hh],
                [gap, hh],
                [gap, hh - gap_depth],
                [-gap, hh - gap_depth],
                [-gap, hh],
                [-hw, hh],
            ]);
        }
        Shape::Complex(edge_n, corner_n) => {
            gen_complex_polygon(hw, hh, edge_n, corner_n, rng, out);
        }
    }
}

/// Build a notched rectangle by inserting `edge_notches` mid-edge cuts and
/// `corner_notches` corner cuts.  Each edge notch adds 4 verts; each corner
/// notch adds 2 verts.  Notches are placed on distinct edges/corners so they
/// don't overlap.  Counts up to 4 each are supported.
fn gen_complex_polygon(
    hw: f64,
    hh: f64,
    edge_notches: u8,
    corner_notches: u8,
    rng: &mut ChaCha8Rng,
    out: &mut Vec<[f64; 2]>,
) {
    // Corners 0..3 = BL, BR, TR, TL (CCW); edges 0..3 = the edge that STARTS
    // at the corresponding corner.
    let mut corner_cut: [Option<(f64, f64)>; 4] = [None; 4];
    for i in 0..corner_notches.min(4) as usize {
        // Cut depth as a fraction of the half-side, kept conservative so the
        // notch doesn't cross the polygon center.
        let cut_frac_x = 0.15 + rng.gen::<f64>() * 0.20;
        let cut_frac_y = 0.15 + rng.gen::<f64>() * 0.20;
        corner_cut[i] = Some((cut_frac_x * hw, cut_frac_y * hh));
    }
    let mut edge_cut: [Option<(f64, f64, f64)>; 4] = [None; 4];
    for i in 0..edge_notches.min(4) as usize {
        let width_frac = 0.15 + rng.gen::<f64>() * 0.25;
        let start_frac = 0.20 + rng.gen::<f64>() * (0.70 - width_frac).max(0.01);
        let depth_frac = 0.20 + rng.gen::<f64>() * 0.30;
        edge_cut[i] = Some((start_frac, width_frac, depth_frac));
    }

    // Corners in CCW order — the dirs[] table below depends on this ordering.
    let corners = [
        [-hw, -hh], // 0 BL
        [hw, -hh],  // 1 BR
        [hw, hh],   // 2 TR
        [-hw, hh],  // 3 TL
    ];
    // For each corner, the unit vector along the OUTGOING edge (toward the
    // next CCW corner) and the unit vector along the INCOMING edge (back
    // toward the previous CCW corner).  These are axis-aligned.
    let dirs: [([f64; 2], [f64; 2]); 4] = [
        ([1.0, 0.0], [0.0, 1.0]),  // BL: out=+x, back=+y
        ([0.0, 1.0], [-1.0, 0.0]), // BR: out=+y, back=-x
        ([-1.0, 0.0], [0.0, -1.0]),// TR: out=-x, back=-y
        ([0.0, -1.0], [1.0, 0.0]), // TL: out=-y, back=+x
    ];

    for ci in 0..4 {
        let c = corners[ci];
        let (out_dir, back_dir) = dirs[ci];

        if let Some((cut_x, cut_y)) = corner_cut[ci] {
            // Corner notch: replace C with 3 verts walking around the cut
            // (incoming-edge stop, inner concave corner, outgoing-edge resume).
            let p_incoming = [c[0] + back_dir[0] * cut_y, c[1] + back_dir[1] * cut_y];
            let p_inner = [
                c[0] + back_dir[0] * cut_y + out_dir[0] * cut_x,
                c[1] + back_dir[1] * cut_y + out_dir[1] * cut_x,
            ];
            let p_outgoing = [c[0] + out_dir[0] * cut_x, c[1] + out_dir[1] * cut_x];
            out.push(p_incoming);
            out.push(p_inner);
            out.push(p_outgoing);
        } else {
            out.push(c);
        }

        if let Some((sf, wf, df)) = edge_cut[ci] {
            let next = corners[(ci + 1) % 4];
            let dx = next[0] - c[0];
            let dy = next[1] - c[1];
            let edge_len = (dx * dx + dy * dy).sqrt();
            // Inward normal for a CCW polygon: rotate edge direction 90° CCW.
            let nx = -dy / edge_len;
            let ny = dx / edge_len;
            let depth = df * hw.min(hh) * 0.6;
            let p1 = [c[0] + dx * sf, c[1] + dy * sf];
            let p2 = [c[0] + dx * (sf + wf), c[1] + dy * (sf + wf)];
            let p1_in = [p1[0] + nx * depth, p1[1] + ny * depth];
            let p2_in = [p2[0] + nx * depth, p2[1] + ny * depth];
            out.push(p1);
            out.push(p1_in);
            out.push(p2_in);
            out.push(p2);
        }
    }
}

/// clap value_parser for the --origin "x,y" flag.
fn parse_origin(s: &str) -> Result<(f64, f64), String> {
    let (xs, ys) = s
        .split_once(',')
        .ok_or_else(|| format!("expected 'x,y', got '{}'", s))?;
    let x = xs.trim().parse::<f64>().map_err(|e| format!("bad x: {}", e))?;
    let y = ys.trim().parse::<f64>().map_err(|e| format!("bad y: {}", e))?;
    Ok((x, y))
}

/// One building feature, serialized via serde so floats are formatted
/// correctly (NaN/inf become valid JSON or fail loudly rather than producing
/// invalid output).
#[derive(Serialize)]
struct Feature<'a> {
    #[serde(rename = "type")]
    type_: &'static str,
    properties: Properties,
    geometry: Geometry<'a>,
}

#[derive(Serialize)]
struct Properties {
    id: usize,
}

#[derive(Serialize)]
struct Geometry<'a> {
    #[serde(rename = "type")]
    type_: &'static str,
    coordinates: [&'a [[f64; 2]]; 1],
}

#[derive(Serialize)]
struct FlatBuilding<'a> {
    id: usize,
    coordinates: &'a [[f64; 2]],
}

fn main() {
    let mut args = Args::parse();
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);

    let scale = args.scale_from_sample;
    if let Some(scale) = scale {
        if scale == 0 {
            eprintln!("ERROR: --scale-from-sample must be ≥ 1");
            std::process::exit(1);
        }
        args.num_buildings = SAMPLE_N_BUILDINGS * scale;
        args.area = SAMPLE_AREA_M * (scale as f64).sqrt();
        args.mimic_sample = true;
    }
    let (origin_x, origin_y) = args.origin.unwrap_or(if scale.is_some() {
        (SAMPLE_ORIGIN_X, SAMPLE_ORIGIN_Y)
    } else {
        (0.0, 0.0)
    });

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("Failed to create output directory");
        }
    }

    let cells_per_side = (args.num_buildings as f64).sqrt().ceil() as usize;
    let cell_size = args.area / cells_per_side as f64;
    let effective_max = if args.mimic_sample { 45.0 } else { args.max_size };
    let safety = 1.6_f64;
    let safe_jitter = if cell_size < safety * effective_max {
        0.05_f64
    } else {
        args.jitter
    };
    let max_jitter = cell_size * safe_jitter * 0.5;

    println!(
        "Grid: {}x{} cells, cell_size={:.1}m, max_jitter={:.1}m, mode={}, origin=({:.0},{:.0})",
        cells_per_side, cells_per_side, cell_size, max_jitter,
        if args.mimic_sample { "mimic-sample" } else { "uniform" },
        origin_x, origin_y,
    );
    if cell_size < effective_max + 1.0 {
        eprintln!(
            "WARNING: cell_size ({:.1}) < typical max building size ({:.1}) — \
             overlaps possible. Increase --area to spread buildings out.",
            cell_size, effective_max
        );
    }

    let is_geojson = args
        .output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.eq_ignore_ascii_case("geojson"))
        .unwrap_or(false);

    let mut writer = BufWriter::with_capacity(
        WRITE_BUF_BYTES,
        File::create(&args.output).expect("create output"),
    );

    // Reusable scratch buffers — keep lifetime across the loop so we don't
    // allocate per-building.  Sized for the worst-case complex polygon plus
    // a closing-duplicate slot.
    let mut local_buf: Vec<[f64; 2]> = Vec::with_capacity(32);
    let mut world_buf: Vec<[f64; 2]> = Vec::with_capacity(32);

    if is_geojson {
        writer.write_all(b"{\"type\":\"FeatureCollection\",\"features\":[\n").unwrap();
    } else {
        writer.write_all(b"[").unwrap();
    }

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
                (
                    rng.gen_range(args.min_size..args.max_size),
                    rng.gen_range(args.min_size..args.max_size),
                )
            };
            let shape = if args.mimic_sample {
                sample_shape(&mut rng)
            } else {
                Shape::Rect
            };
            let angle = rng.gen_range(0.0..args.max_rotation);

            build_local_shape(shape, w, h, &mut rng, &mut local_buf);

            world_buf.clear();
            let (sa, ca) = angle.sin_cos();
            for &[lx, ly] in &local_buf {
                world_buf.push([
                    origin_x + cx + lx * ca - ly * sa,
                    origin_y + cy + lx * sa + ly * ca,
                ]);
            }

            if id > 0 {
                writer.write_all(b",\n").unwrap();
            }
            if is_geojson {
                // GeoJSON polygons require a closing duplicate vertex (RFC 7946).
                world_buf.push(world_buf[0]);
                let feature = Feature {
                    type_: "Feature",
                    properties: Properties { id },
                    geometry: Geometry {
                        type_: "Polygon",
                        coordinates: [world_buf.as_slice()],
                    },
                };
                serde_json::to_writer(&mut writer, &feature).expect("serialize feature");
            } else {
                let bld = FlatBuilding { id, coordinates: world_buf.as_slice() };
                serde_json::to_writer(&mut writer, &bld).expect("serialize flat");
            }

            id += 1;
        }
    }

    if is_geojson {
        writer.write_all(b"\n]}").unwrap();
    } else {
        writer.write_all(b"]").unwrap();
    }
    writer.flush().expect("flush");
    drop(writer);

    println!("Generated {} buildings", id);
    println!(
        "Wrote {} ({} bytes, format={})",
        args.output.display(),
        fs::metadata(&args.output).map(|m| m.len()).unwrap_or(0),
        if is_geojson { "geojson" } else { "flat-json" },
    );
}
