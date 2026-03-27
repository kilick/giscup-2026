//! HTML convergence animation generator for GIS Cup 2026.
//!
//! Runs the greedy solver and captures a snapshot after every N antennas are
//! placed, then writes a self-contained HTML file with an interactive playback
//! UI rendered on a `<canvas>` element.
//!
//! Usage:
//!   cargo run --bin animate -- \
//!       --input data/sample.json \
//!       --output animation.html \
//!       --tau 0.5 --k 100 --spacing 5.0 --step 5

use clap::Parser;
use giscup_2026::geometry::PolygonEnvelope;
use giscup_2026::io::parse_input;
use giscup_2026::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};
use rstar::RTree;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser, Debug)]
#[command(name = "animate")]
#[command(about = "Generate an HTML convergence animation of greedy antenna placement")]
struct Args {
    /// Path to the building footprints JSON.
    #[arg(short, long)]
    input: PathBuf,

    /// Output HTML file.
    #[arg(short, long, default_value = "animation.html")]
    output: PathBuf,

    /// Coverage threshold τ.
    #[arg(long)]
    tau: f64,

    /// Number of antennas k.
    #[arg(long)]
    k: usize,

    /// Candidate sampling spacing.
    #[arg(long, default_value = "5.0")]
    spacing: f64,

    /// Canvas pixel size (square).
    #[arg(long, default_value = "900")]
    canvas: usize,

    /// Capture a frame every N antennas placed (1 = every round).
    #[arg(long, default_value = "1")]
    step: usize,
}

// ---------------------------------------------------------------------------
// World → canvas transform (mirrors SvgTransform but for JavaScript output)
// ---------------------------------------------------------------------------

struct Transform {
    min_x: f64,
    min_y: f64,
    scale: f64,
    pad: f64,
    draw_h: f64,
}

impl Transform {
    fn new(buildings: &[giscup_2026::geometry::Polygon], canvas: usize, padding: f64) -> Self {
        let draw = canvas as f64 - padding * 2.0;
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

    fn wx(&self, x: f64) -> f64 {
        self.pad + (x - self.min_x) * self.scale
    }

    fn wy(&self, y: f64) -> f64 {
        // Flip Y axis: world bottom → canvas top
        self.pad + self.draw_h - (y - self.min_y) * self.scale
    }
}

// ---------------------------------------------------------------------------
// JSON serialization helpers (no serde needed)
// ---------------------------------------------------------------------------

/// Serialize a list of polygons as a JS array of arrays of [x, y] pairs.
/// All coordinates are already in canvas pixel space.
fn buildings_to_canvas_json(
    buildings: &[giscup_2026::geometry::Polygon],
    t: &Transform,
) -> String {
    let mut out = String::from("[");
    for (i, poly) in buildings.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        write!(out, "\"id\":{},\"pts\":[", poly.id).unwrap();
        for (j, v) in poly.vertices.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            write!(out, "[{:.2},{:.2}]", t.wx(v.x), t.wy(v.y)).unwrap();
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

/// Serialize frames as a JS array.
/// Each frame: `{antennas: [[cx,cy],...], score: N, serviced_ids: [...]}`
fn frames_to_json(
    frames: &[FrameData],
    t: &Transform,
) -> String {
    let mut out = String::from("[");
    for (i, frame) in frames.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        // antennas
        out.push_str("\"antennas\":[");
        for (j, ant) in frame.antennas.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            write!(out, "[{:.2},{:.2}]", t.wx(ant[0]), t.wy(ant[1])).unwrap();
        }
        out.push_str("],");
        // score
        write!(out, "\"score\":{},", frame.score).unwrap();
        // serviced_ids
        out.push_str("\"serviced_ids\":[");
        for (j, id) in frame.serviced_ids.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            write!(out, "{}", id).unwrap();
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

// ---------------------------------------------------------------------------
// Frame data
// ---------------------------------------------------------------------------

struct FrameData {
    /// Antenna positions in world coordinates.
    antennas: Vec<[f64; 2]>,
    score: usize,
    serviced_ids: Vec<usize>,
}

// ---------------------------------------------------------------------------
// HTML template
// ---------------------------------------------------------------------------

fn build_html(
    buildings_json: &str,
    frames_json: &str,
    canvas_px: usize,
    total_k: usize,
    total_buildings: usize,
    tau: f64,
) -> String {
    let c = canvas_px;
    format!(r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>GIS Cup 2026 — Greedy Convergence (τ={tau}, k={total_k})</title>
<style>
  body {{ margin: 0; background: #0f0f1a; color: #ccc; font-family: monospace; display: flex; flex-direction: column; align-items: center; padding: 16px; }}
  h1 {{ font-size: 15px; margin: 0 0 8px; color: #8af; }}
  #canvas-wrap {{ position: relative; }}
  canvas {{ display: block; border: 1px solid #334; border-radius: 4px; }}
  #controls {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; flex-wrap: wrap; justify-content: center; }}
  button {{ background: #223; border: 1px solid #448; color: #adf; padding: 4px 14px; border-radius: 4px; cursor: pointer; font-family: monospace; font-size: 13px; }}
  button:hover {{ background: #334; }}
  #scrubber {{ width: 300px; accent-color: #4af; }}
  select {{ background: #223; border: 1px solid #448; color: #adf; padding: 3px 6px; border-radius: 4px; font-family: monospace; font-size: 13px; }}
  #status {{ font-size: 13px; color: #8cf; min-width: 260px; text-align: center; }}
</style>
</head>
<body>
<h1>GIS Cup 2026 — Greedy Convergence Animation &nbsp;|&nbsp; τ={tau} &nbsp; k={total_k} &nbsp; buildings={total_buildings}</h1>
<div id="canvas-wrap">
  <canvas id="cv" width="{c}" height="{c}"></canvas>
</div>
<div id="controls">
  <button id="btn-prev">&#9664; Prev</button>
  <button id="btn-play">&#9654; Play</button>
  <button id="btn-next">Next &#9654;</button>
  <input type="range" id="scrubber" min="0" value="0"/>
  <select id="fps-sel">
    <option value="2">2 fps</option>
    <option value="5" selected>5 fps</option>
    <option value="10">10 fps</option>
    <option value="20">20 fps</option>
    <option value="30">30 fps</option>
  </select>
  <div id="status">Frame 0/0 | Score 0/{total_buildings}</div>
</div>

<script>
"use strict";

// ---- Embedded data --------------------------------------------------------
const BUILDINGS = {buildings_json};
const FRAMES    = {frames_json};
const TOTAL_K   = {total_k};
const TOTAL_B   = {total_buildings};

// ---- Pre-build serviced-id sets as Sets for O(1) lookup -------------------
const FRAME_SETS = FRAMES.map(f => new Set(f.serviced_ids));

// ---- Canvas setup ---------------------------------------------------------
const canvas = document.getElementById('cv');
const ctx    = canvas.getContext('2d');

// ---- Player state ---------------------------------------------------------
let curFrame  = 0;
let playing   = false;
let intervalId = null;

const scrubber = document.getElementById('scrubber');
scrubber.max   = FRAMES.length - 1;

function getFps() {{
  return parseInt(document.getElementById('fps-sel').value, 10);
}}

// ---- Rendering ------------------------------------------------------------
function draw(frameIdx) {{
  const frame   = FRAMES[frameIdx];
  const serviced = FRAME_SETS[frameIdx];
  const W = canvas.width;
  const H = canvas.height;

  // Background
  ctx.fillStyle = '#1a1a2e';
  ctx.fillRect(0, 0, W, H);

  // Buildings
  for (const b of BUILDINGS) {{
    const pts = b.pts;
    if (pts.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    if (serviced.has(b.id)) {{
      ctx.fillStyle   = 'rgba(45, 122, 79, 0.85)';
      ctx.strokeStyle = '#5aba80';
    }} else {{
      ctx.fillStyle   = 'rgba(74, 111, 165, 0.75)';
      ctx.strokeStyle = '#7ba3d4';
    }}
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.stroke();
  }}

  // Antenna dots
  for (const [ax, ay] of frame.antennas) {{
    // Glow
    ctx.beginPath();
    ctx.arc(ax, ay, 10, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(255, 68, 68, 0.25)';
    ctx.fill();
    // Dot
    ctx.beginPath();
    ctx.arc(ax, ay, 5, 0, 2 * Math.PI);
    ctx.fillStyle   = '#ff4444';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth   = 1.2;
    ctx.fill();
    ctx.stroke();
  }}

  // Overlay text
  const nAnt = frame.antennas.length;
  const score = frame.score;
  ctx.fillStyle = 'rgba(15, 15, 26, 0.65)';
  ctx.fillRect(6, 6, 310, 26);
  ctx.fillStyle = '#adf';
  ctx.font = '13px monospace';
  ctx.fillText(`Antennas: ${{nAnt}}/${{TOTAL_K}}  |  Serviced: ${{score}}/${{TOTAL_B}}`, 12, 23);
}}

// ---- UI update ------------------------------------------------------------
function update(frameIdx) {{
  curFrame = Math.max(0, Math.min(FRAMES.length - 1, frameIdx));
  scrubber.value = curFrame;
  draw(curFrame);
  const score = FRAMES[curFrame].score;
  document.getElementById('status').textContent =
    `Frame ${{curFrame + 1}}/${{FRAMES.length}} | Score ${{score}}/${{TOTAL_B}}`;
}}

// ---- Controls -------------------------------------------------------------
document.getElementById('btn-prev').addEventListener('click', () => {{
  stopPlay(); update(curFrame - 1);
}});
document.getElementById('btn-next').addEventListener('click', () => {{
  stopPlay(); update(curFrame + 1);
}});
scrubber.addEventListener('input', () => {{
  stopPlay(); update(parseInt(scrubber.value, 10));
}});
document.getElementById('fps-sel').addEventListener('change', () => {{
  if (playing) {{ stopPlay(); startPlay(); }}
}});

function startPlay() {{
  playing = true;
  document.getElementById('btn-play').textContent = '\u23F8 Pause';
  intervalId = setInterval(() => {{
    if (curFrame >= FRAMES.length - 1) {{ stopPlay(); return; }}
    update(curFrame + 1);
  }}, 1000 / getFps());
}}

function stopPlay() {{
  playing = false;
  document.getElementById('btn-play').textContent = '\u25B6 Play';
  if (intervalId !== null) {{ clearInterval(intervalId); intervalId = null; }}
}}

document.getElementById('btn-play').addEventListener('click', () => {{
  if (playing) stopPlay(); else startPlay();
}});

// ---- Initial render -------------------------------------------------------
update(0);
</script>
</body>
</html>
"#,
        tau = tau,
        total_k = total_k,
        total_buildings = total_buildings,
        buildings_json = buildings_json,
        frames_json = frames_json,
        c = c,
    )
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    env_logger::init();
    let args = Args::parse();

    // Parse input
    let dataset = parse_input(&args.input)
        .unwrap_or_else(|e| panic!("Cannot read {:?}: {e}", args.input));
    let buildings = dataset.buildings;
    let n = buildings.len();
    println!("Loaded {} buildings", n);

    // Build R-tree
    let envelopes: Vec<PolygonEnvelope> =
        buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect();
    let rtree = RTree::bulk_load(envelopes);

    // Generate candidates
    let candidates = generate_candidates(&buildings, args.spacing, &rtree);
    println!("Generated {} candidates", candidates.len());

    // Determine snapshot points: every `step` rounds, up to k
    let step = args.step.max(1);
    // snapshot_ks are the points at which we want a snapshot BEFORE k_max
    // Frame 0 = 0 antennas (initial state, score 0) is added manually.
    // Snapshots: step, 2*step, 3*step, ... up to (but not necessarily including) k
    let snapshot_ks: Vec<usize> = (step..args.k).step_by(step).collect();

    println!(
        "Running greedy up to k={} with {} intermediate snapshots (step={})...",
        args.k,
        snapshot_ks.len(),
        step
    );

    // Run greedy with snapshots
    let solutions = greedy_placement_with_snapshots_spu(
        args.k,
        args.tau,
        &buildings,
        &candidates,
        &rtree,
        &snapshot_ks,
        2.0,
        None,
        None,
    );

    // Build frame list: frame 0 is the empty state
    let mut frames: Vec<FrameData> = Vec::with_capacity(solutions.len() + 1);
    // Initial frame: no antennas
    frames.push(FrameData {
        antennas: vec![],
        score: 0,
        serviced_ids: vec![],
    });
    for sol in &solutions {
        frames.push(FrameData {
            antennas: sol.antennas.iter().map(|p| [p.x, p.y]).collect(),
            score: sol.service_score,
            serviced_ids: sol.serviced_buildings.clone(),
        });
    }

    if let Some(last) = solutions.last() {
        println!(
            "Greedy complete: {} antennas, score = {}/{}",
            last.antennas.len(),
            last.service_score,
            n
        );
    }

    // Build coordinate transform
    let padding = 30.0_f64;
    let t = Transform::new(&buildings, args.canvas, padding);

    // Serialize data
    let buildings_json = buildings_to_canvas_json(&buildings, &t);
    let frames_json = frames_to_json(&frames, &t);

    // Generate HTML
    let html = build_html(
        &buildings_json,
        &frames_json,
        args.canvas,
        args.k,
        n,
        args.tau,
    );

    // Write output
    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(&args.output, &html).expect("Failed to write HTML file");
    println!("Written to {:?}", args.output);
    println!("Frames: {} (including initial empty frame)", frames.len());
}
