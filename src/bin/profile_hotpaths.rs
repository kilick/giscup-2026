//! Hot-path latency profiler for the GIS Cup solver.
//!
//! Measures wall-clock time and call counts for the critical functions
//! in the solver pipeline: visibility checks, coverage computation,
//! R-tree queries, greedy evaluation, SA iteration.
//!
//! Usage: cargo run --release --bin profile_hotpaths -- --input data/benchmarks/very_large.json

use clap::Parser;
use giscup_2026::coverage::{CoverageState, SampledBuilding};
use giscup_2026::geometry::*;
use giscup_2026::io::parse_json;
use giscup_2026::optimizer::generate_candidates;
use giscup_2026::precompute::VisibilityTable;
use giscup_2026::visibility::{is_visible, is_visible_fast, compute_coverage_from_set, compute_coverage_from_set_exact};
use rstar::RTree;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(short, long)]
    input: String,
}

fn main() {
    let args = Args::parse();
    let dataset = parse_json(std::path::Path::new(&args.input)).expect("Failed to parse input");
    let buildings = dataset.buildings;
    let n = buildings.len();
    println!("=== Hot-Path Latency Profile ===");
    println!("Buildings: {n}");
    println!();

    // ─── R-tree build ────────────────────────────────────────────────
    let t = Instant::now();
    let envelopes: Vec<PolygonEnvelope> = buildings.iter().map(PolygonEnvelope::from_polygon).collect();
    let rtree = RTree::bulk_load(envelopes);
    println!("R-tree build: {:.3}ms ({n} buildings)", t.elapsed().as_secs_f64() * 1000.0);

    // ─── Candidate generation ────────────────────────────────────────
    let spacing = 5.0;
    let t = Instant::now();
    let candidates = generate_candidates(&buildings, spacing, &rtree);
    let n_cands = candidates.len();
    println!("Candidate gen: {:.1}ms ({n_cands} candidates, spacing={spacing})",
        t.elapsed().as_secs_f64() * 1000.0);

    // ─── is_visible: single call ─────────────────────────────────────
    let test_antenna = candidates[0].position;
    let test_target_bid = if candidates[0].building_id == 0 { 1 } else { 0 };
    let test_target = buildings[test_target_bid].vertices[0];

    let t = Instant::now();
    let iters = 10_000;
    for _ in 0..iters {
        std::hint::black_box(is_visible(test_antenna, test_target, test_target_bid, &buildings, &rtree));
    }
    let vis_ns = t.elapsed().as_nanos() as f64 / iters as f64;
    println!();
    println!("is_visible (single call): {vis_ns:.0}ns ({:.1}µs)", vis_ns / 1000.0);
    println!("  → {:.0}K calls/sec", 1e9 / vis_ns / 1000.0);

    // ─── is_visible: batch across buildings ──────────────────────────
    let t = Instant::now();
    let batch = 100.min(n);
    let mut vis_count = 0u64;
    for bid in 0..batch {
        let target = buildings[bid].vertices[0];
        if is_visible(test_antenna, target, bid, &buildings, &rtree) {
            vis_count += 1;
        }
    }
    let batch_us = t.elapsed().as_secs_f64() * 1e6 / batch as f64;
    println!("is_visible (batch {batch} buildings): {batch_us:.1}µs/call, {vis_count} visible");

    // ─── is_visible_fast (precompute variant) ──────────────────────────
    let t = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(is_visible_fast(test_antenna, test_target, test_target_bid, &buildings, &rtree));
    }
    let fast_ns = t.elapsed().as_nanos() as f64 / iters as f64;
    println!("is_visible_fast (single call): {fast_ns:.0}ns ({:.1}µs)", fast_ns / 1000.0);
    println!("  → speedup vs full: {:.1}x", vis_ns / fast_ns);

    // ─── segment_crosses_interior ────────────────────────────────────
    let seg_a = Point::new(0.0, 0.0);
    let seg_b = Point::new(100.0, 100.0);
    let edge = buildings[0].vertices[0];
    let edge2 = buildings[0].vertices[1];
    let t = Instant::now();
    let seg_iters = 1_000_000;
    for _ in 0..seg_iters {
        std::hint::black_box(segment_crosses_interior(seg_a, seg_b, edge, edge2));
    }
    let seg_ns = t.elapsed().as_nanos() as f64 / seg_iters as f64;
    println!();
    println!("segment_crosses_interior: {seg_ns:.1}ns/call");

    // ─── Polygon::contains ───────────────────────────────────────────
    let test_pt = Point::new(
        (buildings[0].vertices[0].x + buildings[0].vertices[1].x) / 2.0,
        (buildings[0].vertices[0].y + buildings[0].vertices[1].y) / 2.0,
    );
    let t = Instant::now();
    let contains_iters = 1_000_000;
    for _ in 0..contains_iters {
        std::hint::black_box(buildings[0].contains(test_pt));
    }
    let contains_ns = t.elapsed().as_nanos() as f64 / contains_iters as f64;
    println!("Polygon::contains (4 vertices): {contains_ns:.1}ns/call");

    // ─── R-tree AABB query ───────────────────────────────────────────
    let query_aabb = rstar::AABB::from_corners(
        [test_antenna.x - 50.0, test_antenna.y - 50.0],
        [test_antenna.x + 50.0, test_antenna.y + 50.0],
    );
    let t = Instant::now();
    let rtree_iters = 100_000;
    let mut rtree_hits = 0u64;
    for _ in 0..rtree_iters {
        rtree_hits += rtree.locate_in_envelope_intersecting(&query_aabb).count() as u64;
    }
    let rtree_ns = t.elapsed().as_nanos() as f64 / rtree_iters as f64;
    let avg_hits = rtree_hits as f64 / rtree_iters as f64;
    println!("R-tree AABB query (100m box): {rtree_ns:.0}ns/query, avg {avg_hits:.1} hits");

    // ─── Precompute vis_table ────────────────────────────────────────
    let spu = 3.0;
    let sampled: Vec<SampledBuilding> = buildings.iter()
        .map(|b| SampledBuilding::from_polygon(b, spu))
        .collect();
    let total_samples: usize = sampled.iter().map(|s| s.samples.len()).sum();
    println!();
    println!("Sampled buildings: {total_samples} total samples (spu={spu})");
    println!("  avg {:.1} samples/building", total_samples as f64 / n as f64);

    // Compute bbox diagonal for range limit
    let mut gmin_x = f64::MAX; let mut gmin_y = f64::MAX;
    let mut gmax_x = f64::MIN; let mut gmax_y = f64::MIN;
    for b in &buildings {
        for v in &b.vertices {
            gmin_x = gmin_x.min(v.x); gmin_y = gmin_y.min(v.y);
            gmax_x = gmax_x.max(v.x); gmax_y = gmax_y.max(v.y);
        }
    }
    let bbox_diag = ((gmax_x - gmin_x).powi(2) + (gmax_y - gmin_y).powi(2)).sqrt();
    let range_limit = bbox_diag / 3.0;

    // Precompute WITHOUT range limit (baseline)
    let t = Instant::now();
    let vt = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, None, spu);
    let no_range_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("Vis_table (no range, {n_cands} × {n}): {:.1}s ({:.2}ms/cand)",
        no_range_ms / 1000.0, no_range_ms / n_cands as f64);

    // Precompute WITH range limit
    let t = Instant::now();
    let _vt_ranged = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, Some(range_limit), spu);
    let ranged_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("Vis_table (range={range_limit:.0}, {n_cands} × {n}): {:.1}s ({:.2}ms/cand)",
        ranged_ms / 1000.0, ranged_ms / n_cands as f64);
    println!("  → range speedup: {:.1}x", no_range_ms / ranged_ms);
    let full_ms = ranged_ms; // use ranged as the standard going forward

    // ─── CoverageState marginal_gain_from_table ──────────────────────
    let state = CoverageState::new(&buildings, &rtree, spu);
    let tau = 0.5;
    let t = Instant::now();
    let mg_iters = n_cands.min(1000);
    for ci in 0..mg_iters {
        std::hint::black_box(state.marginal_gain_from_table(ci, tau, &vt));
    }
    let mg_us = t.elapsed().as_secs_f64() * 1e6 / mg_iters as f64;
    println!();
    println!("marginal_gain_from_table: {mg_us:.1}µs/call ({mg_iters} candidates)");
    println!("  → full greedy round ({n_cands} cands): {:.1}ms", mg_us * n_cands as f64 / 1000.0);

    // ─── SA iteration cost ───────────────────────────────────────────
    // Simulate one SA iteration: pick antenna, pick candidate, compute delta
    let mut sa_state = CoverageState::new(&buildings, &rtree, spu);
    // Place 10 antennas via greedy first
    let k_test = 10;
    let mut placed_cands = Vec::new();
    for _ in 0..k_test {
        let mut best = (0, ordered_float::OrderedFloat(0.0f64));
        let mut best_ci = 0;
        for ci in 0..n_cands {
            let g = sa_state.marginal_gain_from_table(ci, tau, &vt);
            if g > best { best = g; best_ci = ci; }
        }
        sa_state.place_antenna_from_table(best_ci, tau, &vt);
        placed_cands.push(best_ci);
    }

    // Measure SA delta eval: for each placed antenna, evaluate moving to a random candidate
    let t = Instant::now();
    let sa_eval_iters = 1000;
    for i in 0..sa_eval_iters {
        let _ant_idx = i % k_test;
        let ci = (i * 7 + 13) % n_cands;
        std::hint::black_box(sa_state.marginal_gain_from_table(ci, tau, &vt));
    }
    let sa_us = t.elapsed().as_secs_f64() * 1e6 / sa_eval_iters as f64;
    println!("SA delta eval (marginal_gain): {sa_us:.1}µs/iter");
    println!("  → {:.0}K SA iterations/sec", 1e6 / sa_us / 1000.0);

    // ─── compute_coverage_from_set (adaptive, verification) ──────────
    let test_antennas: Vec<Point> = placed_cands.iter().map(|&ci| candidates[ci].position).collect();
    let t = Instant::now();
    let cov_iters = 10.min(n);
    for bid in 0..cov_iters {
        std::hint::black_box(compute_coverage_from_set(&test_antennas, &buildings[bid], &buildings, &rtree));
    }
    let cov_ms = t.elapsed().as_secs_f64() * 1000.0 / cov_iters as f64;
    println!();
    println!("compute_coverage_from_set (adaptive, 10 antennas): {cov_ms:.2}ms/building");
    println!("  → full verification ({n} buildings): {:.1}s", cov_ms * n as f64 / 1000.0);

    // ─── compute_coverage_from_set_exact ──────────────────────────────
    let t = Instant::now();
    for bid in 0..cov_iters {
        std::hint::black_box(compute_coverage_from_set_exact(&test_antennas, &buildings[bid], &buildings, &rtree));
    }
    let exact_ms = t.elapsed().as_secs_f64() * 1000.0 / cov_iters as f64;
    println!("compute_coverage_from_set_exact (0.01 res, 10 ant): {exact_ms:.2}ms/building");
    println!("  → full exact verification ({n} buildings): {:.1}s", exact_ms * n as f64 / 1000.0);
    println!("  → exact/adaptive ratio: {:.1}x", exact_ms / cov_ms);

    // ─── Summary ─────────────────────────────────────────────────────
    println!();
    println!("=== Summary ===");
    println!("  Precompute:        {:.1}s ({:.2}ms/candidate)", full_ms / 1000.0, full_ms / n_cands as f64);
    println!("  Greedy round:      {:.1}ms ({n_cands} candidates)", mg_us * n_cands as f64 / 1000.0);
    println!("  SA iteration:      {sa_us:.1}µs → {:.0}K iter/sec", 1e6 / sa_us / 1000.0);
    println!("  is_visible:        {vis_ns:.0}ns/call");
    println!("  seg_crosses:       {seg_ns:.1}ns/call");
    println!("  R-tree query:      {rtree_ns:.0}ns/query ({avg_hits:.1} avg hits)");
    println!("  Verification:      {cov_ms:.2}ms/bld (adaptive), {exact_ms:.2}ms/bld (exact)");
}
