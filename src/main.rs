//! GIS Cup 2026 — Antenna Placement Optimization
//!
//! Given a set of building footprints, place k antennas on building perimeters
//! to maximize the number of buildings with sufficient coverage (≥ τ fraction
//! of perimeter visible from at least one antenna).

mod coverage;
mod geometry;
mod io;
mod optimizer;
mod visibility;
#[cfg(test)]
mod tests;

use crate::geometry::PolygonEnvelope;
use crate::io::SubProblemResult;
use crate::optimizer::{generate_candidates, greedy_placement, simulated_annealing};
use clap::Parser;
use log::info;
use rstar::RTree;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "giscup-2026")]
#[command(about = "ACM SIGSPATIAL 2026 GIS Cup — Antenna Placement Optimization")]
struct Args {
    /// Path to the building footprints input file.
    #[arg(short, long)]
    input: PathBuf,

    /// Path for the submission output file.
    #[arg(short, long, default_value = "submission.txt")]
    output: PathBuf,

    /// Threshold values (comma-separated, e.g. "0.3,0.5,0.7").
    #[arg(short, long, value_delimiter = ',')]
    tau: Vec<f64>,

    /// Number of antennas values (comma-separated, e.g. "50,100,200").
    #[arg(short, long, value_delimiter = ',')]
    k: Vec<usize>,

    /// Candidate sampling spacing (smaller = more candidates = slower but better).
    #[arg(long, default_value = "5.0")]
    spacing: f64,

    /// Enable simulated annealing refinement.
    #[arg(long, default_value = "false")]
    anneal: bool,

    /// SA iterations.
    #[arg(long, default_value = "10000")]
    sa_iters: usize,

    /// SA initial temperature.
    #[arg(long, default_value = "5.0")]
    sa_temp: f64,

    /// SA cooling rate.
    #[arg(long, default_value = "0.9995")]
    sa_cooling: f64,
}

fn main() {
    env_logger::init();
    let args = Args::parse();
    let total_start = Instant::now();

    // Parse input
    info!("Parsing input from {:?}", args.input);
    let dataset = io::parse_input(&args.input).expect("Failed to parse input file");
    let buildings = dataset.buildings;
    info!("Loaded {} buildings", buildings.len());

    // Build R-tree spatial index
    info!("Building R-tree spatial index...");
    let envelopes: Vec<PolygonEnvelope> = buildings
        .iter()
        .map(|b| PolygonEnvelope::from_polygon(b))
        .collect();
    let rtree = RTree::bulk_load(envelopes);
    info!("R-tree built");

    // Generate candidate positions
    info!("Generating candidate antenna positions (spacing = {})...", args.spacing);
    let candidates = generate_candidates(&buildings, args.spacing);

    // Solve each sub-problem
    let mut results: Vec<SubProblemResult> = Vec::new();

    // Sort k values descending so we can potentially reuse larger solutions
    let mut k_values = args.k.clone();
    k_values.sort_unstable();
    k_values.dedup();

    let mut tau_values = args.tau.clone();
    tau_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tau_values.dedup();

    for &tau in &tau_values {
        for &k in &k_values {
            let start = Instant::now();
            info!("=== Solving sub-problem: τ = {}, k = {} ===", tau, k);

            // Phase 1: Greedy placement
            let mut solution = greedy_placement(k, tau, &buildings, &candidates, &rtree);

            // Phase 2: Optional simulated annealing refinement
            if args.anneal {
                info!("Running simulated annealing refinement...");
                solution = simulated_annealing(
                    solution,
                    tau,
                    &buildings,
                    &candidates,
                    &rtree,
                    args.sa_iters,
                    args.sa_temp,
                    args.sa_cooling,
                );
            }

            let elapsed = start.elapsed();
            info!(
                "  Sub-problem (τ={}, k={}) done in {:.1}s: score = {}",
                tau, k, elapsed.as_secs_f64(), solution.service_score
            );

            results.push(SubProblemResult {
                tau,
                k,
                antennas: solution.antennas,
                serviced_building_ids: solution.serviced_buildings,
            });
        }
    }

    // Write output
    info!("Writing submission to {:?}", args.output);
    io::write_submission_file(&args.output, &results).expect("Failed to write output");

    let total_elapsed = total_start.elapsed();
    info!("Total time: {:.1}s", total_elapsed.as_secs_f64());

    println!("Done! Submission written to {:?}", args.output);
    println!("Total service scores:");
    for r in &results {
        println!("  τ={}, k={}: score = {}", r.tau, r.k, r.serviced_building_ids.len());
    }
}
