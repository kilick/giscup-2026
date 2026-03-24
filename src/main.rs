//! GIS Cup 2026 — Antenna Placement Optimization
//!
//! Given a set of building footprints, place k antennas on building perimeters
//! to maximize the number of buildings with sufficient coverage (≥ τ fraction
//! of perimeter visible from at least one antenna).

mod coverage;
mod geometry;
mod io;
mod optimizer;
mod precompute;
mod shadowmap;
mod svg;
mod visibility;
#[cfg(test)]
mod tests;

use crate::coverage::SampledBuilding;
use crate::geometry::PolygonEnvelope;
use crate::io::SubProblemResult;
use crate::optimizer::{
    generate_candidates, grasp_construction, backtracking_refinement,
    greedy_placement_with_snapshots_spu, simulated_annealing,
};
use crate::precompute::VisibilityTable;
use crate::svg::{render_svg, render_svg_with_coverage, SvgColors};
use crate::visibility::compute_coverage_from_set;
use clap::Parser;
use log::info;
use rstar::RTree;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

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

    /// Coverage samples per unit length for greedy (lower = faster, less accurate ranking).
    /// Default 3.0 balances accuracy with speed. Use 0.5 for ~6x faster greedy with
    /// coarser ranking, or higher values to reduce verification losses.
    #[arg(long, default_value = "3.0")]
    greedy_spu: f64,

    /// Enable simulated annealing refinement.
    #[arg(long, default_value = "true")]
    anneal: bool,

    /// SA iterations (scaled 2x for tau >= 0.6).
    #[arg(long, default_value = "200000")]
    sa_iters: usize,

    /// SA initial temperature (scaled 2x for tau >= 0.6).
    #[arg(long, default_value = "5.0")]
    sa_temp: f64,

    /// SA cooling rate.
    #[arg(long, default_value = "0.99985")]
    sa_cooling: f64,

    /// Print a detailed phase timing breakdown at the end.
    #[arg(long, default_value = "false")]
    profile: bool,

    /// Directory for SVG visualizations (input overview + per-subproblem results).
    /// Created automatically if it does not exist. Skip SVG output when absent.
    #[arg(long)]
    visualize_dir: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Phase timing tracker
// ---------------------------------------------------------------------------

struct PhaseTimer {
    phases: Vec<(String, Duration)>,
    current_phase: Option<(String, Instant)>,
}

impl PhaseTimer {
    fn new() -> Self {
        Self { phases: Vec::new(), current_phase: None }
    }

    fn start(&mut self, name: impl Into<String>) {
        self.finish(); // close previous phase if any
        self.current_phase = Some((name.into(), Instant::now()));
    }

    fn finish(&mut self) {
        if let Some((name, start)) = self.current_phase.take() {
            self.phases.push((name, start.elapsed()));
        }
    }

    fn print_report(&mut self, total: Duration) {
        self.finish();
        println!();
        println!("┌─────────────────────────────────────────────┬──────────┬────────┐");
        println!("│ Phase                                        │   Time   │   %    │");
        println!("├─────────────────────────────────────────────┼──────────┼────────┤");
        let total_secs = total.as_secs_f64();
        for (name, dur) in &self.phases {
            let secs = dur.as_secs_f64();
            let pct = if total_secs > 0.0 { secs / total_secs * 100.0 } else { 0.0 };
            println!(
                "│ {:<44} │ {:>6.1}s  │ {:>5.1}% │",
                name, secs, pct
            );
        }
        println!("├─────────────────────────────────────────────┼──────────┼────────┤");
        println!("│ {:<44} │ {:>6.1}s  │ 100.0% │", "TOTAL", total_secs);
        println!("└─────────────────────────────────────────────┴──────────┴────────┘");
        println!();
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    env_logger::init();
    let args = Args::parse();
    let total_start = Instant::now();
    let mut timer = PhaseTimer::new();

    // ── Parse input ──────────────────────────────────────────────────────────
    timer.start("Parse input");
    info!("Parsing input from {:?}", args.input);
    let dataset = io::parse_input(&args.input).expect("Failed to parse input file");
    let buildings = dataset.buildings;
    let original_ids = dataset.original_ids;
    let n = buildings.len();
    info!("Loaded {} buildings", n);

    // ── Optional: write input overview SVG ───────────────────────────────────
    if let Some(ref vis_dir) = args.visualize_dir {
        fs::create_dir_all(vis_dir).expect("Failed to create visualize-dir");
        let colors = SvgColors::default();
        let svg = render_svg(&buildings, &[], &[], 900, 30.0, &colors, "Input — all buildings");
        let path = vis_dir.join("input.svg");
        fs::write(&path, &svg).expect("Failed to write input.svg");
        info!("Wrote {:?}", path);
    }

    // ── Build R-tree ─────────────────────────────────────────────────────────
    timer.start("Build R-tree");
    let envelopes: Vec<PolygonEnvelope> =
        buildings.iter().map(|b| PolygonEnvelope::from_polygon(b)).collect();
    let rtree = RTree::bulk_load(envelopes);

    // ── Generate candidates ──────────────────────────────────────────────────
    timer.start("Generate candidates");
    info!("Generating candidate antenna positions (spacing = {})...", args.spacing);
    let candidates = generate_candidates(&buildings, args.spacing, &rtree);

    // ── Precompute visibility table (tau-independent) ─────────────────────
    let vis_table: Option<VisibilityTable> = if args.anneal {
        timer.start("Precompute visibility table");
        // Compute bounding box diagonal for max_range
        let max_range: Option<f64> = if buildings.len() >= 50 {
            let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
            let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
            for b in &buildings {
                for v in &b.vertices {
                    min_x = min_x.min(v.x);
                    min_y = min_y.min(v.y);
                    max_x = max_x.max(v.x);
                    max_y = max_y.max(v.y);
                }
            }
            let diag = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt();
            Some(diag / 3.0)
        } else {
            None
        };

        let sampled_for_table: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, 2.0))
            .collect();
        Some(VisibilityTable::build(
            &candidates, &buildings, &sampled_for_table, &rtree, max_range,
        ))
    } else {
        None
    };

    // ── Solve sub-problems ───────────────────────────────────────────────────
    let mut results: Vec<SubProblemResult> = Vec::new();
    let mut phase_scores: Vec<(String, usize, usize, Duration, Duration)> = Vec::new();

    let mut k_values = args.k.clone();
    k_values.sort_unstable();
    k_values.dedup();

    let mut tau_values = args.tau.clone();
    tau_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tau_values.dedup();

    // For each τ, run greedy once up to k_max and snapshot at smaller k values.
    for &tau in &tau_values {
        let k_max = *k_values.last().expect("at least one k value");
        let snapshot_ks: Vec<usize> = k_values[..k_values.len() - 1].to_vec();

        // ── Greedy ───────────────────────────────────────────────────────────
        timer.start(format!("Greedy τ={tau} k={k_max}"));
        let greedy_start = Instant::now();
        info!("=== Solving τ={tau} up to k={k_max} (snapshots at {snapshot_ks:?}) ===");

        let mut solutions = greedy_placement_with_snapshots_spu(
            k_max, tau, &buildings, &candidates, &rtree, &snapshot_ks, args.greedy_spu,
        );
        let greedy_elapsed = greedy_start.elapsed();
        info!("  Greedy (τ={tau}) done in {:.1}s", greedy_elapsed.as_secs_f64());

        let all_ks: Vec<usize> =
            snapshot_ks.iter().cloned().chain(std::iter::once(k_max)).collect();

        for (k, mut solution) in all_ks.into_iter().zip(solutions.drain(..)) {
            let greedy_score = solution.service_score;
            let sa_elapsed;

            // ── GRASP multi-start for low k ────────────────────────────────
            // When k is small, every antenna matters. Run multiple randomized
            // greedy constructions + backtracking and keep the best.
            if k <= 25 && greedy_score < buildings.len() {
                timer.start(format!("GRASP τ={tau} k={k}"));
                let grasp_start = Instant::now();
                let n_starts = if k <= 10 { 20 } else { 10 };
                let mut rng = rand::thread_rng();

                info!("  GRASP: {n_starts} randomized starts for τ={tau}, k={k}");
                for s in 0..n_starts {
                    let alpha = 0.3; // admit candidates within 30% of best
                    let mut candidate_sol = grasp_construction(
                        k, tau, &buildings, &candidates, &rtree,
                        args.greedy_spu, alpha, &mut rng,
                        vis_table.as_ref(),
                    );

                    // Backtracking refinement
                    backtracking_refinement(
                        &mut candidate_sol, tau, &buildings, &candidates, &rtree,
                        args.greedy_spu, vis_table.as_ref(),
                    );

                    if candidate_sol.service_score > solution.service_score {
                        info!("    GRASP start {}: score {} → {} (improved)",
                            s + 1, solution.service_score, candidate_sol.service_score);
                        solution = candidate_sol;
                    }
                }
                let grasp_elapsed = grasp_start.elapsed();
                info!("  GRASP done in {:.1}s, best score = {}",
                    grasp_elapsed.as_secs_f64(), solution.service_score);
            }

            let post_grasp_score = solution.service_score;

            if args.anneal && solution.service_score < buildings.len() {
                // ── Simulated annealing ───────────────────────────────────────
                // Skip SA when greedy already services all buildings — nothing to improve.
                // Scale iterations and temperature for high tau (harder landscape).
                let eff_iters = if tau >= 0.6 { args.sa_iters * 2 } else { args.sa_iters };
                let eff_temp = if tau >= 0.6 { args.sa_temp * 2.0 } else { args.sa_temp };

                timer.start(format!("SA τ={tau} k={k}"));
                let sa_start = Instant::now();
                info!("Running simulated annealing for τ={tau}, k={k} (iters={eff_iters}, temp={eff_temp:.1})...");
                solution = simulated_annealing(
                    solution,
                    tau,
                    &buildings,
                    &candidates,
                    &rtree,
                    eff_iters,
                    eff_temp,
                    args.sa_cooling,
                    vis_table.as_ref(),
                );
                sa_elapsed = sa_start.elapsed();
                info!("  SA done in {:.1}s", sa_elapsed.as_secs_f64());
            } else {
                if args.anneal && greedy_score >= buildings.len() {
                    info!("  Skipping SA — greedy already services all {} buildings", buildings.len());
                }
                sa_elapsed = Duration::ZERO;
            }

            info!(
                "  Sub-problem (τ={tau}, k={k}): greedy={greedy_score}  grasp={post_grasp_score}  final={}",
                solution.service_score
            );

            // ── Verification pass ────────────────────────────────────────────
            timer.start(format!("Verify τ={tau} k={k}"));
            let mut verified_ids: Vec<usize> = Vec::new();
            let mut gained = 0usize;
            let mut lost = 0usize;
            let solver_serviced: std::collections::HashSet<usize> =
                solution.serviced_buildings.iter().copied().collect();

            let mut verified_coverages: Vec<f64> = Vec::with_capacity(buildings.len());
            for (bid, building) in buildings.iter().enumerate() {
                let cov = compute_coverage_from_set(
                    &solution.antennas, building, &buildings, &rtree,
                );
                verified_coverages.push(cov);
                let passes = cov >= tau;
                let solver_said = solver_serviced.contains(&bid);
                if passes {
                    verified_ids.push(bid);
                }
                if passes && !solver_said {
                    gained += 1;
                }
                if !passes && solver_said {
                    lost += 1;
                }
            }
            if gained > 0 || lost > 0 {
                info!(
                    "  Verification adjusted: +{gained} gained, -{lost} lost (solver={}, verified={})",
                    solution.service_score, verified_ids.len()
                );
            }
            let verified_score = verified_ids.len();

            phase_scores.push((
                format!("τ={tau} k={k}"),
                greedy_score,
                verified_score,
                greedy_elapsed,
                sa_elapsed,
            ));

            // Map internal indices → original IDs for output
            let serviced_orig_ids: Vec<String> = verified_ids
                .iter()
                .map(|&idx| original_ids[idx].clone())
                .collect();

            let result = SubProblemResult {
                tau,
                k,
                antennas: solution.antennas,
                serviced_building_ids: serviced_orig_ids,
            };

            // ── Optional: write per-subproblem SVG with edge visibility ──────
            if let Some(ref vis_dir) = args.visualize_dir {
                use crate::visibility::compute_edge_visibility;

                let colors = SvgColors::default();
                let tau_str = format!("{}", tau).replace('.', "p");
                let title = format!("τ={tau} k={k}  serviced={}/{}", verified_ids.len(), n);

                // Compute per-building edge visibility for the illumination overlay
                let edge_vis: Vec<_> = buildings.iter()
                    .map(|b| compute_edge_visibility(&result.antennas, b, &buildings, &rtree))
                    .collect();

                let svg = render_svg_with_coverage(
                    &buildings,
                    &result.antennas,
                    &verified_ids,
                    &edge_vis,
                    &verified_coverages,
                    tau,
                    900,
                    30.0,
                    &colors,
                    &title,
                );
                let filename = format!("result_tau{}_k{}.svg", tau_str, k);
                let path = vis_dir.join(&filename);
                fs::write(&path, &svg).expect("Failed to write result SVG");
                info!("Wrote {:?}", path);
            }

            results.push(result);
        }
    }

    // ── Write submission ─────────────────────────────────────────────────────
    timer.start("Write output");
    info!("Writing submission to {:?}", args.output);
    io::write_submission_file(&args.output, &results).expect("Failed to write output");
    timer.finish();

    let total_elapsed = total_start.elapsed();

    // ── Summary report ───────────────────────────────────────────────────────
    println!();
    println!("╔═══════════════════════════════════════════════════════════════════╗");
    println!("║               GIS Cup 2026 — Results Summary                     ║");
    println!("╠══════════╦═════╦══════════╦══════════╦═════════════════════════╗  ║");
    println!("║   τ      ║  k  ║  Greedy  ║  Final   ║  Serviced / Total       ║  ║");
    println!("╠══════════╬═════╬══════════╬══════════╬═════════════════════════╣  ║");
    for (label, greedy_score, final_score, _g_dur, _sa_dur) in &phase_scores {
        let pct = *final_score as f64 / n as f64 * 100.0;
        let sa_improvement = if *final_score > *greedy_score {
            format!("+{}", final_score - greedy_score)
        } else {
            "  —".to_string()
        };
        println!(
            "║  {:<7} ║ {:>3} ║  {:>6}  ║  {:>6}  ║  {}/{} ({:.1}%)  SA: {:>4} ║  ║",
            label,
            "",         // k is in label
            greedy_score,
            final_score,
            final_score, n, pct,
            sa_improvement,
        );
    }
    println!("╚══════════╩═════╩══════════╩══════════╩═════════════════════════╝  ║");
    println!("╚═══════════════════════════════════════════════════════════════════╝");

    println!();
    println!(
        "  Input:      {} buildings,  {} candidates",
        n, candidates.len()
    );
    println!(
        "  Output:     {:?}",
        args.output
    );
    println!(
        "  Total time: {:.1}s",
        total_elapsed.as_secs_f64()
    );

    if args.profile {
        timer.print_report(total_elapsed);
    }
}
