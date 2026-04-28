//! GIS Cup 2026 — Antenna Placement Optimization
//!
//! Given a set of building footprints, place k antennas on building perimeters
//! to maximize the number of buildings with sufficient coverage (≥ τ fraction
//! of perimeter visible from at least one antenna).

mod adaptive;
mod coverage;
mod geometry;
#[cfg(feature = "cuda")]
mod gpu_grid;
#[cfg(feature = "cuda")]
mod gpu_greedy;
#[cfg(feature = "cuda")]
mod gpu_precompute;
#[cfg(feature = "cuda")]
mod gpu_sa;
#[cfg(feature = "cuda")]
mod rt_visibility;
mod io;
mod live_viz;
mod optimizer;
mod precompute;
mod scheduler;
mod svg;
mod tiling;
mod upper_bound;
mod visibility;
#[cfg(test)]
mod tests;

use crate::coverage::SampledBuilding;
use crate::geometry::{Point, Polygon, PolygonEnvelope};
use crate::io::SubProblemResult;
use crate::live_viz::VizSender;
use crate::optimizer::{
    generate_candidates, grasp_construction, backtracking_refinement,
    greedy_placement_with_snapshots_spu, simulated_annealing, sa_restart_loop,
    simulated_annealing_timed, simulated_annealing_timed_seeded,
    perturb_solution, extract_subset,
    iterated_greedy, memetic_search, corridor_refinement, extend_solution,
    Candidate, compute_serviced_buildings, rescue_with_borderline_exact, verification_rescue,
};
use crate::precompute::VisibilityTable;
use crate::scheduler::{Scheduler, SubProblemState};
use crate::svg::{render_svg, SvgColors};
#[allow(unused_imports)]
use crate::svg::render_svg_with_coverage;
use crate::tiling::TileConfig;
use crate::visibility::compute_coverage_from_set;
use clap::Parser;
use log::info;
use rand::SeedableRng;
use rayon::prelude::*;
use rstar::RTree;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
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

    /// Threshold values (comma-separated). Defaults to the official GIS Cup
    /// 2026 competition values: 0.25, 0.5, 0.75.
    #[arg(short, long, value_delimiter = ',', default_value = "0.25,0.5,0.75")]
    tau: Vec<f64>,

    /// Number of antennas values (comma-separated). Defaults to the official
    /// GIS Cup 2026 competition values: 50, 500, 1000.
    #[arg(short, long, value_delimiter = ',', default_value = "50,500,1000")]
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
    #[arg(long, default_value = "300000")]
    sa_iters: usize,

    /// SA initial temperature (scaled 2x for tau >= 0.6).
    #[arg(long, default_value = "5.0")]
    sa_temp: f64,

    /// SA cooling rate (used only when --time-budget is not set).
    #[arg(long, default_value = "0.9999")]
    sa_cooling: f64,

    /// Total time budget in seconds for the entire solve.
    /// When set, SA uses time-based restarts instead of fixed iterations.
    /// More time = more restarts = better solutions (anytime algorithm).
    /// Default: 0 (disabled — uses --sa-iters instead).
    #[arg(long, default_value = "0")]
    time_budget: u64,

    /// Print a detailed phase timing breakdown at the end.
    #[arg(long, default_value = "false")]
    profile: bool,

    /// Directory for SVG visualizations (input overview + per-subproblem results).
    /// Created automatically if it does not exist. Skip SVG output when absent.
    #[arg(long)]
    visualize_dir: Option<PathBuf>,

    /// Start a live visualization dashboard on localhost (debug only).
    /// Optionally specify port (default 9876).
    #[arg(long)]
    live_viz: Option<Option<u16>>,

    /// SA restart strategy: "adaptive" (default), "reheat", "always", "never".
    ///   adaptive — perturb/GRASP for first 2 failures, then reheat only
    ///   reheat   — always reheat from global best (never perturb/GRASP)
    ///   always   — always perturb/GRASP (original behavior, never reheat)
    ///   never    — single long SA run, no restarts at all
    #[arg(long, default_value = "never")]
    sa_restart: String,

    /// Number of consecutive failed restarts before switching to reheat
    /// (only used with --sa-restart=adaptive).
    #[arg(long, default_value = "2")]
    sa_stagnation: u32,

    /// Levy flight scale for SA moves, as a fraction of the bounding box diagonal.
    /// Smaller = more local moves. 0.1 means ~63% of moves stay within 10% of diagonal.
    /// Set to 0 to use uniform random (old behavior).
    #[arg(long, default_value = "0.1")]
    levy_scale: f64,

    /// Force sequential SA instead of parallel workers during time-budget mode.
    /// Useful for benchmarking and debugging. Enabled automatically with --live-viz.
    #[arg(long, default_value = "false")]
    sequential: bool,

    /// Use iterated greedy: repeatedly build fresh GRASP solutions + short SA
    /// refinement, keeping the global best. Explores many basins instead of
    /// deeply refining one. Value is SA seconds per iteration (0 = pure GRASP).
    /// Recommended: 10-30. Requires --time-budget.
    #[arg(long)]
    iterated_greedy: Option<f64>,

    /// Population-based memetic search. Value is population size (e.g., 10).
    /// Evolves diverse solutions via crossover (greedy recombination of 2k
    /// parent antennas) + mutation (short SA). Requires --time-budget.
    #[arg(long)]
    memetic: Option<usize>,

    /// SA seconds per generation for memetic/iterated-greedy mutation phase.
    #[arg(long, default_value = "15")]
    mutation_sa: f64,

    /// Use GPU (CUDA) for visibility precompute. Requires NVIDIA GPU + driver.
    /// Build with: cargo build --release --features cuda
    #[arg(long, default_value = "false")]
    gpu: bool,

    /// Enable adaptive parallel search: run many SA instances with diverse
    /// configurations, learn which configs work best, and iteratively refine.
    /// Uses ALL available time. Requires --time-budget.
    #[arg(long, default_value = "false")]
    adaptive: bool,

    /// Use Late Acceptance Hill Climbing instead of SA acceptance criterion.
    /// Value is the buffer length L (0 = disabled, use SA). Typical: 5000-50000.
    /// LAHC accepts moves if new_score >= score_from_L_steps_ago.
    #[arg(long, default_value = "0")]
    lahc: usize,

    /// Seed for deterministic runs. When set, all randomized operations
    /// (GRASP, SA, restarts) use ChaCha8Rng seeded from this value,
    /// making results fully reproducible across runs.
    #[arg(long)]
    seed: Option<u64>,

    /// Use corridor method: fix most antennas, optimize N at a time.
    /// Value is corridor size (3-5 recommended). Requires --time-budget.
    /// Picks the most redundant antennas, removes them, and greedily re-places.
    #[arg(long)]
    corridor: Option<usize>,

    /// Time budget (seconds) for GRASP multi-start. When > 0, GRASP runs as
    /// many starts as possible within the budget instead of a fixed count.
    /// Applies to ALL k values (not just k ≤ 25). Default: 0 (use fixed count).
    #[arg(long, default_value = "0")]
    grasp_budget: f64,

    /// Auto-tune solver parameters based on dataset characteristics.
    /// Selects optimal tiling threshold, spacing, GRASP budget, SA temperature,
    /// LAHC/SA mode, and other parameters. CLI flags override auto-tuned values.
    #[arg(long, default_value = "false")]
    auto: bool,

    /// Cap on global candidate count (subsampled if exceeded). Default 10000
    /// keeps vis_table memory and on-the-fly greedy tractable. Raise for
    /// experiments with very fine spacing on small datasets.
    #[arg(long, default_value = "10000")]
    max_candidates: usize,

    /// Override the per-tile target building count for the tiled solver.
    /// Default is 300 (TileConfig::default).  Lower values produce more
    /// smaller tiles (more parallelism, more cross-tile boundaries);
    /// higher values produce fewer larger tiles (more SA work per tile,
    /// fewer boundaries).  Used for ablation experiments.
    #[arg(long)]
    tile_target: Option<usize>,

    /// Audit cross-tile coverage by re-running the final rescue with an
    /// unbounded antenna range and reporting any buildings the bbox_diag/4
    /// rescue missed.  These would be buildings serviced only by antennas
    /// far outside the per-building filter window — i.e. coverage that
    /// would be invisible to the rescue's spatial filter.  A 0 count means
    /// the antenna R-tree window is wide enough.  Adds ~30s per cell.
    #[arg(long, default_value = "false")]
    audit_cross_tile: bool,

    /// Partitioning strategy for the tiled solver.
    ///   grid     — regular nx × ny grid with nearest-center building
    ///              assignment (the default)
    ///   adaptive — quadtree subdivision: recursively splits the bbox
    ///              into 4 quadrants until each leaf has ≤ tile_target
    ///              buildings.  Helps on non-uniform density datasets
    ///              where the regular grid wastes compute on sparse cells.
    #[arg(long, value_enum, default_value_t = PartitionStrategy::Grid)]
    partition: PartitionStrategy,

    /// Run Phase 4 boundary-region SA after the per-tile refinement loop.
    /// On the WS2 observability sweep Phase 4 strict-won 0/9 cells, tied
    /// 1/9, and lost 8/9 (avg loss 344 buildings when losing).  Disabled
    /// by default since the time is more productively spent on more SA
    /// rounds in the main per-tile loop.  Set this flag to re-enable for
    /// experiments or future datasets where boundary effects might matter.
    #[arg(long, default_value = "false")]
    enable_phase4: bool,

    /// Dynamic per-cell budget allocation based on observed SA velocity.
    /// When enabled (default), each cell's sub-deadline is computed from
    /// measured gain-per-second of already-completed cells rather than
    /// only the static tau_w × k_factor weights. Robust to unknown
    /// dataset-shape mismatch where static weights mis-predict difficulty.
    /// Falls back to static weights when insufficient data is available
    /// (first 1-2 cells).
    ///
    /// 3-seed validation on competition sample: mean +56 buildings vs
    /// static (std ~90). 2/3 seeds favored dynamic. Hard cells (τ=0.75)
    /// consistently positive. Use --dynamic-budget=false to revert to
    /// the static allocator. See docs/dynamic_allocator_validation.md.
    #[arg(long, default_value = "true", action = clap::ArgAction::Set)]
    dynamic_budget: bool,

    /// Override the tiled-solver activation threshold. Default behavior
    /// (when --auto is set) is decided by auto_tune based on dataset
    /// density; without --auto the constant TILE_THRESHOLD (=5000) is
    /// used. Set this flag to:
    ///   0           — always use tiled (force-tiled even for small n)
    ///   usize::MAX  — never use tiled (force-monolithic for any n)
    ///   any other N — use tiled when n_buildings >= N
    /// Used for ablation experiments comparing monolithic vs tiled on
    /// the same dataset.
    #[arg(long)]
    tile_threshold: Option<usize>,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum PartitionStrategy {
    Grid,
    Adaptive,
}

// Borderline-aware exact rescue tuning.  Used by both the per-cell rescue
// inside `solve_tiled` and the post-loop final verification + audit pass
// in `main()`, so all callers see the same accuracy/cost tradeoff.
//   - RESCUE_SPU: sampled coverage density for the rescue's first pass.
//     0.5 = half the default 1.0 — fast enough to run per-round but
//     dense enough to flag borderline buildings reliably.
//   - RESCUE_BORDERLINE_RADIUS: how close to τ a building must be to
//     trigger an exact recheck.  0.10 covers the sampling-noise band
//     where the +51.5% under-count gap originates.
const RESCUE_SPU: f64 = 0.5;
const RESCUE_BORDERLINE_RADIUS: f64 = 0.10;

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
// Auto-tuning: select solver parameters based on dataset characteristics
// ---------------------------------------------------------------------------

/// Solver configuration, auto-selected or overridden by CLI flags.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct SolverConfig {
    /// Use tiled solver vs monolithic.
    pub use_tiling: bool,
    /// Target buildings per tile (only used when use_tiling=true).
    pub tile_target: usize,
    /// Candidate spacing.
    pub spacing: f64,
    /// GRASP budget per sub-problem in seconds (0 = fixed count mode).
    pub grasp_budget_secs: f64,
    /// Number of fixed GRASP starts (when grasp_budget_secs == 0).
    pub grasp_starts: usize,
    /// SA initial temperature.
    pub sa_temp: f64,
    /// LAHC buffer length (0 = use SA instead).
    pub lahc_length: usize,
    /// Levy scale fraction for SA moves.
    pub levy_scale: f64,
    /// Samples per unit for greedy/coverage.
    pub greedy_spu: f64,
}

/// Auto-select solver parameters based on dataset characteristics.
///
/// The returned config is a starting point; CLI flags can override individual
/// fields when the user explicitly sets them.
fn auto_tune(
    n_buildings: usize,
    bbox_area: f64,
    avg_perimeter: f64,
    tau_values: &[f64],
    k_values: &[usize],
    time_budget_secs: f64,
) -> SolverConfig {
    let density = n_buildings as f64 / bbox_area.max(1.0);
    let max_tau = tau_values.iter().copied().fold(0.0f64, f64::max);
    let max_k = k_values.iter().copied().max().unwrap_or(100);
    let min_k = k_values.iter().copied().min().unwrap_or(10);

    // ── Tiling threshold ─────────────────────────────────────────────────
    // Dense datasets benefit from tiling earlier (more occlusions = more
    // independent local problems). Sparse datasets can stay monolithic longer.
    let tile_threshold = if density > 0.01 {
        3000 // dense: tile earlier
    } else if density > 0.001 {
        5000 // moderate density
    } else {
        7000 // sparse: can handle more buildings monolithically
    };
    let use_tiling = n_buildings >= tile_threshold;

    // ── Tile size ────────────────────────────────────────────────────────
    // Denser datasets → smaller tiles (more occlusion, less cross-tile
    // dependence). Sparse → larger tiles (need more context).
    let tile_target = if density > 0.01 {
        200
    } else if density > 0.001 {
        300
    } else {
        700
    };

    // ── Spacing ──────────────────────────────────────────────────────────
    // Base spacing is 5.0; scale for large datasets to keep candidates
    // manageable. Also account for average building size.
    let base_spacing = (avg_perimeter / 8.0).max(3.0).min(10.0);
    let spacing = if n_buildings >= 5000 {
        let factor = (n_buildings as f64 / 500.0).sqrt();
        base_spacing * factor
    } else if n_buildings >= 2000 {
        let factor = (n_buildings as f64 / 800.0).sqrt();
        base_spacing * factor
    } else if n_buildings >= 800 {
        base_spacing * 1.3
    } else {
        base_spacing
    };

    // ── GRASP budget ─────────────────────────────────────────────────────
    // Time-limited GRASP when time budget is available.
    // Smaller k benefits more from GRASP (more value per start).
    let grasp_budget_secs = if time_budget_secs > 0.0 {
        if min_k <= 25 {
            // Small k: invest 20% of time budget (up to 60s) per sub-problem
            (time_budget_secs * 0.2 / (tau_values.len() * k_values.len()) as f64)
                .max(10.0).min(60.0)
        } else {
            // Large k: GRASP is less critical, just quick starts
            (time_budget_secs * 0.1 / (tau_values.len() * k_values.len()) as f64)
                .max(5.0).min(30.0)
        }
    } else {
        0.0 // use fixed count
    };

    let grasp_starts = if min_k <= 10 { 20 } else { 10 };

    // ── SA temperature ───────────────────────────────────────────────────
    // Higher tau → harder problem → higher temperature (wider exploration).
    // Dense datasets → higher temperature (more local optima).
    let sa_temp = if max_tau >= 0.6 {
        if density > 0.005 { 15.0 } else { 10.0 }
    } else {
        if density > 0.005 { 8.0 } else { 5.0 }
    };

    // ── LAHC vs SA ───────────────────────────────────────────────────────
    // LAHC is better for harder configurations (high tau, small k).
    // SA is better for easier ones where greedy already does well.
    let lahc_length = if max_tau >= 0.6 && max_k <= 50 {
        5000 // hard config: use LAHC
    } else {
        0 // easy config: use SA
    };

    // ── Levy scale ───────────────────────────────────────────────────────
    // Larger datasets benefit from more localized moves.
    let levy_scale = if n_buildings >= 5000 {
        0.05 // very local moves for large datasets
    } else if n_buildings >= 1000 {
        0.08
    } else {
        0.1
    };

    // ── Greedy SPU ───────────────────────────────────────────────────────
    // More samples = more accurate but slower. Scale down for large datasets.
    let greedy_spu = if n_buildings >= 5000 {
        2.0
    } else if n_buildings >= 2000 {
        2.5
    } else {
        3.0
    };

    let config = SolverConfig {
        use_tiling,
        tile_target,
        spacing,
        grasp_budget_secs,
        grasp_starts,
        sa_temp,
        lahc_length,
        levy_scale,
        greedy_spu,
    };

    info!("Auto-tuned config for n={}, density={:.6}, max_tau={}, max_k={}:",
        n_buildings, density, max_tau, max_k);
    info!("  tiling={} (threshold={}), tile_target={}", use_tiling, tile_threshold, tile_target);
    info!("  spacing={:.2}, grasp_budget={:.1}s, sa_temp={:.1}", spacing, grasp_budget_secs, sa_temp);
    info!("  lahc_length={}, levy_scale={:.3}, greedy_spu={:.1}", lahc_length, levy_scale, greedy_spu);

    config
}

// ---------------------------------------------------------------------------
// Tiled solver for large datasets
// ---------------------------------------------------------------------------

/// Default threshold for switching to tile-based solving (used when auto-tune
/// is not active or as a fallback).
const TILE_THRESHOLD: usize = 5000;

/// Solve all sub-problems using spatial tile partitioning.
///
/// For each (tau, k) pair:
/// 1. Allocate k proportionally across tiles
/// 2. Run greedy + optional SA per tile with the tile's local candidates/vis_table
/// 3. Merge all tile antennas, deduplicate, take top-k
/// 4. Compute global serviced buildings count
fn solve_tiled(
    buildings: &[Polygon],
    original_ids: &[String],
    global_rtree: &RTree<PolygonEnvelope>,
    tau_values: &[f64],
    k_values: &[usize],
    spacing: f64,
    greedy_spu: f64,
    _anneal: bool,
    _sa_temp: f64,
    _sa_iters: usize,
    _sa_cooling: f64,
    _levy_scale: f64,
    global_deadline: Option<Instant>,
    gpu: bool,
    timer: &mut PhaseTimer,
    viz_sender: &Option<VizSender>,
    bbox_diag: f64,
    tile_target_per_tile: usize,
    partition_strategy: PartitionStrategy,
    enable_phase4: bool,
    seed: Option<u64>,
    dynamic_budget: bool,
) -> (Vec<SubProblemResult>, Vec<(String, usize, usize, Duration, Duration)>) {
    // Per-building antenna search radius for the rescue: bbox_diag/4 is
    // the same window the final exact-verify uses (lossless within the
    // observed 0.05–0.6% filter loss range).  RESCUE_SPU and
    // RESCUE_BORDERLINE_RADIUS live at module scope.
    let rescue_max_range = (bbox_diag / 3.0).min(2000.0);

    let n = buildings.len();
    let _use_time_budget = global_deadline.is_some();

    // ── Build tiles ─────────────────────────────────────────────────────────
    timer.start("Build tiles");
    let tile_config = TileConfig {
        target_per_tile: tile_target_per_tile,
        ..TileConfig::default()
    };
    let tiles = match partition_strategy {
        PartitionStrategy::Adaptive => tiling::build_tiles_adaptive(buildings, &tile_config),
        PartitionStrategy::Grid => tiling::build_tiles(buildings, &tile_config),
    };
    let n_tiles = tiles.len();

    // Send tile layout to live-viz
    if let Some(viz) = viz_sender {
        let viz_tiles: Vec<crate::live_viz::VizTile> = tiles.iter().map(|t| {
            crate::live_viz::VizTile {
                id: t.id,
                bounds: [t.bounds.0, t.bounds.1, t.bounds.2, t.bounds.3],
                n_buildings: t.building_indices.len(),
                n_candidates: 0,
                k_budget: 0,
                score: 0,
            }
        }).collect();
        viz.force_send(crate::live_viz::VizSnapshot {
            tau: 0.0, k: 0,
            phase: crate::live_viz::VizPhase::SA,
            iteration: 0, temperature: 0.0,
            score: 0, best_score: 0, n_buildings: n,
            antennas: vec![], coverage: vec![],
            moves_total: 0, moves_accepted: 0,
            moves_by_type: [0; 4], accepted_by_type: [0; 4],
            elapsed_secs: 0.0, levy_scale: 0.0,
            tiles: Some(viz_tiles),
            last_move: None, newly_serviced: 0, time_budget: 0.0,
            recent_deltas: Vec::new(), antenna_uniqueness: Vec::new(),
            near_threshold_count: 0, stagnant_iters: 0,
        });
    }

    // ── Per-tile: generate candidates and precompute vis_table ─────────────
    timer.start("Per-tile precompute");

    // Adaptive spacing per tile: use the global base spacing (before auto-scaling).
    // Each tile has ~300 buildings, similar to a small dataset, so we can use
    // moderate spacing. Too dense = slow on-the-fly greedy; too sparse = poor solutions.
    let avg_per_tile = n as f64 / n_tiles.max(1) as f64;
    let tile_spacing = if avg_per_tile < 200.0 {
        5.0 // very small tiles
    } else if avg_per_tile < 500.0 {
        25.0 // denser candidates for better greedy menus
    } else {
        spacing // already auto-scaled for large n
    };

    info!("Per-tile candidate spacing: {:.2} (avg {:.0} bldgs/tile)", tile_spacing, avg_per_tile);

    #[allow(dead_code)]
    struct TileData {
        tile_id: usize,
        building_indices: Vec<usize>,
        /// Local building array (subset of global, re-indexed)
        local_buildings: Vec<Polygon>,
        /// Map from local building index → global building index
        local_to_global: Vec<usize>,
        candidates: Vec<Candidate>,
        vis_table: Option<Arc<VisibilityTable>>,
        local_rtree: RTree<PolygonEnvelope>,
        effective_spu: f64,
    }

    // Strong ILS ruin-and-recreate kick used by the per-cell SA loop when
    // the plateau threshold is hit. Randomly relocates ~25-35% of the
    // current antennas to other candidates within their own tile, then
    // recomputes local tile scores so the next SA round picks them up.
    fn apply_ils_kick(
        selected: &mut Vec<(Point, usize, usize)>,
        tile_scores: &mut Vec<usize>,
        tile_data: &[TileData],
        tau: f64,
        kicks_done: u32,
        base_seed: Option<u64>,
        sa_round: u32,
    ) {
        use rand::seq::SliceRandom;
        use rand::SeedableRng;
        use rand::Rng;

        let n_total = selected.len();
        if n_total < 2 { return; }

        let ruin_frac = 0.25 + 0.10 * kicks_done as f64;
        let n_ruin = ((n_total as f64 * ruin_frac).round() as usize).max(1).min(n_total);

        let kick_seed = base_seed.unwrap_or(0xC0FFEE)
            .wrapping_add((tau * 1_000_000.0) as u64)
            .wrapping_add(kicks_done as u64 * 0xDEADBEEF)
            .wrapping_add(sa_round as u64 * 0x1F00D);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(kick_seed);

        let mut indices: Vec<usize> = (0..n_total).collect();
        indices.shuffle(&mut rng);
        let to_ruin = &indices[..n_ruin];

        let mut touched: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut ruined = 0usize;
        for &si in to_ruin {
            let (cur_pos, ti, _) = selected[si];
            let cands = &tile_data[ti].candidates;
            if cands.is_empty() { continue; }
            for _ in 0..10 {
                let new_ci = rng.gen_range(0..cands.len());
                let new_pos = cands[new_ci].position;
                let dx = new_pos.x - cur_pos.x;
                let dy = new_pos.y - cur_pos.y;
                if dx * dx + dy * dy > 25.0 {
                    selected[si] = (new_pos, ti, si);
                    touched.insert(ti);
                    ruined += 1;
                    break;
                }
            }
        }

        for &ti in &touched {
            let tile_ants: Vec<Point> = selected.iter()
                .filter(|&&(_, t, _)| t == ti)
                .map(|&(p, _, _)| p)
                .collect();
            let local_serviced = compute_serviced_buildings(
                &tile_ants, tau, &tile_data[ti].local_buildings,
                &tile_data[ti].local_rtree, tile_data[ti].effective_spu,
            );
            tile_scores[ti] = local_serviced.len();
        }

        info!(
            "  ILS kick #{} τ={tau}: ruined {}/{} antennas (~{:.0}%) across {} tiles",
            kicks_done + 1, ruined, n_total,
            100.0 * ruined as f64 / n_total as f64, touched.len(),
        );
    }

    // Build all tiles in PARALLEL — each tile is independent (own buildings,
    // R-tree, candidates, vis_table). With 16 cores and 333 tiles this turns
    // a multi-hour sequential precompute into minutes.
    //
    // Adaptive SPU: fewer samples for larger datasets to keep precompute fast.
    // SA/greedy only need relative ranking, not fine-grained accuracy.
    let precompute_spu = if n >= 500_000 {
        0.2  // ultra-aggressive for 500K+ — keeps precompute under ~15s
    } else if n >= 100_000 {
        0.25  // 100K–500K: aggressive to fit precompute in budget
    } else if n >= 50_000 {
        (greedy_spu * 0.25).max(0.5)
    } else if n >= 20_000 {
        (greedy_spu * 0.33).max(0.5)
    } else {
        (greedy_spu * 0.5).max(0.75)
    };
    let max_cands_per_tile = if n >= 500_000 {
        200  // ultra-aggressive for 500K+ — 200 candidates × 300 buildings
             // × ~4 samples (SPU=0.2) = 240K vis checks/tile, ~50ms/tile
    } else if n >= 100_000 {
        300  // 100K–500K: aggressive to fit precompute in budget
    } else if n >= 50_000 {
        800
    } else {
        1500
    };

    info!("Tile precompute SPU: {:.2}, max candidates/tile: {}", precompute_spu, max_cands_per_tile);

    let deadline_exceeded = global_deadline.map(|dl| Instant::now() >= dl).unwrap_or(false);

    // For very large datasets, skip the precompute entirely — the greedy +
    // SA both fall back to dense is_visible() evaluation which is too slow
    // at 4000+ candidates per tile.  Instead, we'll use even more aggressive
    // precompute settings (fewer candidates, lower SPU) so the vis_table
    // builds in seconds instead of minutes.  See the SPU / max_cands overrides
    // below for n >= 500K.
    let skip_precompute_large = false; // kept for future on-the-fly GPU path

    // Phase A: Build local buildings, R-tree, candidates for each tile (CPU parallel).
    // This is fast geometry work — always runs on CPU with Rayon.
    struct TilePrep {
        tile_id: usize,
        building_indices: Vec<usize>,
        local_buildings: Vec<Polygon>,
        local_to_global: Vec<usize>,
        candidates: Vec<Candidate>,
        local_rtree: RTree<PolygonEnvelope>,
    }

    let tile_preps: Vec<TilePrep> = tiles.par_iter().map(|tile| {
        let mut local_buildings: Vec<Polygon> = Vec::with_capacity(tile.building_indices.len());
        let mut local_to_global: Vec<usize> = Vec::with_capacity(tile.building_indices.len());

        for (local_id, &gid) in tile.building_indices.iter().enumerate() {
            local_to_global.push(gid);
            let mut b = buildings[gid].clone();
            b.id = local_id;
            local_buildings.push(b);
        }

        let local_envelopes: Vec<PolygonEnvelope> = local_buildings
            .iter()
            .map(|b| PolygonEnvelope::from_polygon(b))
            .collect();
        let local_rtree = RTree::bulk_load(local_envelopes);

        let mut candidates = generate_candidates(&local_buildings, tile_spacing, &local_rtree);
        if candidates.len() > max_cands_per_tile {
            let step = (candidates.len() as f64 / max_cands_per_tile as f64).ceil() as usize;
            candidates = candidates.into_iter().step_by(step).collect();
        }

        TilePrep {
            tile_id: tile.id,
            building_indices: tile.building_indices.clone(),
            local_buildings,
            local_to_global,
            candidates,
            local_rtree,
        }
    }).collect();

    // Sort tiles by precompute cost (candidates × buildings), largest first.
    // This ensures Rayon's work-stealing starts the most expensive tiles early,
    // avoiding a "long tail" where small tiles finish but one large tile blocks.
    let mut tile_preps: Vec<TilePrep> = tile_preps;
    tile_preps.sort_by(|a, b| {
        let cost_a = a.candidates.len() * a.local_buildings.len();
        let cost_b = b.candidates.len() * b.local_buildings.len();
        cost_b.cmp(&cost_a) // descending
    });

    // Phase B: Build vis_tables — GPU sequential or CPU parallel.
    //
    // GPU path: initialize CUDA once, process tiles sequentially through the GPU.
    // Each tile is ~300 buildings / ~800 candidates, so GPU kernel is very fast.
    // CPU path: Rayon parallel across all tiles (existing behavior).
    #[cfg(feature = "cuda")]
    let gpu_engine: Option<gpu_precompute::GpuVisibilityEngine> = if gpu {
        match gpu_precompute::GpuVisibilityEngine::new() {
            Ok(engine) => {
                info!("GPU visibility engine initialized for tiled precompute");
                Some(engine)
            }
            Err(e) => {
                log::warn!("GPU engine init failed: {}. Falling back to CPU.", e);
                None
            }
        }
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_engine: Option<()> = {
        if gpu {
            log::warn!("--gpu requires `cuda` feature: cargo build --release --features cuda");
        }
        None
    };

    let tile_data: Vec<TileData> = if gpu_engine.is_some() {
        // GPU path: process tiles sequentially through the GPU engine.
        // The GPU can only run one kernel at a time, so sequential is correct.
        // Each tile uploads its own data, launches the kernel, downloads results.
        info!("GPU tiled precompute: processing {} tiles sequentially through GPU", tile_preps.len());
        let gpu_start = Instant::now();
        #[allow(unused_mut)]
        let mut gpu_ok = 0usize;
        #[allow(unused_mut)]
        let mut gpu_fail = 0usize;

        let result: Vec<TileData> = tile_preps.into_iter().enumerate().map(|(ti, prep)| {
            let skip_precompute = deadline_exceeded || global_deadline.map(|dl| {
                Instant::now() >= dl
            }).unwrap_or(false);

            let tile_vis_table: Option<Arc<VisibilityTable>> = if !prep.candidates.is_empty() && !skip_precompute && !skip_precompute_large {
                // Per-tile range limit: half the tile's building diagonal
                let tile_range = {
                    let mut mn_x = f64::MAX; let mut mn_y = f64::MAX;
                    let mut mx_x = f64::MIN; let mut mx_y = f64::MIN;
                    for b in &prep.local_buildings {
                        for v in &b.vertices {
                            mn_x = mn_x.min(v.x); mn_y = mn_y.min(v.y);
                            mx_x = mx_x.max(v.x); mx_y = mx_y.max(v.y);
                        }
                    }
                    let diag = ((mx_x - mn_x).powi(2) + (mx_y - mn_y).powi(2)).sqrt();
                    Some(diag / 2.0)
                };
                let sampled_for_table: Vec<SampledBuilding> = prep.local_buildings
                    .iter()
                    .map(|b| SampledBuilding::from_polygon(b, precompute_spu))
                    .collect();

                // Try GPU first, fall back to CPU on failure
                #[cfg(feature = "cuda")]
                let vis_result = if let Some(ref engine) = gpu_engine {
                    match engine.build_vis_table(
                        &prep.candidates, &prep.local_buildings, &sampled_for_table, None, precompute_spu,
                    ) {
                        Ok(vt) => {
                            gpu_ok += 1;
                            Some(Arc::new(vt))
                        }
                        Err(e) => {
                            if gpu_fail == 0 {
                                log::warn!("GPU tile {} precompute failed: {}. Using CPU fallback.", ti, e);
                            }
                            gpu_fail += 1;
                            Some(Arc::new(VisibilityTable::build(
                                &prep.candidates, &prep.local_buildings, &sampled_for_table,
                                &prep.local_rtree, tile_range, precompute_spu,
                            )))
                        }
                    }
                } else {
                    Some(Arc::new(VisibilityTable::build(
                        &prep.candidates, &prep.local_buildings, &sampled_for_table,
                        &prep.local_rtree, tile_range, precompute_spu,
                    )))
                };
                #[cfg(not(feature = "cuda"))]
                let vis_result = Some(Arc::new(VisibilityTable::build(
                    &prep.candidates, &prep.local_buildings, &sampled_for_table,
                    &prep.local_rtree, tile_range, precompute_spu,
                )));
                vis_result
            } else {
                None
            };

            if (ti + 1) % 50 == 0 || ti + 1 == n_tiles {
                info!("  GPU tiled precompute: {}/{} tiles done ({:.1}s)",
                    ti + 1, n_tiles, gpu_start.elapsed().as_secs_f64());
            }

            let effective_spu = tile_vis_table.as_ref().map(|vt| vt.spu).unwrap_or(greedy_spu);
            TileData {
                tile_id: prep.tile_id,
                building_indices: prep.building_indices,
                local_buildings: prep.local_buildings,
                local_to_global: prep.local_to_global,
                candidates: prep.candidates,
                vis_table: tile_vis_table,
                local_rtree: prep.local_rtree,
                effective_spu,
            }
        }).collect();

        info!("GPU tiled precompute complete: {} tiles in {:.1}s (GPU: {} ok, {} fallback)",
            result.len(), gpu_start.elapsed().as_secs_f64(), gpu_ok, gpu_fail);
        result
    } else {
        // CPU path: Rayon parallel across all tiles (existing behavior).
        tile_preps.into_par_iter().map(|prep| {
            let skip_precompute = deadline_exceeded || global_deadline.map(|dl| {
                Instant::now() >= dl
            }).unwrap_or(false);

            let tile_vis_table: Option<Arc<VisibilityTable>> = if !prep.candidates.is_empty() && !skip_precompute && !skip_precompute_large {
                // Per-tile range limit: half the tile's building diagonal
                let tile_range = {
                    let mut mn_x = f64::MAX; let mut mn_y = f64::MAX;
                    let mut mx_x = f64::MIN; let mut mx_y = f64::MIN;
                    for b in &prep.local_buildings {
                        for v in &b.vertices {
                            mn_x = mn_x.min(v.x); mn_y = mn_y.min(v.y);
                            mx_x = mx_x.max(v.x); mx_y = mx_y.max(v.y);
                        }
                    }
                    let diag = ((mx_x - mn_x).powi(2) + (mx_y - mn_y).powi(2)).sqrt();
                    Some(diag / 2.0)
                };
                let sampled_for_table: Vec<SampledBuilding> = prep.local_buildings
                    .iter()
                    .map(|b| SampledBuilding::from_polygon(b, precompute_spu))
                    .collect();
                Some(Arc::new(VisibilityTable::build(
                    &prep.candidates, &prep.local_buildings, &sampled_for_table,
                    &prep.local_rtree, tile_range, precompute_spu,
                )))
            } else {
                None
            };
            let effective_spu = tile_vis_table.as_ref().map(|vt| vt.spu).unwrap_or(greedy_spu);

            TileData {
                tile_id: prep.tile_id,
                building_indices: prep.building_indices,
                local_buildings: prep.local_buildings,
                local_to_global: prep.local_to_global,
                candidates: prep.candidates,
                vis_table: tile_vis_table,
                local_rtree: prep.local_rtree,
                effective_spu,
            }
        }).collect()
    };

    // Re-sort tile_data back to original tile_id order so that
    // tile_data[ti] corresponds to tiles[ti].
    let mut tile_data = tile_data;
    tile_data.sort_by_key(|td| td.tile_id);

    info!(
        "All {} tiles prepared, total candidates: {}",
        tile_data.len(),
        tile_data.iter().map(|td| td.candidates.len()).sum::<usize>(),
    );

    // ── Solve per tile for each (tau, k) ─────────────────────────────────────
    let k_count = k_values.len();
    let total_sub = tau_values.len() * k_count;
    let mut results: Vec<SubProblemResult> = Vec::with_capacity(total_sub);
    let mut phase_scores: Vec<(String, usize, usize, Duration, Duration)> =
        Vec::with_capacity(total_sub);

    // Pre-compute tile adjacency and per-tile neighbor building lists.
    // These are purely geometric and don't depend on tau or k, so we
    // compute them once and reuse across all sub-problems.
    let (_cached_adjacency, cached_neighbor_blds, cached_vis_range) = if n_tiles > 1 {
        let tile_w = tiles[0].bounds.2 - tiles[0].bounds.0;
        let tile_h = tiles[0].bounds.3 - tiles[0].bounds.1;
        let edge_tol = tile_w.max(tile_h) * 0.01;
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n_tiles];
        for i in 0..n_tiles {
            for j in (i+1)..n_tiles {
                let (ai0, ai1, ai2, ai3) = tiles[i].bounds;
                let (aj0, aj1, aj2, aj3) = tiles[j].bounds;
                let shares_x = (ai2 - aj0).abs() < edge_tol || (aj2 - ai0).abs() < edge_tol;
                let shares_y = (ai3 - aj1).abs() < edge_tol || (aj3 - ai1).abs() < edge_tol;
                let overlaps_y = ai1 < aj3 + edge_tol && aj1 < ai3 + edge_tol;
                let overlaps_x = ai0 < aj2 + edge_tol && aj0 < ai2 + edge_tol;
                if (shares_x && overlaps_y) || (shares_y && overlaps_x) {
                    adjacency[i].push(j);
                    adjacency[j].push(i);
                }
            }
        }

        let vis_range = tile_w.max(tile_h) * 0.5;
        let border_dist = tile_w.max(tile_h) * 0.2;

        // Per-tile neighbor building centroids (buildings in adjacent tiles near this tile's border)
        let neighbor_blds: Vec<Vec<(f64, f64)>> = (0..n_tiles).map(|ti| {
            if adjacency[ti].is_empty() { return Vec::new(); }
            let tb = tiles[ti].bounds;
            let mut nblds: Vec<(f64, f64)> = Vec::new();
            for &nti in &adjacency[ti] {
                for &bid in &tiles[nti].building_indices {
                    let bld = &buildings[bid];
                    let nv = bld.vertices.len() as f64;
                    let cx = bld.vertices.iter().map(|v| v.x).sum::<f64>() / nv;
                    let cy = bld.vertices.iter().map(|v| v.y).sum::<f64>() / nv;
                    let near_edge = (cx - tb.0).abs() < border_dist
                                 || (cx - tb.2).abs() < border_dist
                                 || (cy - tb.1).abs() < border_dist
                                 || (cy - tb.3).abs() < border_dist;
                    if near_edge { nblds.push((cx, cy)); }
                }
            }
            nblds
        }).collect();

        (adjacency, neighbor_blds, vis_range)
    } else {
        (Vec::new(), Vec::new(), 0.0)
    };

    // Dynamic budget allocator: tracks per-cell observed SA gain rate
    // (buildings gained / second elapsed, measured after greedy). Populated
    // as each cell finishes. Used by cell_weight() when --dynamic-budget is
    // enabled. Indexed by flat_idx = tau_idx * k_values.len() + k_idx.
    let n_subproblems = tau_values.len() * k_values.len();
    let mut observed_gain_rate: Vec<Option<f64>> = vec![None; n_subproblems];

    for (_tau_idx, &tau) in tau_values.iter().enumerate() {
        // Check deadline
        if let Some(dl) = global_deadline {
            if Instant::now() >= dl {
                info!("  Deadline reached before tiled solve for τ={}", tau);
                break;
            }
        }

        // ── Shared greedy menus per tau ─────────────────────────────────
        // Compute greedy menus ONCE per tau using the max k value's depth.
        // Since greedy is incremental, the first N antennas of a depth-M
        // menu are the same as a depth-N menu (N < M). This saves 2/3 of
        // the greedy time (3 k values share one computation).
        let max_k = *k_values.iter().max().unwrap();
        let mut max_k_per_tile = (3 * max_k / n_tiles + 3).max(3).min(80).min(max_k);
        // For easy thresholds (τ≤0.3), each antenna covers many buildings
        // so fewer greedy rounds suffice. Scale down by 75%.
        if tau <= 0.3 + 1e-9 {
            max_k_per_tile = (max_k_per_tile as f64 * 0.75).ceil() as usize;
            max_k_per_tile = max_k_per_tile.max(3);
        }

        info!(
            "  Shared greedy τ={tau}: {} tiles, max_k_per_tile={} (menu budget for all k values)",
            n_tiles, max_k_per_tile,
        );

        // Phase 1: Parallel greedy — collect per-tile menus (ONCE per tau).
        // Each menu: Vec<(antenna_position, marginal_gain)> in placement order.
        #[allow(dead_code)]
        struct TileMenu {
            antennas: Vec<Point>,
            /// marginal_gains[i] = buildings newly serviced by antenna i
            marginal_gains: Vec<usize>,
            /// solution with all k_per_tile antennas (for SA refinement later)
            full_solution: Option<optimizer::Solution>,
        }

        let tile_menus: Vec<TileMenu> = tile_data.par_iter().enumerate()
            .map(|(_ti, td)| {
                if td.candidates.is_empty() {
                    return TileMenu {
                        antennas: Vec::new(),
                        marginal_gains: Vec::new(),
                        full_solution: None,
                    };
                }

                // Check deadline
                if let Some(dl) = global_deadline {
                    if Instant::now() >= dl {
                        return TileMenu {
                            antennas: Vec::new(),
                            marginal_gains: Vec::new(),
                            full_solution: None,
                        };
                    }
                }

                // Request snapshots at every step for marginal gain tracking
                let snapshot_ks: Vec<usize> = (1..=max_k_per_tile).collect();
                let tile_solutions = greedy_placement_with_snapshots_spu(
                    max_k_per_tile,
                    tau,
                    &td.local_buildings,
                    &td.candidates,
                    &td.local_rtree,
                    &snapshot_ks,
                    td.effective_spu,
                    td.vis_table.as_deref(),
                    global_deadline,
                );

                if tile_solutions.is_empty() {
                    return TileMenu {
                        antennas: Vec::new(),
                        marginal_gains: Vec::new(),
                        full_solution: None,
                    };
                }

                let full_solution = tile_solutions.last().unwrap().clone();
                let antennas = full_solution.antennas.clone();

                let mut marginal_gains: Vec<usize> = Vec::with_capacity(antennas.len());
                let mut prev_score = 0usize;
                for i in 0..antennas.len() {
                    let score = if i < tile_solutions.len() {
                        tile_solutions[i].service_score
                    } else {
                        full_solution.service_score
                    };
                    let gain = score.saturating_sub(prev_score);
                    marginal_gains.push(gain);
                    prev_score = score;
                }

                TileMenu {
                    antennas,
                    marginal_gains,
                    full_solution: Some(full_solution),
                }
            }).collect();

        // Phase 1b: Cross-tile bonus estimation (computed once per tau).
        let cross_tile_bonus: Vec<Vec<usize>> = if n_tiles > 1 {
            let vr2 = cached_vis_range * cached_vis_range;

            tile_menus.iter().enumerate().map(|(ti, menu)| {
                if menu.antennas.is_empty() || cached_neighbor_blds[ti].is_empty() {
                    return vec![0; menu.antennas.len() + 1];
                }
                let neighbor_blds = &cached_neighbor_blds[ti];

                let mut bonus = Vec::with_capacity(menu.antennas.len() + 1);
                bonus.push(0);
                for n_ant in 1..=menu.antennas.len() {
                    let count = neighbor_blds.iter().filter(|&&(cx, cy)| {
                        menu.antennas[..n_ant].iter().any(|ant| {
                            let dx = ant.x - cx;
                            let dy = ant.y - cy;
                            dx * dx + dy * dy < vr2
                        })
                    }).count();
                    bonus.push(count / 10);
                }
                bonus
            }).collect()
        } else {
            tile_menus.iter().map(|m| vec![0; m.antennas.len() + 1]).collect()
        };

        let total_cross_bonus: usize = cross_tile_bonus.iter()
            .map(|b| b.last().copied().unwrap_or(0))
            .sum();
        if total_cross_bonus > 0 {
            info!("  Cross-tile bonus estimate: ~{} extra buildings from boundary antennas", total_cross_bonus);
        }

        // Build cumulative score arrays per tile (own + cross-tile bonus).
        // Shared across all k values for this tau.
        let tile_cum_scores: Vec<Vec<usize>> = tile_menus.iter().enumerate().map(|(ti, menu)| {
            let mut cum = Vec::with_capacity(menu.antennas.len() + 1);
            cum.push(0);
            let mut total = 0usize;
            for (i, &g) in menu.marginal_gains.iter().enumerate() {
                total += g;
                let bonus = cross_tile_bonus[ti].get(i + 1).copied().unwrap_or(0);
                cum.push(total + bonus);
            }
            cum
        }).collect();

        for (_ki, &k) in k_values.iter().enumerate() {
            if let Some(dl) = global_deadline {
                if Instant::now() >= dl {
                    info!("  Deadline reached before tiled solve for τ={} k={}", tau, k);
                    break;
                }
            }

            timer.start(format!("Tiled solve τ={tau} k={k}"));
            let solve_start = Instant::now();

            info!(
                "  Tiled solve τ={tau} k={k}: {} tiles (using shared greedy menus)",
                n_tiles,
            );

            // Phase 2: DP-based optimal allocation across tiles.
            // Greedy menus, cross-tile bonuses, and cumulative scores
            // are shared across all k values for this tau (computed above).

            // DP allocation
            // dp[j] = max total buildings serviced with j antennas across tiles
            // choice[tile][j] = how many antennas allocated to this tile for dp[j]
            let mut dp = vec![0usize; k + 1];
            let mut dp_alloc: Vec<Vec<usize>> = Vec::with_capacity(n_tiles);

            for (ti, cum) in tile_cum_scores.iter().enumerate() {
                let max_for_tile = cum.len() - 1; // max antennas this tile can accept
                let mut new_dp = vec![0usize; k + 1];
                let mut choices = vec![0usize; k + 1];

                for j in 0..=k {
                    // Default: give 0 antennas to this tile, keep dp[j]
                    new_dp[j] = dp[j];
                    choices[j] = 0;

                    // Try giving n antennas to this tile
                    for n in 1..=max_for_tile.min(j) {
                        let value = dp[j - n] + cum[n];
                        if value > new_dp[j] {
                            new_dp[j] = value;
                            choices[j] = n;
                        }
                    }
                }

                dp = new_dp;
                dp_alloc.push(choices);

                // Log progress for large tile counts
                if (ti + 1) % 100 == 0 || ti + 1 == n_tiles {
                    info!("  DP allocation: processed {}/{} tiles, best score with k={}: {}",
                        ti + 1, n_tiles, k, dp[k]);
                }
            }

            // Backtrack to find per-tile allocations
            let mut tile_allocations = vec![0usize; n_tiles];
            let mut remaining = k;
            for ti in (0..n_tiles).rev() {
                let alloc = dp_alloc[ti][remaining];
                tile_allocations[ti] = alloc;
                remaining -= alloc;
            }

            // Build selected antennas from allocations
            let mut selected: Vec<(Point, usize, usize)> = Vec::with_capacity(k);
            for (ti, &n_alloc) in tile_allocations.iter().enumerate() {
                for ai in 0..n_alloc {
                    if ai < tile_menus[ti].antennas.len() {
                        selected.push((tile_menus[ti].antennas[ai], ti, ai));
                    }
                }
            }

            // Dedup: remove near-duplicate antennas from adjacent tiles
            let dedup_dist_sq = 1.0f64;
            let mut deduped_selected: Vec<(Point, usize, usize)> = Vec::with_capacity(k);
            let mut deduped_positions: Vec<Point> = Vec::with_capacity(k);
            for &(ant, ti, ai) in &selected {
                let is_dup = deduped_positions.iter().any(|&existing| {
                    let dx = ant.x - existing.x;
                    let dy = ant.y - existing.y;
                    dx * dx + dy * dy < dedup_dist_sq
                });
                if !is_dup {
                    deduped_selected.push((ant, ti, ai));
                    deduped_positions.push(ant);
                }
            }
            let selected = deduped_selected;
            let final_antennas: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();

            // Log allocation statistics
            let tiles_used = tile_allocations.clone();
            let tiles_with_antennas = tiles_used.iter().filter(|&&c| c > 0).count();
            let max_per_tile = tiles_used.iter().copied().max().unwrap_or(0);
            let dp_score = dp[k];
            info!(
                "  DP allocation: k={} antennas across {}/{} tiles (max {}/tile), predicted score={}",
                final_antennas.len(), tiles_with_antennas, n_tiles, max_per_tile, dp_score,
            );

            // Phase 3: Iterative per-tile SA refinement until deadline.
            // Each round identifies imperfect tiles (those with antennas but
            // below 100% coverage), runs SA on them in parallel, and updates
            // the global solution. Each sub-problem gets a fair share of the
            // remaining time budget. Continues until time runs out, no tiles
            // improve, or all tiles are perfect.

            // Make selected mutable so we can update it across SA rounds.
            let mut selected = selected;

            // Track the best (antennas, score) seen across all SA rounds, where
            // "score" is the borderline-aware exact-rescued count on the GLOBAL
            // building set.  At the end, if any earlier round produced a better
            // result than what Phase 4 ends up with, we fall back to it.
            // This closes the "transient peak" gap where SA's per-tile sampled
            // best walks past a global exact peak before the post-hoc rescue
            // sees it.
            let mut best_round_score: usize = 0;
            let mut best_round_antennas: Vec<Point> = Vec::new();
            let mut best_round_serviced: Vec<usize> = Vec::new();

            // Track per-tile scores for identifying imperfect tiles.
            // Initialize from the greedy/DP results.
            // Skip tiles with 0 allocation — they have no antennas so score is 0.
            let mut tile_scores: Vec<usize> = (0..n_tiles).map(|ti| {
                if tile_allocations[ti] == 0 {
                    return 0;
                }
                let tile_ants: Vec<Point> = selected.iter()
                    .filter(|&&(_, t, _)| t == ti)
                    .map(|&(p, _, _)| p)
                    .collect();
                if tile_ants.is_empty() {
                    return 0;
                }
                let local_serviced = compute_serviced_buildings(
                    &tile_ants, tau, &tile_data[ti].local_buildings,
                    &tile_data[ti].local_rtree, tile_data[ti].effective_spu,
                );
                local_serviced.len()
            }).collect();

            // Post-greedy/DP rescue: compute global borderline-aware score
            // and seed the best-round tracker.
            //
            // For very large N (500K+), the rescue on all buildings is
            // prohibitively slow (~7 min per call at 1.3M due to deep R-tree
            // queries).  Skip it and use the per-tile score sum instead.
            // The SA will track best_round via tile_scores; the final pass
            // in main() does a proper rescue on the submission.
            let greedy_initial: usize;
            let mut round_progression: Vec<(usize, f64)> = Vec::new();
            // Skip the expensive global rescue during SA rounds for datasets
            // with 5K+ buildings. Each rescue call on 12K buildings costs ~90s,
            // which is catastrophic for a 300s budget. Instead, track progress
            // via per-tile score sums — the final pass in main() does a proper
            // rescue on the submission.
            let skip_per_round_rescue = n >= 5_000;
            if skip_per_round_rescue {
                let tile_score_sum: usize = tile_scores.iter().sum();
                greedy_initial = tile_score_sum;
                let antennas_pts: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();
                best_round_score = tile_score_sum;
                best_round_antennas = antennas_pts;
                best_round_serviced = Vec::new(); // will be recomputed by final pass
                round_progression.push((tile_score_sum, solve_start.elapsed().as_secs_f64()));
            } else {
                let antennas_pts: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();
                let (rescued_score, rescued_serviced) = rescue_with_borderline_exact(
                    &antennas_pts, tau, buildings, global_rtree,
                    RESCUE_SPU, RESCUE_BORDERLINE_RADIUS, Some(rescue_max_range),
                );
                greedy_initial = rescued_score;
                round_progression.push((rescued_score, solve_start.elapsed().as_secs_f64()));
                if rescued_score > best_round_score {
                    best_round_score = rescued_score;
                    best_round_antennas = antennas_pts.clone();
                    best_round_serviced = rescued_serviced.clone();
                }
                if let Some(viz) = viz_sender {
                    viz.force_send(crate::live_viz::VizSnapshot::minimal(
                        tau, k, crate::live_viz::VizPhase::Greedy, 0,
                        rescued_score, n,
                        antennas_pts.iter().map(|p| [p.x, p.y]).collect(),
                        &rescued_serviced,
                        solve_start.elapsed().as_secs_f64(),
                    ));
                }
            }

            let mut sa_round = 0u32;
            // Consecutive rounds where the rescued score did NOT improve.
            // After PLATEAU_THRESHOLD non-improving rounds, break out of the
            // SA refinement loop early — the freed time goes to later cells
            // via the `sub_deadline` recomputation at the start of each cell.
            // Hard cells (τ≥0.6) benefit from more rounds since they have more
            // room to improve and SA often takes longer to escape local optima.
            // Easy cells (τ≤0.3) saturate quickly; fast exit frees time for later cells.
            let plateau_threshold: u32 = if tau >= 0.6 { 5 }
                else if tau <= 0.3 { 2 }
                else { 3 };
            let mut consecutive_no_improvement = 0u32;

            // Strong ILS ruin-and-recreate: when the SA loop hits the plateau
            // threshold, instead of exiting, randomly relocate ~20-30% of
            // antennas to other candidates within their tile and restart SA.
            // Different from per-tile LNS (2-6 antennas, local) — this is a
            // global, basin-leaving kick. Limited to MAX_ILS_KICKS attempts
            // per cell to bound wallclock.
            let mut ils_kicks_done: u32 = 0;
            // Single-seed validation finding (seed=42, sample dataset, 1800s):
            //   τ=0.25 cells: kicks didn't fire (saturation); dynamic-allocator
            //                 variance dominated (Δ −49)
            //   τ=0.5 cells:  kicks fired and HELPED (Δ +59 over baseline)
            //   τ=0.75 cells: kicks fired and HURT (Δ −62 over baseline)
            // τ=0.75's 75% perimeter threshold is so strict that 25% global
            // ruin breaks more working antenna configurations than it
            // unlocks new basins. τ=0.5's moderate threshold rewards basin
            // exploration. So gate kicks to τ near 0.5.
            let max_ils_kicks: u32 = if (0.4..=0.6).contains(&tau) { 1 } else { 0 };

            // Submodular-greedy upper bound on OPT for this cell.
            //   OPT ≤ greedy × e / (e - 1) ≈ greedy × 1.582
            // (Nemhauser-Wolsey-Fisher bound for monotone submodular
            // maximization with cardinality constraint.)
            //
            // CRITICAL: only valid on the non-tiled / non-skip-rescue path
            // where `greedy_initial` is the TRUE global greedy score.
            // On the tiled path with skip_per_round_rescue=true (all
            // competition-scale paths), `greedy_initial` is
            // `sum(per-tile tile_score_sum)` which is a LOWER bound on
            // the global greedy (misses cross-tile coverage). Using that
            // as the bound input makes UB too tight and causes premature
            // SA termination. Disable early-exit on that path.
            let ub_valid = !skip_per_round_rescue;
            let submodular_ub: usize = {
                let theoretical = (greedy_initial as f64 * 1.582).ceil() as usize;
                theoretical.min(n)
            };
            let converged_threshold_score: usize =
                (submodular_ub as f64 * 0.97).ceil() as usize;
            if ub_valid {
                info!(
                    "  Upper bound τ={tau} k={k}: greedy={} → UB={} (97% cap={})",
                    greedy_initial, submodular_ub, converged_threshold_score,
                );
            }
            if let Some(dl) = global_deadline {
                // τ-weighted time allocation. WS2 observability showed SA
                // contribution scales dramatically with τ (~0.4% gain at
                // τ=0.25, ~12% at τ=0.5, ~92% at τ=0.75), so the harder
                // cells deserve a larger share of the remaining budget.
                fn cell_weight(tau: f64, k: usize, k_values: &[usize]) -> f64 {
                    let tau_w = if tau <= 0.3 { 0.5 }
                        else if tau <= 0.6 { 1.5 }
                        else { 1.0 };
                    // k-proportional scaling: (k / min_k)^0.75 so higher k
                    // gets more SA time (more antennas to optimize). k=50 cells
                    // saturate quickly, so starving them is cheap.
                    let min_k = k_values.iter().copied().min().unwrap_or(50) as f64;
                    let k_factor = (k as f64 / min_k).powf(1.0);
                    tau_w * k_factor
                }
                // Dynamic weight: for cells with observed gain-rate data,
                // use (observed bldg/s) directly as the weight. For
                // unmeasured cells, use nearest-neighbor-by-archetype
                // estimate (same tau OR same k among completed cells) as a
                // velocity prior. If no data yet, fall back to static.
                // This correctly models "give the cell more time if it's
                // actually making faster SA progress" rather than relying
                // on static assumptions.
                fn effective_weight(
                    tau: f64, k: usize,
                    cell_idx: usize,
                    observed: &[Option<f64>],
                    tau_values: &[f64],
                    k_values: &[usize],
                    dynamic: bool,
                ) -> f64 {
                    let static_w = cell_weight(tau, k, k_values);
                    if !dynamic {
                        return static_w;
                    }
                    // Use own observed velocity if this cell has run
                    // (shouldn't happen on the allocator path, but safe).
                    if let Some(v) = observed[cell_idx] {
                        return v;
                    }
                    // Gather observed velocities from "similar" completed
                    // cells (same tau or same k). If we have any, use the
                    // mean as this cell's predicted velocity. This lets
                    // the allocator learn cell-archetype-specific rates.
                    let mut neighbor_vs: Vec<f64> = Vec::new();
                    for (i, v) in observed.iter().enumerate() {
                        if let Some(v) = v {
                            let ot = tau_values[i / k_values.len()];
                            let ok = k_values[i % k_values.len()];
                            if (ot - tau).abs() < 0.01 || ok == k {
                                neighbor_vs.push(*v);
                            }
                        }
                    }
                    if !neighbor_vs.is_empty() {
                        let avg_v = neighbor_vs.iter().sum::<f64>()
                            / neighbor_vs.len() as f64;
                        // Floor at 0.1 to avoid dead cells getting zero share.
                        return avg_v.max(0.1);
                    }
                    // No data from same tau or same k — use the global
                    // observed mean, scaled by the static weight ratio.
                    // (This preserves the shape of the static allocation
                    // until we have enough data.)
                    let all_obs: Vec<f64> = observed.iter()
                        .filter_map(|o| *o)
                        .collect();
                    if all_obs.is_empty() {
                        return static_w;
                    }
                    let mean_obs = all_obs.iter().sum::<f64>() / all_obs.len() as f64;
                    // Scale by ratio of this static weight vs average
                    // static weight over completed cells.
                    let mean_completed_static = observed.iter().enumerate()
                        .filter_map(|(i, o)| o.map(|_| {
                            let t = tau_values[i / k_values.len()];
                            let k = k_values[i % k_values.len()];
                            cell_weight(t, k, k_values)
                        }))
                        .sum::<f64>() / all_obs.len().max(1) as f64;
                    if mean_completed_static < 1e-9 {
                        return static_w;
                    }
                    mean_obs * static_w / mean_completed_static
                }
                let total_subproblems = tau_values.len() * k_values.len();
                let current_idx = _tau_idx * k_values.len() + _ki;
                let remaining_count = total_subproblems.saturating_sub(current_idx);
                let my_weight = effective_weight(
                    tau, k, current_idx, &observed_gain_rate,
                    tau_values, k_values, dynamic_budget,
                );
                // Sum of weights of all cells from this one to the end
                // (including this one). Used to compute the τ/k-weighted share.
                let remaining_weight: f64 = (current_idx..total_subproblems)
                    .map(|idx| {
                        let ti = idx / k_values.len();
                        let ki = idx % k_values.len();
                        effective_weight(
                            tau_values[ti], k_values[ki], idx,
                            &observed_gain_rate, tau_values, k_values, dynamic_budget,
                        )
                    })
                    .sum();

                if dynamic_budget {
                    let n_observed = observed_gain_rate.iter()
                        .filter(|o| o.is_some()).count();
                    info!(
                        "  Dynamic allocator τ={tau} k={k} cell {}: obs={} cells, my_weight={:.2}, remaining_weight={:.2}",
                        current_idx, n_observed, my_weight, remaining_weight,
                    );
                }

                // This sub-problem's deadline: take a τ-weighted share of the
                // remaining time. The last sub-problem uses (almost) all of it.
                let sub_deadline = if remaining_count <= 1 {
                    dl
                } else {
                    let now = Instant::now();
                    let total_remaining = dl.saturating_duration_since(now).as_secs_f64();
                    let share_frac = my_weight / remaining_weight.max(my_weight);
                    let my_share = total_remaining * share_frac;
                    // Floor at 30s so even the smallest-weight cells (τ=0.25)
                    // get enough time for at least one SA round to actually
                    // complete and produce a rescue result.  The earlier 10s
                    // floor meant τ=0.25 k=50 received 100s but couldn't
                    // schedule a single round before the per-tile budget
                    // exhausted itself.
                    // Warm-up floor: when dynamic_budget is on, modestly raise
                    // the per-cell min (30s → 45s) to get more reliable SA
                    // velocity data, without eating too much of the 1800s
                    // budget. 9 × 45s = 405s reserved worst-case, leaving
                    // 1395s for redistribution. A 90s floor was tested and
                    // regressed (-257 buildings on sample; over-allocates to
                    // fast-saturating easy cells).
                    let floor_s = if dynamic_budget { 45.0 } else { 30.0 };
                    let my_budget = my_share.max(floor_s).min(total_remaining * 0.5);
                    now + Duration::from_secs_f64(my_budget)
                };

                loop {
                    let remaining_global = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                    let remaining_local = sub_deadline.saturating_duration_since(Instant::now()).as_secs_f64();
                    let remaining = remaining_local.min(remaining_global);
                    // Stop if insufficient time remains.
                    // Need at least 5s per SA round to be worthwhile, plus 10s global reserve.
                    if remaining < 5.0 || remaining_global < 10.0 { break; }

                    // Identify tiles that received antennas and are imperfect
                    let imperfect_tiles: Vec<usize> = (0..n_tiles).filter(|&ti| {
                        tile_allocations[ti] > 0
                            && tile_data[ti].vis_table.is_some()
                            && tile_scores[ti] < tile_data[ti].local_buildings.len()
                    }).collect();

                    if imperfect_tiles.is_empty() {
                        info!("  All tiles perfect, stopping SA refinement");
                        break;
                    }

                    // Allocate remaining time across imperfect tiles.
                    // Use 80% normally, 90% on plateau rounds (reheated SA
                    // needs more iterations to find improvements).
                    let round_budget_frac = if consecutive_no_improvement > 0 { 0.9 } else { 0.8 };
                    let round_budget = remaining * round_budget_frac;
                    let per_tile_budget = (round_budget / imperfect_tiles.len() as f64)
                        .max(1.0).min(47.0);

                    info!(
                        "  SA refinement round {}: {} imperfect tiles, {:.1}s/tile, {:.0}s remaining",
                        sa_round + 1, imperfect_tiles.len(), per_tile_budget, remaining,
                    );

                    // Run SA on imperfect tiles.
                    //
                    // GPU vs CPU strategy: GPU SA is ~2.5x faster per tile but
                    // processes tiles sequentially. CPU uses Rayon to process
                    // tiles in parallel across all cores. GPU only wins when the
                    // number of imperfect tiles is small enough that sequential
                    // GPU processing beats parallel CPU.
                    //
                    // GPU batch SA evaluates 64 moves/step (46x throughput) but
                    // processes tiles sequentially. Use GPU when tiles are few enough
                    // that sequential GPU beats parallel CPU. With batch mode, GPU
                    // wins even with more tiles than before.
                    let num_cpus = rayon::current_num_threads();
                    let _use_gpu_sa = gpu && imperfect_tiles.len() <= num_cpus * 3;

                    // Helper closure to build SA input for a tile
                    let build_sa_input = |ti: usize| -> Option<(usize, optimizer::Solution, Instant)> {
                        let td = &tile_data[ti];
                        if tile_allocations[ti] == 0 { return None; }

                        let now = Instant::now();
                        if now >= dl || now >= sub_deadline { return None; }

                        let tile_ants: Vec<Point> = selected.iter()
                            .filter(|&&(_, t, _)| t == ti)
                            .map(|&(p, _, _)| p)
                            .collect();

                        let local_serviced = compute_serviced_buildings(
                            &tile_ants, tau, &td.local_buildings,
                            &td.local_rtree, td.effective_spu,
                        );
                        let sa_input = optimizer::Solution {
                            antennas: tile_ants,
                            serviced_buildings: local_serviced.clone(),
                            service_score: local_serviced.len(),
                        };

                        if sa_input.service_score >= td.local_buildings.len() {
                            return None; // already perfect
                        }

                        let sa_dl = [
                            now + Duration::from_secs_f64(per_tile_budget),
                            sub_deadline,
                            dl,
                        ].into_iter().min().unwrap();

                        Some((ti, sa_input, sa_dl))
                    };

                    // Adaptive temperature. Normally decays each round, but
                    // non-improving rounds (plateau) trigger a reheat to 1.5x
                    // the prior temperature to escape local optima.
                    let base_temp = if tau >= 0.6 { 8.0 } else { 4.0 };
                    let decay = (0.7f64).powi(sa_round as i32);
                    let reheat = if consecutive_no_improvement > 0 { 2.5 } else { 1.0 };
                    let eff_temp = (base_temp * decay * reheat).max(1.0);

                    #[cfg(feature = "cuda")]
                    let sa_improvements: Vec<(usize, Vec<Point>, usize)> = if _use_gpu_sa {
                        // GPU path: process tiles sequentially through GPU SA.
                        // Each tile initializes GpuSaState, runs SA, then drops it.
                        // Used when few tiles remain — GPU's ~2.5x per-tile speedup
                        // beats CPU parallelism when tiles <= num_cpus.
                        info!("  Using GPU batch SA for {} tiles (sequential, batch=64 moves/step)",
                            imperfect_tiles.len());
                        imperfect_tiles.iter()
                            .filter_map(|&ti| {
                                let (ti, sa_input, sa_dl) = build_sa_input(ti)?;
                                let td = &tile_data[ti];

                                // Need vis_table for GPU SA
                                let vt = match td.vis_table.as_deref() {
                                    Some(vt) => vt,
                                    None => return None,
                                };

                                let sa_result = crate::gpu_sa::simulated_annealing_timed_gpu(
                                    sa_input.clone(),
                                    tau,
                                    &td.local_buildings,
                                    &td.candidates,
                                    &td.local_rtree,
                                    sa_dl,
                                    eff_temp,
                                    vt,
                                    td.effective_spu,
                                );

                                if sa_result.service_score > sa_input.service_score {
                                    Some((ti, sa_result.antennas, sa_result.service_score))
                                } else {
                                    None
                                }
                            }).collect()
                    } else {
                        // CPU path: Rayon parallel (better when many tiles)
                        imperfect_tiles.par_iter()
                            .filter_map(|&ti| {
                                let (ti, sa_input, sa_dl) = build_sa_input(ti)?;
                                let td = &tile_data[ti];

                                let sa_result = if let Some(master_seed) = seed {
                                    let tile_seed = master_seed
                                        .wrapping_add(ti as u64 * 7919)
                                        .wrapping_add(sa_round as u64 * 104729);
                                    simulated_annealing_timed_seeded(
                                        sa_input.clone(), tau,
                                        &td.local_buildings, &td.candidates, &td.local_rtree,
                                        sa_dl, eff_temp, td.vis_table.as_deref(),
                                        td.effective_spu, 0.25, tile_seed,
                                    )
                                } else {
                                    simulated_annealing_timed(
                                        sa_input.clone(), tau,
                                        &td.local_buildings, &td.candidates, &td.local_rtree,
                                        sa_dl, eff_temp, td.vis_table.as_deref(),
                                        td.effective_spu, None, 0.25, 0,
                                    )
                                };

                                if sa_result.service_score > sa_input.service_score {
                                    Some((ti, sa_result.antennas, sa_result.service_score))
                                } else {
                                    None
                                }
                            }).collect()
                    };

                    #[cfg(not(feature = "cuda"))]
                    let sa_improvements: Vec<(usize, Vec<Point>, usize)> = imperfect_tiles.par_iter()
                        .filter_map(|&ti| {
                            let (ti, sa_input, sa_dl) = build_sa_input(ti)?;
                            let td = &tile_data[ti];

                            let sa_result = if let Some(master_seed) = seed {
                                // Derive a deterministic per-(tile, round) seed.
                                let tile_seed = master_seed
                                    .wrapping_add(ti as u64 * 7919)
                                    .wrapping_add(sa_round as u64 * 104729);
                                simulated_annealing_timed_seeded(
                                    sa_input.clone(), tau,
                                    &td.local_buildings, &td.candidates, &td.local_rtree,
                                    sa_dl, eff_temp, td.vis_table.as_deref(),
                                    td.effective_spu, 0.25, tile_seed,
                                )
                            } else {
                                simulated_annealing_timed(
                                    sa_input.clone(), tau,
                                    &td.local_buildings, &td.candidates, &td.local_rtree,
                                    sa_dl, eff_temp, td.vis_table.as_deref(),
                                    td.effective_spu, None, 0.25, 0,
                                )
                            };

                            if sa_result.service_score > sa_input.service_score {
                                Some((ti, sa_result.antennas, sa_result.service_score))
                            } else {
                                None
                            }
                        }).collect();

                    // Note: don't hard-break on empty sa_improvements. For large-n
                    // datasets with few antennas per tile (e.g. k=50 across 289 tiles),
                    // a single SA round may produce no improvements even though
                    // subsequent rounds with reheat/perturbation could. Let
                    // plateau_threshold + consecutive_no_improvement control stopping.
                    if sa_improvements.is_empty() {
                        info!("  No SA improvements in round {} (n_imperfect={})", sa_round + 1, imperfect_tiles.len());
                        consecutive_no_improvement += 1;
                        sa_round += 1;
                        if consecutive_no_improvement >= plateau_threshold {
                            // Kick is worthless if there's no time to recover.
                            // Need at least plateau_threshold + 1 future rounds.
                            let kick_budget = sub_deadline.saturating_duration_since(Instant::now()).as_secs_f64();
                            let min_kick_budget = 45.0_f64.max(per_tile_budget * (plateau_threshold + 1) as f64);
                            if ils_kicks_done < max_ils_kicks && kick_budget >= min_kick_budget {
                                apply_ils_kick(
                                    &mut selected, &mut tile_scores, &tile_data,
                                    tau, ils_kicks_done, seed, sa_round,
                                );
                                ils_kicks_done += 1;
                                consecutive_no_improvement = 0;
                                continue;
                            }
                            info!(
                                "  SA plateau τ={tau} k={k}: stopping after {} non-improving rounds ({} kicks used, kick_budget={:.0}s)",
                                consecutive_no_improvement, ils_kicks_done, kick_budget,
                            );
                            break;
                        }
                        continue;
                    }

                    // Apply SA improvements: update selected antennas for improved tiles
                    let n_improved = sa_improvements.len();
                    let mut improved_antennas: std::collections::HashMap<usize, Vec<Point>> =
                        std::collections::HashMap::new();
                    for (ti, ants, new_score) in &sa_improvements {
                        improved_antennas.insert(*ti, ants.clone());
                        tile_scores[*ti] = *new_score;
                    }

                    // Rebuild selected with SA-improved antennas
                    let mut new_selected: Vec<(Point, usize, usize)> = Vec::with_capacity(k);
                    for ti in 0..n_tiles {
                        if let Some(sa_ants) = improved_antennas.get(&ti) {
                            for (ai, &p) in sa_ants.iter().enumerate() {
                                new_selected.push((p, ti, ai));
                            }
                        } else {
                            for &entry in &selected {
                                if entry.1 == ti {
                                    new_selected.push(entry);
                                }
                            }
                        }
                    }
                    new_selected.truncate(k);
                    selected = new_selected;

                    let total_score: usize = tile_scores.iter().sum();
                    let elapsed = solve_start.elapsed();
                    info!(
                        "  SA round {} done: improved {} tiles, approx total score ~{}/{} ({:.1}%) at {:.1}s",
                        sa_round + 1, n_improved, total_score, n,
                        total_score as f64 / n as f64 * 100.0, elapsed.as_secs_f64(),
                    );

                    // Post-round rescue + best-round tracking.
                    // For large N, skip the expensive global rescue and use
                    // the per-tile score sum as the tracking metric.
                    let antennas_pts: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();
                    if skip_per_round_rescue {
                        let prev_best = best_round_score;
                        let round_score = total_score;
                        let improved = round_score > best_round_score;
                        if improved {
                            best_round_score = round_score;
                            best_round_antennas = antennas_pts.clone();
                            consecutive_no_improvement = 0;
                        } else {
                            consecutive_no_improvement += 1;
                        }
                        round_progression.push((round_score, elapsed.as_secs_f64()));
                        info!(
                            "  SA round {} tile-score τ={tau} k={k}: score={}, best={}, Δ={:+}{} (plateau={})",
                            sa_round + 1, round_score, best_round_score,
                            round_score as i64 - prev_best as i64,
                            if improved { " ★" } else { "" },
                            consecutive_no_improvement,
                        );
                    } else {
                        let (rescued_score, rescued_serviced) = rescue_with_borderline_exact(
                            &antennas_pts, tau, buildings, global_rtree,
                            RESCUE_SPU, RESCUE_BORDERLINE_RADIUS, Some(rescue_max_range),
                        );
                        let prev_best = best_round_score;
                        let improved = rescued_score > best_round_score;
                        if improved {
                            best_round_score = rescued_score;
                            best_round_antennas = antennas_pts.clone();
                            best_round_serviced = rescued_serviced.clone();
                            consecutive_no_improvement = 0;
                        } else {
                            consecutive_no_improvement += 1;
                        }
                        round_progression.push((rescued_score, elapsed.as_secs_f64()));
                        info!(
                            "  SA round {} rescue τ={tau} k={k}: rescued={}, best_round={}, Δ={:+}{} (plateau={})",
                            sa_round + 1, rescued_score, best_round_score,
                            rescued_score as i64 - prev_best as i64,
                            if improved { " ★" } else { "" },
                            consecutive_no_improvement,
                        );
                    }
                    if !skip_per_round_rescue {
                        if let Some(viz) = viz_sender {
                            let viz_score = best_round_score;
                            let viz_serviced = &best_round_serviced;
                            viz.force_send(crate::live_viz::VizSnapshot::minimal(
                                tau, k, crate::live_viz::VizPhase::SA,
                                sa_round as u64 + 1,
                                viz_score, n,
                                antennas_pts.iter().map(|p| [p.x, p.y]).collect(),
                                viz_serviced,
                                elapsed.as_secs_f64(),
                            ));
                        }
                    }

                    sa_round += 1;

                    // Plateau early-termination: if SA has produced
                    // PLATEAU_THRESHOLD consecutive non-improving rounds, the
                    // search has saturated this cell.  Break and return the
                    // remaining time to the global deadline pool — later
                    // cells will pick up the slack via `sub_deadline` recompute.
                    if consecutive_no_improvement >= plateau_threshold {
                        let kick_budget = sub_deadline.saturating_duration_since(Instant::now()).as_secs_f64();
                        let min_kick_budget = 45.0_f64.max(per_tile_budget * (plateau_threshold + 1) as f64);
                        if ils_kicks_done < max_ils_kicks && kick_budget >= min_kick_budget {
                            apply_ils_kick(
                                &mut selected, &mut tile_scores, &tile_data,
                                tau, ils_kicks_done, seed, sa_round,
                            );
                            ils_kicks_done += 1;
                            consecutive_no_improvement = 0;
                            continue;
                        }
                        info!(
                            "  SA plateau τ={tau} k={k}: stopping after {} non-improving rounds (sa_round={}, {} kicks used, kick_budget={:.0}s)",
                            consecutive_no_improvement, sa_round, ils_kicks_done, kick_budget,
                        );
                        break;
                    }

                    // Upper-bound early-termination: if we've reached 97%
                    // of the submodular-greedy bound (OPT ≤ greedy × 1.582,
                    // clamped to n), further SA can gain at most 3% more.
                    // Exit and donate time to cells with more headroom.
                    // Only valid when greedy_initial is the true greedy
                    // score (non-tiled / non-skip path).
                    if ub_valid && best_round_score >= converged_threshold_score {
                        info!(
                            "  Upper-bound early-exit τ={tau} k={k}: best={} ≥ 0.97 × UB={} (saving time for other cells)",
                            best_round_score, submodular_ub,
                        );
                        break;
                    }
                }
            }

            // ── Identify boundary regions (used by Phase 4 and cross-tile verification)
            // Compute buffer distance: 15% of average tile size
            let avg_tile_size = {
                let total_w: f64 = tiles.iter()
                    .map(|t| t.bounds.2 - t.bounds.0)
                    .sum();
                let total_h: f64 = tiles.iter()
                    .map(|t| t.bounds.3 - t.bounds.1)
                    .sum();
                (total_w + total_h) / (2.0 * tiles.len().max(1) as f64)
            };
            let buffer_dist = avg_tile_size * 0.15;

            let pre_phase4_antennas: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();
            let pre_phase4_tile_map: Vec<usize> = selected.iter().map(|&(_, ti, _)| ti).collect();
            let boundary_regions = tiling::find_boundary_regions(
                &tiles, buildings, &pre_phase4_antennas, &pre_phase4_tile_map, buffer_dist,
            );

            // ── Phase 4: Cross-tile boundary optimization ──────────────────
            // After tile-local SA, buildings near tile boundaries may be poorly
            // served because each tile's optimizer only considers its own antennas
            // and buildings. This pass creates "super-tile" regions spanning each
            // pair of adjacent tiles and re-optimizes boundary antennas with
            // visibility to buildings from both tiles.
            //
            // Disabled by default — see --enable-phase4 doc.  WS2 observability
            // showed 0/9 strict wins on the sample, so the time is more
            // productively spent on additional SA rounds.
            if enable_phase4 {
            if let Some(dl) = global_deadline {
                let remaining_global = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                if remaining_global > 15.0 && !boundary_regions.is_empty() {
                    timer.start(format!("Boundary opt τ={tau} k={k}"));

                    let all_antennas: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();

                    let n_regions = boundary_regions.len();
                    let boundary_budget = (remaining_global - 10.0).max(5.0).min(60.0);
                    let per_region_budget = (boundary_budget / n_regions as f64)
                        .max(0.5).min(5.0);

                    info!(
                        "  Phase 4: boundary optimization — {} regions, {:.1}s/region, buffer={:.1}",
                        n_regions, per_region_budget, buffer_dist,
                    );

                    // Process boundary regions in parallel.
                    // Each region builds a mini sub-problem with boundary buildings
                    // and runs a short SA to improve boundary antenna positions.
                    let boundary_improvements: Vec<(Vec<usize>, Vec<Point>)> =
                        boundary_regions.par_iter().filter_map(|region| {
                                if region.antenna_indices.is_empty() || region.building_indices.is_empty() {
                                    return None;
                                }

                                let now = Instant::now();
                                if now >= dl { return None; }

                                // Build local building array for this boundary region.
                                // Map: local index -> global index
                                let local_to_global: Vec<usize> = region.building_indices.clone();
                                let mut local_buildings: Vec<Polygon> = Vec::with_capacity(local_to_global.len());
                                for (local_id, &gid) in local_to_global.iter().enumerate() {
                                    let mut b = buildings[gid].clone();
                                    b.id = local_id;
                                    local_buildings.push(b);
                                }

                                if local_buildings.is_empty() { return None; }

                                // Build local R-tree for this region
                                let local_envelopes: Vec<PolygonEnvelope> = local_buildings
                                    .iter()
                                    .map(|b| PolygonEnvelope::from_polygon(b))
                                    .collect();
                                let local_rtree = RTree::bulk_load(local_envelopes);

                                // Generate candidates from boundary building perimeters
                                let mut local_candidates = generate_candidates(
                                    &local_buildings, tile_spacing, &local_rtree,
                                );
                                // Cap candidates to keep SA fast
                                if local_candidates.len() > 500 {
                                    let step = (local_candidates.len() as f64 / 500.0).ceil() as usize;
                                    local_candidates = local_candidates.into_iter().step_by(step).collect();
                                }
                                if local_candidates.is_empty() { return None; }

                                // Build mini vis_table only for larger boundary regions
                                // where the SA savings outweigh the build cost. For small
                                // regions with short SA budgets, skip and use direct is_visible.
                                let local_vis_table = if local_candidates.len() * local_buildings.len() > 5000 {
                                    let local_sampled: Vec<SampledBuilding> = local_buildings
                                        .iter()
                                        .map(|b| SampledBuilding::from_polygon(b, precompute_spu))
                                        .collect();
                                    Some(VisibilityTable::build(
                                        &local_candidates, &local_buildings, &local_sampled,
                                        &local_rtree, None, precompute_spu,
                                    ))
                                } else {
                                    None
                                };

                                // Current boundary antenna positions
                                let boundary_ants: Vec<Point> = region.antenna_indices
                                    .iter()
                                    .map(|&ai| all_antennas[ai])
                                    .collect();

                                // Compute current score on boundary buildings
                                let current_serviced = compute_serviced_buildings(
                                    &boundary_ants, tau, &local_buildings,
                                    &local_rtree, precompute_spu,
                                );
                                let current_score = current_serviced.len();

                                // Already perfect? Skip.
                                if current_score >= local_buildings.len() {
                                    return None;
                                }

                                // Build initial SA solution
                                let sa_input = optimizer::Solution {
                                    antennas: boundary_ants,
                                    serviced_buildings: current_serviced.clone(),
                                    service_score: current_score,
                                };

                                let sa_dl = [
                                    now + Duration::from_secs_f64(per_region_budget),
                                    dl - Duration::from_secs(5),
                                ].into_iter().min().unwrap();

                                if now >= sa_dl { return None; }

                                // Run SA on the boundary sub-problem
                                let sa_result = simulated_annealing_timed(
                                    sa_input,
                                    tau,
                                    &local_buildings,
                                    &local_candidates,
                                    &local_rtree,
                                    sa_dl,
                                    5.0, // moderate temperature
                                    local_vis_table.as_ref(),
                                    precompute_spu,
                                    None,
                                    0.1,
                                    0,
                                );

                                if sa_result.service_score > current_score {
                                    // Return the global antenna indices and their new positions
                                    Some((region.antenna_indices.clone(), sa_result.antennas))
                                } else {
                                    None
                                }
                            }).collect();

                        // Apply boundary improvements to the global selected array
                        let n_improved = boundary_improvements.len();
                        if n_improved > 0 {
                            // Build a map: global_antenna_index -> new position
                            let mut new_positions: std::collections::HashMap<usize, Point> =
                                std::collections::HashMap::new();
                            for (ant_indices, new_ants) in &boundary_improvements {
                                for (i, &ai) in ant_indices.iter().enumerate() {
                                    if i < new_ants.len() {
                                        new_positions.insert(ai, new_ants[i]);
                                    }
                                }
                            }

                            // Update selected with new positions
                            for (si, entry) in selected.iter_mut().enumerate() {
                                if let Some(&new_pos) = new_positions.get(&si) {
                                    entry.0 = new_pos;
                                }
                            }

                            info!(
                                "  Phase 4 complete: {} of {} boundary regions improved",
                                n_improved, n_regions,
                            );
                        } else {
                            info!("  Phase 4 complete: no boundary improvements found");
                        }
                }
            }
            } // end if enable_phase4

            // Pick the antenna set we hand off to the final verification pass.
            // When Phase 4 is enabled we score it via the same borderline
            // rescue used for `best_round_score` and pick the higher of the
            // two; when Phase 4 is disabled we go straight to the best round
            // (saves ~30s per cell of post-Phase-4 rescue work).
            let (serviced, score, chosen_antennas, winner, phase4_rescued_score) = if enable_phase4 {
                let final_antennas: Vec<Point> = selected.iter().map(|&(p, _, _)| p).collect();
                let (p4_score, p4_serviced) = rescue_with_borderline_exact(
                    &final_antennas, tau, buildings, global_rtree,
                    RESCUE_SPU, RESCUE_BORDERLINE_RADIUS, Some(rescue_max_range),
                );
                if best_round_score > p4_score {
                    (best_round_serviced, best_round_score, best_round_antennas, "best-round", p4_score)
                } else {
                    (p4_serviced, p4_score, final_antennas, "phase4", p4_score)
                }
            } else {
                // Phase 4 skipped — best_round_* already tracks the global best.
                (best_round_serviced, best_round_score, best_round_antennas, "best-round (no-phase4)", 0)
            };
            info!(
                "  Round selection τ={tau} k={k}: phase4_rescued={}, best_round={}, winner={} (Δ {:+})",
                phase4_rescued_score,
                best_round_score,
                winner,
                phase4_rescued_score as i64 - best_round_score as i64,
            );

            let elapsed = solve_start.elapsed();
            let sa_label = if sa_round > 0 {
                format!(" ({} SA rounds)", sa_round)
            } else {
                String::new()
            };
            info!(
                "  Tiled solve τ={tau} k={k}: score={}/{} ({:.1}%) in {:.1}s{}",
                score, n, score as f64 / n as f64 * 100.0, elapsed.as_secs_f64(), sa_label,
            );

            // Structured per-cell summary line — one stable shape, easy to parse
            // out of the log for offline analysis.  Reports every score we
            // computed for this cell so we can see where the contribution
            // actually came from (greedy vs SA vs phase4) and whether SA
            // plateaued.
            let progression_str: String = round_progression
                .iter()
                .map(|(s, t)| format!("{}@{:.0}s", s, t))
                .collect::<Vec<_>>()
                .join("→");
            info!(
                "  CELL_SUMMARY tau={tau} k={k} greedy={greedy_initial} sa_best={best_round_score} \
                 phase4_rescued={phase4_rescued_score} winner={winner} final={score} \
                 sa_rounds={sa_round} elapsed={:.1}s progression=[{}]",
                elapsed.as_secs_f64(),
                progression_str,
            );

            // Record observed SA gain rate for the dynamic budget allocator.
            // Only the gain ABOVE greedy counts (greedy is free regardless
            // of SA budget). Divide by SA-attributable time (elapsed minus
            // the small per-cell fixed overhead of ~0.5s for setup).
            //
            // Filter: require sa_time >= 10s and sa_gain >= 10. Short cells
            // (< 10s of SA) produce unreliable velocities — a cell that
            // gains 50 buildings in 3s measures as 17 bldg/s which way
            // over-predicts the long-run rate. Also clamp to 15 bldg/s
            // max (apr23 observed velocities spanned 0.8-6 bldg/s; >15
            // is either noise or a tiny cell).
            let sa_gain = score.saturating_sub(greedy_initial) as f64;
            let sa_time = (elapsed.as_secs_f64() - 0.5).max(0.1);
            if sa_gain >= 10.0 && sa_time >= 10.0 {
                let rate = (sa_gain / sa_time).min(15.0);
                let flat_idx = _tau_idx * k_values.len() + _ki;
                if flat_idx < observed_gain_rate.len() {
                    observed_gain_rate[flat_idx] = Some(rate);
                }
            }

            let serviced_orig: Vec<String> = serviced
                .iter()
                .map(|&bid| original_ids[bid].clone())
                .collect();

            phase_scores.push((
                format!("τ={tau} k={k}"),
                score,
                score,
                elapsed,
                Duration::ZERO,
            ));

            results.push(SubProblemResult {
                tau,
                k,
                antennas: chosen_antennas,
                serviced_building_ids: serviced_orig,
            });
        }
    }

    // Fill in any missing results (deadline interrupted)
    let expected = tau_values.len() * k_values.len();
    while results.len() < expected {
        let idx = results.len();
        let ti = idx / k_values.len();
        let ki = idx % k_values.len();
        let tau = if ti < tau_values.len() { tau_values[ti] } else { tau_values[0] };
        let k = if ki < k_values.len() { k_values[ki] } else { k_values[0] };
        results.push(SubProblemResult {
            tau,
            k,
            antennas: Vec::new(),
            serviced_building_ids: Vec::new(),
        });
        phase_scores.push((
            format!("τ={tau} k={k}"),
            0, 0, Duration::ZERO, Duration::ZERO,
        ));
    }

    (results, phase_scores)
}

/// Select the best k antennas from a larger pool using greedy coverage.
///
/// Iteratively picks the antenna that services the most unserviced buildings.
#[allow(dead_code)]
fn select_top_k_antennas(
    pool: &[Point],
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    spu: f64,
) -> Vec<Point> {
    use crate::coverage::CoverageState;

    let mut state = CoverageState::new(buildings, rtree, spu);
    let mut selected: Vec<Point> = Vec::with_capacity(k);
    let mut used = vec![false; pool.len()];

    for _ in 0..k {
        let mut best_idx = 0;
        let mut best_gain = (0usize, ordered_float::OrderedFloat(0.0f64));

        for (i, &ant) in pool.iter().enumerate() {
            if used[i] {
                continue;
            }
            let gain = state.marginal_gain_ranged(ant, tau, None);
            if gain > best_gain {
                best_gain = gain;
                best_idx = i;
            }
        }

        used[best_idx] = true;
        selected.push(pool[best_idx]);
        state.place_antenna(pool[best_idx], tau);
    }

    selected
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    env_logger::init();
    let args = Args::parse();
    let total_start = Instant::now();
    let mut timer = PhaseTimer::new();

    // ── Global deadline ─────────────────────────────────────────────────────
    // Computed immediately after parsing args, BEFORE any heavy work.
    // All phases (greedy, GRASP, backtracking, verification) respect this.
    let use_time_budget = args.time_budget > 0;
    let global_deadline: Option<Instant> = if use_time_budget {
        let dl = total_start + Duration::from_secs(args.time_budget);
        info!("Global deadline: {}s from now", args.time_budget);
        Some(dl)
    } else {
        None
    };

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

    // ── Compute bounding box (shared by spacing, range, and precompute logic) ──
    let (bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y, bbox_diag) = {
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
        (min_x, min_y, max_x, max_y, diag)
    };
    let _ = (bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y); // suppress unused warnings
    info!("Bounding box diagonal: {:.1}", bbox_diag);

    // ── Parse and sort tau/k values (used by auto-tune and solve) ─────────
    let mut k_values = args.k.clone();
    k_values.sort_unstable();
    k_values.dedup();

    let mut tau_values = args.tau.clone();
    tau_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    tau_values.dedup();

    // ── Auto-tune (when --auto is set) ───────────────────────────────────
    // Compute dataset characteristics, then select optimal parameters.
    // CLI flags override auto-tuned values.
    let bbox_area = (bbox_max_x - bbox_min_x) * (bbox_max_y - bbox_min_y);
    let avg_perimeter = buildings.iter().map(|b| b.perimeter()).sum::<f64>()
        / n.max(1) as f64;

    let auto_config: Option<SolverConfig> = if args.auto {
        Some(auto_tune(
            n, bbox_area, avg_perimeter,
            &tau_values, &k_values,
            args.time_budget as f64,
        ))
    } else {
        None
    };

    // Effective tile threshold. Priority: explicit --tile-threshold flag >
    // auto-tune > constant default. When auto-tune says "use tiling", set
    // threshold to 0 so tiling always activates. When auto-tune says "no
    // tiling", set to MAX so it never activates.
    let effective_tile_threshold = if let Some(ov) = args.tile_threshold {
        ov
    } else if let Some(ref cfg) = auto_config {
        if cfg.use_tiling { 0 } else { usize::MAX }
    } else {
        TILE_THRESHOLD
    };

    // Effective tile target buildings/tile.  CLI override > TileConfig
    // default (auto-tune's value is intentionally ignored — see solve_tiled
    // for the rationale).
    let effective_tile_target = args.tile_target.unwrap_or_else(|| {
        // At very large N, use bigger tiles to reduce per-round overhead
        // (fewer tiles = less DP / greedy / rescue work per SA round).
        // The precompute is already kept cheap by the SPU/candidate cap
        // reduction at n >= 500K.
        if n >= 500_000 { 1000 }
        else if n >= 100_000 { 700 }
        else { 300 }
    });

    // Effective SA temperature (auto-tuned or CLI)
    let effective_sa_temp = if let Some(ref cfg) = auto_config {
        cfg.sa_temp
    } else {
        args.sa_temp
    };

    // Effective LAHC length (auto-tuned or CLI)
    let effective_lahc = if let Some(ref cfg) = auto_config {
        cfg.lahc_length
    } else {
        args.lahc
    };

    // Effective levy scale (auto-tuned or CLI)
    let effective_levy = if let Some(ref cfg) = auto_config {
        cfg.levy_scale
    } else {
        args.levy_scale
    };

    // Effective greedy SPU (auto-tuned or CLI)
    let effective_greedy_spu = if let Some(ref cfg) = auto_config {
        cfg.greedy_spu
    } else {
        args.greedy_spu
    };

    // Effective GRASP budget (auto-tuned or CLI)
    let effective_grasp_budget = if let Some(ref cfg) = auto_config {
        if args.grasp_budget > 0.0 { args.grasp_budget } else { cfg.grasp_budget_secs }
    } else {
        args.grasp_budget
    };

    // ── Auto-scale spacing for large datasets ─────────────────────────────
    // More buildings → more candidates → quadratically more precompute work.
    // Scale spacing up to keep candidate counts manageable (~10K target).
    let spacing = if let Some(ref cfg) = auto_config {
        cfg.spacing
    } else {
        let mut s = args.spacing;
        if n >= 5000 {
            let factor = (n as f64 / 500.0).sqrt();
            info!("Auto-scaling spacing for n={}: {:.2} → {:.2} (factor {:.2})", n, s, s * factor, factor);
            s *= factor;
        } else if n >= 2000 {
            let factor = (n as f64 / 800.0).sqrt();
            info!("Auto-scaling spacing for n={}: {:.2} → {:.2} (factor {:.2})", n, s, s * factor, factor);
            s *= factor;
        } else if n >= 800 {
            let factor = 1.3;
            info!("Auto-scaling spacing for n={}: {:.2} → {:.2} (factor {:.2})", n, s, s * factor, factor);
            s *= factor;
        }
        s
    };

    // ── Generate candidates ──────────────────────────────────────────────────
    // Skip global candidate generation for tiled path (n >= effective_tile_threshold).
    // The tiled solver generates per-tile candidates independently.
    timer.start("Generate candidates");
    let mut candidates = if n >= effective_tile_threshold {
        info!("Skipping global candidate generation (tiled path, n={})", n);
        Vec::new()
    } else {
        info!("Generating candidate antenna positions (spacing = {:.2})...", spacing);
        generate_candidates(&buildings, spacing, &rtree)
    };

    // Cap candidates to prevent quadratic blowup in on-the-fly greedy.
    // With 50K+ buildings, vertex+midpoint alone yield 100K+ candidates.
    // Subsampling keeps every N-th candidate for a uniform spatial distribution.
    let max_candidates = args.max_candidates;
    if candidates.len() > max_candidates {
        let step = (candidates.len() as f64 / max_candidates as f64).ceil() as usize;
        let before = candidates.len();
        candidates = candidates.into_iter().step_by(step).collect();
        info!(
            "Capped candidates: {} → {} (keep every {}th)",
            before, candidates.len(), step,
        );
    }

    // ── Precompute visibility table (tau-independent) ─────────────────────
    // Wrapped in Arc so it can be shared with parallel worker threads.
    //
    // For large datasets, we estimate the cost and skip precompute if it would
    // consume too much time or memory, falling back to on-the-fly evaluation.
    let vis_table: Option<Arc<VisibilityTable>> = if n >= effective_tile_threshold {
        // Skip global precompute for tiled path — each tile builds its own vis_table.
        info!("Skipping global precompute (tiled path, n={})", n);
        None
    } else if args.anneal {
        timer.start("Precompute visibility table");

        let precompute_start = Instant::now();
        let time_budget_secs = args.time_budget as f64;
        let elapsed_so_far = total_start.elapsed().as_secs_f64();

        // Adaptive max_range: tighter for denser/larger datasets.
        //   n < 50:     no range limit
        //   n < 1000:   diag / 3
        //   n < 3000:   diag / 4
        //   n < 5000:   diag / 6
        //   n < 10000:  diag / 8
        //   n >= 10000: diag / 15
        let max_range: Option<f64> = if n < 50 {
            None
        } else {
            let divisor = if n >= 10000 { 15.0 }
                else if n >= 5000 { 8.0 }
                else if n >= 3000 { 6.0 }
                else if n >= 1000 { 4.0 }
                else { 3.0 };
            let range = bbox_diag / divisor;
            info!("Visibility range limit: {:.1} (diag/{:.0}, diag={:.1})", range, divisor, bbox_diag);
            Some(range)
        };

        // Adaptive SPU for precompute: fewer samples per unit for large datasets.
        // SA only needs relative ranking, not fine-grained accuracy.
        let precompute_spu = if n >= 5000 { (effective_greedy_spu * 0.33).max(0.5) }
            else if n >= 2000 { (effective_greedy_spu * 0.5).max(1.0) }
            else { effective_greedy_spu };
        if (precompute_spu - effective_greedy_spu).abs() > 0.01 {
            info!("Reduced precompute SPU: {:.1} → {:.1} for n={}", effective_greedy_spu, precompute_spu, n);
        }

        // Estimate precompute cost using a small pilot run.
        // Build the sampled buildings first (needed for both pilot and full run).
        let sampled_for_table: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, precompute_spu))
            .collect();

        // Pilot: run precompute on a small sample of candidates to measure throughput.
        let pilot_n = 50.min(candidates.len());
        let pilot_start = Instant::now();
        let _pilot = VisibilityTable::build(
            &candidates[..pilot_n], &buildings, &sampled_for_table, &rtree, max_range, precompute_spu,
        );
        let pilot_secs = pilot_start.elapsed().as_secs_f64().max(0.001);
        let secs_per_candidate = pilot_secs / pilot_n as f64;
        let est_time_secs = secs_per_candidate * candidates.len() as f64;

        // Memory estimate from pilot entries
        let avg_building_perimeter: f64 = buildings.iter()
            .map(|b| b.perimeter())
            .sum::<f64>() / n.max(1) as f64;
        let avg_samples = (avg_building_perimeter * precompute_spu).max(4.0);
        let avg_buildings_in_range = if let Some(r) = max_range {
            let area_total = (bbox_max_x - bbox_min_x) * (bbox_max_y - bbox_min_y);
            let range_area = std::f64::consts::PI * r * r;
            let ratio = (range_area / area_total.max(1.0)).min(1.0);
            (n as f64 * ratio).max(1.0)
        } else {
            n as f64
        };
        let est_memory_mb = (candidates.len() as f64 * avg_buildings_in_range * avg_samples / 8.0)
            / (1024.0 * 1024.0)
            + (candidates.len() as f64 * avg_buildings_in_range * 32.0) / (1024.0 * 1024.0);

        info!(
            "Precompute pilot: {} candidates in {:.2}s → {:.3}s/cand, est total = {:.0}s, ~{:.0} MB",
            pilot_n, pilot_secs, secs_per_candidate, est_time_secs, est_memory_mb,
        );

        // Skip precompute if estimated time exceeds 30% of remaining budget or memory > 2GB
        let skip_precompute = if time_budget_secs > 0.0 {
            let remaining = time_budget_secs - total_start.elapsed().as_secs_f64();
            if est_time_secs > remaining * 0.3 {
                info!(
                    "Skipping precompute: estimated {:.0}s > 30% of remaining {:.0}s budget",
                    est_time_secs, remaining,
                );
                true
            } else if est_memory_mb > 2048.0 {
                info!(
                    "Skipping precompute: estimated {:.0} MB > 2048 MB memory limit",
                    est_memory_mb,
                );
                true
            } else {
                false
            }
        } else {
            // No time budget: skip if clearly infeasible
            est_memory_mb > 2048.0 || est_time_secs > 600.0
        };

        if skip_precompute && !args.gpu {
            info!("Falling back to on-the-fly visibility evaluation");
            None
        } else if args.gpu {
            // GPU path: always attempt (GPU is fast enough even for large datasets)
            #[cfg(feature = "cuda")]
            {
                info!("Using GPU (CUDA) for visibility precompute");
                match gpu_precompute::gpu_build_visibility_table(
                    &candidates, &buildings, &sampled_for_table, max_range, precompute_spu,
                ) {
                    Ok(vt) => Some(Arc::new(vt)),
                    Err(e) => {
                        log::warn!("GPU precompute failed: {}. Falling back to CPU.", e);
                        // Re-check time budget: GPU failure may have consumed time,
                        // and the CPU fallback could exceed the remaining budget.
                        let remaining_after_gpu_fail = if time_budget_secs > 0.0 {
                            time_budget_secs - total_start.elapsed().as_secs_f64()
                        } else {
                            f64::MAX
                        };
                        let should_skip = skip_precompute
                            || est_time_secs > remaining_after_gpu_fail * 0.3;
                        if should_skip {
                            log::warn!("Skipping CPU fallback (est {:.0}s, {:.0}s remaining)", est_time_secs, remaining_after_gpu_fail);
                            None
                        } else {
                            Some(Arc::new(VisibilityTable::build(
                                &candidates, &buildings, &sampled_for_table, &rtree, max_range, precompute_spu,
                            )))
                        }
                    }
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                log::warn!("--gpu requires `cuda` feature: cargo build --release --features cuda");
                log::warn!("Falling back to CPU precompute");
                if skip_precompute { None } else {
                    Some(Arc::new(VisibilityTable::build(
                        &candidates, &buildings, &sampled_for_table, &rtree, max_range, precompute_spu,
                    )))
                }
            }
        } else {
            let vt = VisibilityTable::build(
                &candidates, &buildings, &sampled_for_table, &rtree, max_range, precompute_spu,
            );
            let precompute_elapsed = precompute_start.elapsed().as_secs_f64();

            // Time-aware warnings
            if time_budget_secs > 0.0 {
                let budget_fraction = precompute_elapsed / time_budget_secs;
                if budget_fraction > 0.25 {
                    log::warn!(
                        "Precompute took {:.1}s ({:.0}% of {:.0}s budget) — consider increasing spacing",
                        precompute_elapsed, budget_fraction * 100.0, time_budget_secs,
                    );
                }
                if precompute_elapsed + elapsed_so_far > time_budget_secs * 0.5 {
                    log::warn!(
                        "Precompute + setup ({:.1}s) exceeds 50% of budget — greedy will use vis_table \
                         but SA time may be limited",
                        precompute_elapsed + elapsed_so_far,
                    );
                }
            }

            Some(Arc::new(vt))
        }
    } else {
        None
    };

    // When vis_table is unavailable for large datasets, further reduce candidates
    // to make on-the-fly greedy tractable. With vis_table, 10K candidates is fine
    // since table lookups are O(1). Without it, each greedy round is O(candidates * n * samples).
    if vis_table.is_none() && n >= 10000 {
        // Without vis_table, each greedy evaluation is O(candidates * n * samples_in_range).
        // Scale candidates down so total work per round stays tractable.
        // Target: ~5 seconds per greedy round on modern hardware.
        let reduced_max = if n >= 100000 { 200 }
            else if n >= 50000 { 500 }
            else { 2000 };
        if candidates.len() > reduced_max {
            let step = (candidates.len() as f64 / reduced_max as f64).ceil() as usize;
            let before = candidates.len();
            candidates = candidates.into_iter().step_by(step).collect();
            info!(
                "Reduced candidates for on-the-fly mode: {} → {} (n={}, no vis_table)",
                before, candidates.len(), n,
            );
        }
    }

    // Effective SPU: when vis_table exists, CoverageState must match the table's SPU.
    let effective_spu = vis_table.as_ref().map(|vt| vt.spu).unwrap_or(effective_greedy_spu);

    // ── Parse SA restart strategy ───────────────────────────────────────────
    let restart_strategy = match args.sa_restart.as_str() {
        "reheat" => crate::optimizer::RestartStrategy::Reheat,
        "always" => crate::optimizer::RestartStrategy::Always,
        "never" => crate::optimizer::RestartStrategy::Never,
        _ => crate::optimizer::RestartStrategy::Adaptive {
            stagnation_threshold: args.sa_stagnation,
        },
    };
    info!("SA restart strategy: {:?}", restart_strategy);

    // ── Optional: live visualization server ─────────────────────────────────
    let viz_sender: Option<VizSender> = if args.live_viz.is_some() {
        let port = args.live_viz.flatten().unwrap_or(9876);
        let (sender, receiver) = live_viz::viz_channel(20);
        let buildings_json = live_viz::buildings_to_json(&buildings);
        let transform_json = live_viz::transform_to_json(&buildings, 660, 30.0);
        let server = live_viz::LiveVizServer::new(
            port, receiver, &buildings_json, &transform_json, 660,
        );
        std::thread::spawn(move || server.run());
        Some(sender)
    } else {
        None
    };

    // ── Solve sub-problems ───────────────────────────────────────────────────
    let mut results: Vec<SubProblemResult> = Vec::new();
    let mut phase_scores: Vec<(String, usize, usize, Duration, Duration)> = Vec::new();

    // ========================================================================
    // TILED PATH: for large datasets, partition into spatial tiles and solve
    // each tile independently. Produces results directly, skipping Phases 1-3.
    // ========================================================================
    if n >= effective_tile_threshold {
        info!("=== Using tiled solver for large dataset (n={} >= {}) ===", n, effective_tile_threshold);
        let (tiled_results, tiled_scores) = solve_tiled(
            &buildings,
            &original_ids,
            &rtree,
            &tau_values,
            &k_values,
            spacing,
            effective_greedy_spu,
            args.anneal,
            effective_sa_temp,
            args.sa_iters,
            args.sa_cooling,
            effective_levy,
            global_deadline,
            args.gpu,
            &mut timer,
            &viz_sender,
            bbox_diag,
            effective_tile_target,
            args.partition,
            args.enable_phase4,
            args.seed,
            args.dynamic_budget,
        );
        results = tiled_results;
        phase_scores = tiled_scores;
    } else {

    // ========================================================================
    // PHASE 1: Breadth-first greedy — run greedy for ALL tau values first.
    // This guarantees every (tau, k) sub-problem has at least a greedy result
    // even if the time budget is tight.
    // ========================================================================

    // Solutions indexed by (tau_idx, k_idx) — flattened as tau_idx * k_count + k_idx
    let k_count = k_values.len();
    let total_sub = tau_values.len() * k_count;
    let mut sub_solutions: Vec<Option<crate::optimizer::Solution>> = vec![None; total_sub];
    let mut sub_greedy_scores: Vec<usize> = vec![0; total_sub];

    // ── LP upper bound (optional, --features lp) ─────────────────────────
    #[cfg(feature = "lp")]
    if let Some(ref vt) = vis_table {
        info!("=== LP Upper Bounds ===");
        let sampled_for_lp: Vec<crate::coverage::SampledBuilding> = buildings.iter()
            .map(|b| crate::coverage::SampledBuilding::from_polygon(b, effective_spu))
            .collect();
        for &tau in &tau_values {
            for &k in &k_values {
                let (bound, elapsed) = crate::upper_bound::lp::compute_lp_upper_bound(
                    vt, &sampled_for_lp, k, tau, candidates.len(),
                );
                info!("  τ={tau} k={k}: LP upper bound = {bound}/{n} ({:.1}s)", elapsed);
            }
        }
    }

    info!("=== Phase 1: Breadth-first greedy for all {} tau values ===", tau_values.len());

    for (tau_idx, &tau) in tau_values.iter().enumerate() {
        // Check global deadline before starting each tau
        if let Some(dl) = global_deadline {
            if Instant::now() >= dl {
                info!("  Deadline reached before greedy for τ={} — skipping remaining", tau);
                break;
            }
        }

        let k_max = *k_values.last().expect("at least one k value");
        let snapshot_ks: Vec<usize> = k_values[..k_values.len() - 1].to_vec();

        // Per-tau greedy deadline: divide remaining time equally among remaining tau values
        // plus reserve time for SA (when vis_table exists).
        let greedy_deadline = if let Some(dl) = global_deadline {
            let remaining = dl.saturating_duration_since(Instant::now()).as_secs_f64();
            let remaining_taus = (tau_values.len() - tau_idx) as f64;
            // Reserve 60% for SA/parallel when vis_table exists, 10% when not
            let reserve_frac = if vis_table.is_some() { 0.6 } else { 0.1 };
            let greedy_total = remaining * (1.0 - reserve_frac);
            let per_tau = greedy_total / remaining_taus;
            let tau_deadline = Instant::now() + Duration::from_secs_f64(per_tau);
            Some(std::cmp::min(tau_deadline, dl))
        } else {
            global_deadline
        };

        timer.start(format!("Greedy τ={tau} k={k_max}"));
        let greedy_start = Instant::now();
        info!("  Greedy τ={tau} up to k={k_max} (snapshots at {snapshot_ks:?})");

        // Only use GPU greedy when vis_table is unavailable (precompute was skipped).
        // When vis_table exists, CPU greedy with lazy eval is already fast (<1s/round).
        #[cfg(feature = "cuda")]
        let use_gpu_greedy = args.gpu && n >= 10000 && vis_table.is_none();
        #[cfg(not(feature = "cuda"))]
        let use_gpu_greedy = false;

        let mut solutions = if use_gpu_greedy {
            #[cfg(feature = "cuda")]
            {
                info!("  Using GPU greedy for large dataset (n={})", n);
                // Build sampled buildings for GPU greedy
                let sampled_gpu: Vec<SampledBuilding> = buildings.iter()
                    .map(|b| SampledBuilding::from_polygon(b, effective_spu))
                    .collect();
                // Compute max_range for GPU greedy (same logic as optimizer.rs)
                let gpu_max_range: Option<f64> = if n >= 50 {
                    let divisor = if n >= 10000 { 15.0 }
                        else if n >= 5000 { 8.0 }
                        else if n >= 3000 { 6.0 }
                        else if n >= 1000 { 4.0 }
                        else { 3.0 };
                    Some(bbox_diag / divisor)
                } else {
                    None
                };
                gpu_greedy::gpu_greedy_placement(
                    k_max, tau, &buildings, &candidates, &sampled_gpu,
                    &snapshot_ks, gpu_max_range, greedy_deadline,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                unreachable!()
            }
        } else {
            greedy_placement_with_snapshots_spu(
                k_max, tau, &buildings, &candidates, &rtree, &snapshot_ks, effective_spu,
                vis_table.as_deref(), greedy_deadline,
            )
        };
        let greedy_elapsed = greedy_start.elapsed();
        info!("  Greedy (τ={tau}) done in {:.1}s", greedy_elapsed.as_secs_f64());

        let all_ks: Vec<usize> =
            snapshot_ks.iter().cloned().chain(std::iter::once(k_max)).collect();

        for (sol_idx, (k, solution)) in all_ks.into_iter().zip(solutions.drain(..)).enumerate() {
            let flat_idx = tau_idx * k_count + sol_idx;
            let score = solution.service_score;
            info!("    τ={tau} k={k}: greedy score = {}/{}", score, n);
            sub_greedy_scores[flat_idx] = score;
            sub_solutions[flat_idx] = Some(solution);
        }

        // Write partial results after each tau's greedy pass for crash safety
        if use_time_budget {
            let partial: Vec<SubProblemResult> = sub_solutions.iter().enumerate()
                .filter_map(|(idx, sol_opt)| {
                    let sol = sol_opt.as_ref()?;
                    let ti = idx / k_count;
                    let ki = idx % k_count;
                    let serviced_orig: Vec<String> = sol.serviced_buildings.iter()
                        .map(|&bid| original_ids[bid].clone())
                        .collect();
                    Some(SubProblemResult {
                        tau: tau_values[ti],
                        k: k_values[ki],
                        antennas: sol.antennas.clone(),
                        serviced_building_ids: serviced_orig,
                    })
                })
                .collect();
            if !partial.is_empty() {
                io::write_submission_file(&args.output, &partial)
                    .expect("Failed to write partial output");
                info!("  Wrote partial submission ({}/{} sub-problems) after greedy τ={}",
                    partial.len(), total_sub, tau);
            }
        }
    }

    // Fill in empty sub-problems (deadline interrupted) with empty solutions
    for idx in 0..total_sub {
        if sub_solutions[idx].is_none() {
            let ti = idx / k_count;
            let ki = idx % k_count;
            info!("  Warning: no greedy result for τ={} k={}, using empty solution",
                tau_values[ti], k_values[ki]);
            sub_solutions[idx] = Some(crate::optimizer::Solution {
                antennas: Vec::new(),
                serviced_buildings: Vec::new(),
                service_score: 0,
            });
        }
    }

    // ========================================================================
    // PHASE 2: GRASP multi-start (with deadline checking)
    // Two modes:
    //   --grasp-budget N: time-limited GRASP for ALL k values (N seconds each)
    //   Default: fixed count (10-20 starts) for k ≤ 25 only
    // Skip for large datasets where GRASP is too slow to be useful.
    // ========================================================================

    // GRASP skip threshold: the tiled solver handles datasets >= tile_threshold
    // with its own greedy, so GRASP only applies to the monolithic path.
    let skip_grasp = n >= effective_tile_threshold;
    let use_grasp_budget = effective_grasp_budget > 0.0;
    if skip_grasp {
        info!("=== Phase 2: Skipping GRASP (tiled solver, n={}) ===", n);
    }

    if !skip_grasp && (!use_time_budget || global_deadline.map(|dl| Instant::now() < dl).unwrap_or(true)) {
        if use_grasp_budget {
            info!("=== Phase 2: Time-limited GRASP ({:.0}s budget per sub-problem) ===", effective_grasp_budget);
        } else {
            info!("=== Phase 2: GRASP multi-start for small k ===");
        }
        for (tau_idx, &tau) in tau_values.iter().enumerate() {
            for (ki, &k) in k_values.iter().enumerate() {
                // In fixed-count mode, only run for k ≤ 25
                if !use_grasp_budget && k > 25 { continue; }
                let flat_idx = tau_idx * k_count + ki;
                let solution = sub_solutions[flat_idx].as_ref().unwrap();
                if solution.service_score >= n { continue; }

                // Deadline check
                if let Some(dl) = global_deadline {
                    if Instant::now() >= dl {
                        info!("  Deadline reached during GRASP phase");
                        break;
                    }
                }

                // Compute GRASP deadline for this sub-problem
                let grasp_deadline = if use_grasp_budget {
                    // Time-limited mode: use the explicit budget, capped by global deadline
                    let budget = if use_time_budget {
                        let remaining = global_deadline.unwrap()
                            .saturating_duration_since(Instant::now()).as_secs_f64();
                        effective_grasp_budget.min(remaining * 0.5)
                    } else {
                        effective_grasp_budget
                    };
                    let dl = Instant::now() + Duration::from_secs_f64(budget);
                    Some(if let Some(gdl) = global_deadline {
                        std::cmp::min(dl, gdl)
                    } else {
                        dl
                    })
                } else if use_time_budget {
                    let remaining = global_deadline.unwrap()
                        .saturating_duration_since(Instant::now()).as_secs_f64();
                    // GRASP gets at most 10% of remaining time or 30s, whichever is less
                    let budget = (remaining * 0.1).min(30.0).max(5.0);
                    Some(std::cmp::min(
                        Instant::now() + Duration::from_secs_f64(budget),
                        global_deadline.unwrap(),
                    ))
                } else {
                    global_deadline
                };

                timer.start(format!("GRASP τ={tau} k={k}"));
                let grasp_start = Instant::now();
                let mut rng: Box<dyn rand::RngCore> = if let Some(seed) = args.seed {
                    Box::new(rand_chacha::ChaCha8Rng::seed_from_u64(seed.wrapping_add(flat_idx as u64 * 1000)))
                } else {
                    Box::new(rand::thread_rng())
                };
                let mut best = solution.clone();

                if use_grasp_budget {
                    // Time-limited GRASP: run as many starts as possible
                    let budget_secs = grasp_deadline.unwrap()
                        .saturating_duration_since(Instant::now()).as_secs_f64();
                    info!("  Time-limited GRASP: τ={tau}, k={k} ({budget_secs:.1}s budget)");
                    let mut starts = 0u32;
                    while Instant::now() < grasp_deadline.unwrap() {
                        // Vary alpha for diversity: 0.15 to 0.55
                        use rand::Rng;
                        let alpha = 0.15 + rng.gen::<f64>() * 0.4;
                        let mut candidate_sol = grasp_construction(
                            k, tau, &buildings, &candidates, &rtree,
                            effective_spu, alpha, &mut rng,
                            vis_table.as_deref(), grasp_deadline,
                        );
                        backtracking_refinement(
                            &mut candidate_sol, tau, &buildings, &candidates, &rtree,
                            effective_spu, vis_table.as_deref(), grasp_deadline,
                        );
                        if candidate_sol.service_score > best.service_score {
                            info!("    GRASP start {}: {} → {}", starts + 1, best.service_score, candidate_sol.service_score);
                            best = candidate_sol;
                        }
                        starts += 1;
                    }
                    let grasp_elapsed = grasp_start.elapsed();
                    info!("  Time-limited GRASP done: {} starts in {:.1}s, score = {}",
                        starts, grasp_elapsed.as_secs_f64(), best.service_score);
                } else {
                    // Fixed-count GRASP (original behavior)
                    let n_starts = if k <= 10 { 20 } else { 10 };
                    info!("  GRASP: {n_starts} starts for τ={tau}, k={k}");
                    for s in 0..n_starts {
                        if let Some(dl) = grasp_deadline {
                            if Instant::now() >= dl { break; }
                        }
                        let alpha = 0.3;
                        let mut candidate_sol = grasp_construction(
                            k, tau, &buildings, &candidates, &rtree,
                            effective_spu, alpha, &mut rng,
                            vis_table.as_deref(), grasp_deadline,
                        );
                        backtracking_refinement(
                            &mut candidate_sol, tau, &buildings, &candidates, &rtree,
                            effective_spu, vis_table.as_deref(), grasp_deadline,
                        );
                        if candidate_sol.service_score > best.service_score {
                            info!("    GRASP start {}: {} → {}", s + 1, best.service_score, candidate_sol.service_score);
                            best = candidate_sol;
                        }
                    }
                    let grasp_elapsed = grasp_start.elapsed();
                    info!("  GRASP done in {:.1}s, score = {}", grasp_elapsed.as_secs_f64(), best.service_score);
                }
                sub_solutions[flat_idx] = Some(best);
            }
        }
    }

    // ========================================================================
    // PHASE 3: Quick-pass SA (time-budgeted) or fixed-iteration SA
    // For time-budgeted mode: short SA to establish baselines before parallel phase.
    // For non-time-budgeted mode: full SA run.
    // ========================================================================

    let deadline_expired = global_deadline.map(|dl| Instant::now() >= dl).unwrap_or(false);

    // Skip SA entirely when vis_table is unavailable for large datasets.
    // SA needs fast candidate evaluation (vis_table lookups) to be effective.
    // On-the-fly SA on 50K+ buildings takes minutes per iteration.
    let skip_sa = vis_table.is_none() && n >= 10000;
    if skip_sa {
        info!("=== Phase 3: Skipping SA (no vis_table, n={} too large for on-the-fly SA) ===", n);
    }

    if args.anneal && !deadline_expired && !skip_sa {
        info!("=== Phase 3: SA refinement ===");

        // Sort sub-problems by difficulty: easy first (low tau, high k)
        // This ensures easy wins are locked in before time runs out.
        let mut sub_order: Vec<(usize, usize)> = Vec::new(); // (flat_idx, priority_key)
        for tau_idx in 0..tau_values.len() {
            for ki in 0..k_count {
                let flat_idx = tau_idx * k_count + ki;
                let sol = sub_solutions[flat_idx].as_ref().unwrap();
                if sol.service_score >= n { continue; } // already perfect
                sub_order.push((flat_idx, flat_idx));
            }
        }
        // Sort: low tau first, then high k first (easy sub-problems first)
        sub_order.sort_by(|a, b| {
            let (ai, _) = a;
            let (bi, _) = b;
            let a_tau_idx = ai / k_count;
            let b_tau_idx = bi / k_count;
            let a_k_idx = ai % k_count;
            let b_k_idx = bi % k_count;
            a_tau_idx.cmp(&b_tau_idx)
                .then(b_k_idx.cmp(&a_k_idx)) // higher k first (easier)
        });

        for &(flat_idx, _) in &sub_order {
            let tau_idx = flat_idx / k_count;
            let ki = flat_idx % k_count;
            let tau = tau_values[tau_idx];
            let k = k_values[ki];

            // Deadline check
            if let Some(dl) = global_deadline {
                if Instant::now() >= dl {
                    info!("  Deadline reached during SA phase");
                    break;
                }
            }

            let solution = sub_solutions[flat_idx].take().unwrap();
            if solution.service_score >= n {
                sub_solutions[flat_idx] = Some(solution);
                continue;
            }

            timer.start(format!("SA τ={tau} k={k}"));
            let sa_start = Instant::now();
            let pre_sa_solution = solution.clone();

            let sa_result = if use_time_budget {
                // Quick-pass SA: allocate a fair share of remaining time.
                // Remaining sub-problems share the remaining pre-parallel budget.
                let remaining_subs = sub_order.iter()
                    .filter(|&&(fi, _)| sub_solutions[fi].as_ref().map(|s| s.service_score < n).unwrap_or(true))
                    .count()
                    .max(1);
                let remaining_time = global_deadline.unwrap()
                    .saturating_duration_since(Instant::now()).as_secs_f64();
                // Reserve 60% for parallel phase, use 40% for quick-pass SA
                let sa_budget = remaining_time * 0.4 / remaining_subs as f64;
                let sub_budget_secs = sa_budget.max(3.0).min(30.0);
                let sub_deadline = Instant::now() + Duration::from_secs_f64(sub_budget_secs);
                let sub_deadline = std::cmp::min(sub_deadline, global_deadline.unwrap());
                let eff_temp = if tau >= 0.6 { effective_sa_temp * 2.0 } else { effective_sa_temp };

                info!("  Quick SA τ={tau} k={k} ({sub_budget_secs:.0}s budget)");
                // Use GPU SA when available and vis_table exists and dataset is large enough
                #[cfg(feature = "cuda")]
                {
                    if args.gpu && vis_table.is_some() && n >= 500 {
                        info!("  Using GPU-accelerated SA delta evaluation");
                        crate::gpu_sa::simulated_annealing_timed_gpu(
                            solution, tau, &buildings, &candidates, &rtree,
                            sub_deadline, eff_temp, vis_table.as_ref().unwrap(), effective_spu,
                        )
                    } else if let Some(seed) = args.seed {
                        let sa_seed = seed.wrapping_add(flat_idx as u64 * 7919);
                        simulated_annealing_timed_seeded(
                            solution, tau, &buildings, &candidates, &rtree,
                            sub_deadline, eff_temp, vis_table.as_deref(), effective_spu,
                            effective_levy, sa_seed,
                        )
                    } else {
                        simulated_annealing_timed(
                            solution, tau, &buildings, &candidates, &rtree,
                            sub_deadline, eff_temp, vis_table.as_deref(), effective_spu,
                            viz_sender.as_ref(), effective_levy, 0,
                        )
                    }
                }
                #[cfg(not(feature = "cuda"))]
                if let Some(seed) = args.seed {
                    let sa_seed = seed.wrapping_add(flat_idx as u64 * 7919);
                    simulated_annealing_timed_seeded(
                        solution, tau, &buildings, &candidates, &rtree,
                        sub_deadline, eff_temp, vis_table.as_deref(), effective_spu,
                        effective_levy, sa_seed,
                    )
                } else {
                    simulated_annealing_timed(
                        solution, tau, &buildings, &candidates, &rtree,
                        sub_deadline, eff_temp, vis_table.as_deref(), effective_spu,
                        viz_sender.as_ref(), effective_levy, effective_lahc,
                    )
                }
            } else {
                // Fixed-iteration SA (legacy mode)
                let eff_iters = if tau >= 0.6 { args.sa_iters * 3 } else { args.sa_iters };
                let eff_temp = if tau >= 0.6 { effective_sa_temp * 2.0 } else { effective_sa_temp };
                info!("  SA τ={tau} k={k} (iters={eff_iters}, temp={eff_temp:.1})");
                if let Some(seed) = args.seed {
                    let sa_seed = seed.wrapping_add(flat_idx as u64 * 7919);
                    let mut sa_rng = rand_chacha::ChaCha8Rng::seed_from_u64(sa_seed);
                    simulated_annealing(
                        solution, tau, &buildings, &candidates, &rtree,
                        eff_iters, eff_temp, args.sa_cooling, vis_table.as_deref(),
                        effective_spu, viz_sender.as_ref(), effective_levy,
                        &mut sa_rng,
                    )
                } else {
                    simulated_annealing(
                        solution, tau, &buildings, &candidates, &rtree,
                        eff_iters, eff_temp, args.sa_cooling, vis_table.as_deref(),
                        effective_spu, viz_sender.as_ref(), effective_levy,
                        &mut rand::thread_rng(),
                    )
                }
            };

            let sa_elapsed = sa_start.elapsed();
            info!("  SA done in {:.1}s, score: {} → {}",
                sa_elapsed.as_secs_f64(), pre_sa_solution.service_score, sa_result.service_score);

            // SA verification guard (skip for large datasets or tight deadline)
            let mut final_solution = sa_result;
            let skip_sa_guard = global_deadline
                .map(|dl| dl.saturating_duration_since(Instant::now()).as_secs() < 30)
                .unwrap_or(false)
                || (use_time_budget && n >= 5000);

            if !skip_sa_guard {
                let pre_sa_verified: usize = (0..n)
                    .filter(|&bid| {
                        compute_coverage_from_set(
                            &pre_sa_solution.antennas, &buildings[bid], &buildings, &rtree,
                        ) >= tau
                    })
                    .count();
                let sa_verified: usize = (0..n)
                    .filter(|&bid| {
                        compute_coverage_from_set(
                            &final_solution.antennas, &buildings[bid], &buildings, &rtree,
                        ) >= tau
                    })
                    .count();
                if pre_sa_verified > sa_verified {
                    info!("  SA regression guard: reverting ({} > {} verified)", pre_sa_verified, sa_verified);
                    final_solution = pre_sa_solution;
                }
            }

            sub_solutions[flat_idx] = Some(final_solution);
        }
    }

    // ========================================================================
    // PHASE 3a: Cross-pollination — extract subsets from larger-k solutions
    // to seed smaller-k sub-problems. For each tau, iterate k values from
    // largest to smallest; if extract_subset beats the current solution, use it.
    // ========================================================================

    let cross_poll_ok = vis_table.is_some() && n < 5000
        && k_values.len() > 1
        && global_deadline.map(|dl| dl.saturating_duration_since(Instant::now()).as_secs() > 15)
            .unwrap_or(true);

    if cross_poll_ok {
        info!("=== Phase 3a: Cross-pollination (larger-k → smaller-k) ===");
        // Sort k values descending so we go from largest to smallest
        let mut k_desc: Vec<(usize, usize)> = k_values.iter().enumerate()
            .map(|(ki, &k)| (ki, k))
            .collect();
        k_desc.sort_by(|a, b| b.1.cmp(&a.1));

        for (tau_idx, &tau) in tau_values.iter().enumerate() {
            // For each pair (larger_k → smaller_k)
            for i in 0..k_desc.len() {
                let (ki_large, k_large) = k_desc[i];
                let large_idx = tau_idx * k_count + ki_large;
                // Clone to satisfy borrow checker (we need to mutate sub_solutions below)
                let large_sol = sub_solutions[large_idx].as_ref().unwrap().clone();

                for j in (i + 1)..k_desc.len() {
                    let (ki_small, k_small) = k_desc[j];
                    let small_idx = tau_idx * k_count + ki_small;
                    let current_score = sub_solutions[small_idx].as_ref().unwrap().service_score;

                    if current_score >= n { continue; }

                    // Deadline check
                    if let Some(dl) = global_deadline {
                        if dl.saturating_duration_since(Instant::now()).as_secs() < 10 {
                            break;
                        }
                    }

                    let subset = extract_subset(
                        &large_sol, k_small, tau, &buildings, &candidates, &rtree,
                        vis_table.as_deref(), effective_spu,
                    );

                    if subset.service_score > current_score {
                        info!("  Cross-pollination: τ={} k={}→k={}: {} → {} (+{})",
                            tau, k_large, k_small, current_score, subset.service_score,
                            subset.service_score - current_score);
                        sub_solutions[small_idx] = Some(subset);
                    }
                }
            }
        }
    }

    // ========================================================================
    // PHASE 3b: Corridor refinement (post-SA, when time remains)
    // Fixes most antennas and re-optimizes small subsets (3 at a time).
    // Runs on sub-problems that aren't perfect yet and only if we have time.
    // ========================================================================

    let corridor_deadline_ok = global_deadline
        .map(|dl| dl.saturating_duration_since(Instant::now()).as_secs() > 15)
        .unwrap_or(false);
    let run_corridor = corridor_deadline_ok && !skip_sa && vis_table.is_some();

    if run_corridor {
        info!("=== Phase 3b: Corridor refinement ===");
        let corridor_size = 3;

        for tau_idx in 0..tau_values.len() {
            for ki in 0..k_count {
                let flat_idx = tau_idx * k_count + ki;
                let tau = tau_values[tau_idx];
                let k = k_values[ki];

                // Deadline check
                if let Some(dl) = global_deadline {
                    let remaining = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                    if remaining < 10.0 {
                        info!("  Corridor: deadline approaching, stopping");
                        break;
                    }
                }

                let solution = sub_solutions[flat_idx].take().unwrap();
                if solution.service_score >= n {
                    sub_solutions[flat_idx] = Some(solution);
                    continue;
                }

                // Allocate time: share remaining time across imperfect sub-problems
                let remaining_subs = (tau_idx * k_count + ki..tau_values.len() * k_count)
                    .filter(|&fi| sub_solutions[fi].as_ref()
                        .map(|s| s.service_score < n).unwrap_or(true))
                    .count()
                    .max(1);
                let remaining_time = global_deadline.unwrap()
                    .saturating_duration_since(Instant::now()).as_secs_f64();
                // Reserve 40% for parallel phase, use up to 30% for corridor
                let corr_budget = (remaining_time * 0.3 / remaining_subs as f64)
                    .max(3.0).min(20.0);
                let corr_deadline = std::cmp::min(
                    Instant::now() + Duration::from_secs_f64(corr_budget),
                    global_deadline.unwrap(),
                );

                timer.start(format!("Corridor τ={tau} k={k}"));
                let pre_score = solution.service_score;
                info!("  Corridor τ={tau} k={k} ({corr_budget:.0}s budget, score={pre_score})");

                let refined = corridor_refinement(
                    solution, tau, &buildings, &candidates, &rtree,
                    corr_deadline, vis_table.as_deref(),
                    effective_spu, corridor_size, viz_sender.as_ref(),
                );

                if refined.service_score > pre_score {
                    info!("  Corridor improved: {} → {} (+{})",
                        pre_score, refined.service_score, refined.service_score - pre_score);
                } else {
                    info!("  Corridor: no improvement (score={})", refined.service_score);
                }

                sub_solutions[flat_idx] = Some(refined);
            }
        }
    }

    // ========================================================================
    // Build results from sub_solutions
    // ========================================================================

    for tau_idx in 0..tau_values.len() {
        for ki in 0..k_count {
            let flat_idx = tau_idx * k_count + ki;
            let tau = tau_values[tau_idx];
            let k = k_values[ki];
            let solution = sub_solutions[flat_idx].as_ref().unwrap().clone();

            let greedy_score = sub_greedy_scores[flat_idx];

            // Verification + rescue pass
            // Skip for large datasets or tight deadlines
            let remaining_secs = global_deadline
                .map(|dl| dl.saturating_duration_since(Instant::now()).as_secs())
                .unwrap_or(999);
            let skip_verification = remaining_secs < 15
                || (use_time_budget && n >= 5000);

            let final_antennas;
            let verified_score;
            let verified_ids;
            if skip_verification {
                verified_ids = solution.serviced_buildings.clone();
                verified_score = solution.service_score;
                final_antennas = solution.antennas.clone();
            } else {
                timer.start(format!("Verify+rescue τ={tau} k={k}"));
                // Run verification rescue: exact verify + targeted antenna
                // adjustment for borderline buildings
                // Cap verification rescue at 60s per sub-problem. The rescue only
                // saves ~1-3 buildings but previously consumed 40+ minutes total.
                // Time is better spent on parallel SA improvement.
                let rescue_cap = std::time::Duration::from_secs(60);
                let rescue_deadline = std::cmp::min(
                    global_deadline.unwrap_or_else(|| Instant::now() + rescue_cap),
                    Instant::now() + rescue_cap,
                );
                let rescued = verification_rescue(
                    solution.clone(), tau, &buildings, &candidates, &rtree,
                    rescue_deadline,
                );
                verified_ids = rescued.serviced_buildings.clone();
                verified_score = rescued.service_score;
                // Critical: serviced_buildings was verified against rescued.antennas
                // (which may include rescue swaps), so the submission must use those
                // antennas — not the pre-rescue ones — or the judge will compute a
                // different set and the SETS will mismatch.
                final_antennas = rescued.antennas.clone();
                // Update solution if rescue improved it
                if rescued.service_score >= solution.service_score {
                    sub_solutions[flat_idx] = Some(rescued);
                }
            }

            phase_scores.push((
                format!("τ={tau} k={k}"),
                greedy_score,
                verified_score,
                Duration::ZERO,
                Duration::ZERO,
            ));

            let serviced_orig_ids: Vec<String> = verified_ids.iter()
                .map(|&idx| original_ids[idx].clone())
                .collect();

            results.push(SubProblemResult {
                tau, k,
                antennas: final_antennas,
                serviced_building_ids: serviced_orig_ids,
            });
        }
    }

    // Write all results after building them
    if use_time_budget {
        io::write_submission_file(&args.output, &results)
            .expect("Failed to write output after quick pass");
        info!("  Wrote submission ({} sub-problems) after quick pass", results.len());
    }

    // ── Parallel improvement pass ────────────────────────────────────────────
    // When time-budget is active and time remains, spawn worker threads that
    // run SA restarts on the sub-problems with the most room for improvement.
    // Skip when vis_table is unavailable (SA is too slow without it on large datasets).
    if use_time_budget && !skip_sa {
        let global_dl = global_deadline.unwrap();
        let remaining = global_dl.saturating_duration_since(Instant::now()).as_secs_f64();

        if remaining > 15.0 && args.adaptive {
            // ── Adaptive parallel search ──────────────────────────────────
            // Run many SA instances with diverse parameters, learn which work
            // best, and iteratively refine. Uses all remaining time.
            timer.start("Adaptive parallel search");
            info!("=== Adaptive parallel search: {:.0}s remaining ===", remaining);

            let n_workers = {
                let cpus = std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(4);
                let reserved = if viz_sender.is_some() { 1 } else { 0 };
                (cpus - reserved).max(1)
            };

            // Identify imperfect sub-problems and distribute time
            let imperfect: Vec<usize> = phase_scores.iter().enumerate()
                .filter(|(_, (_, _, verified, _, _))| *verified < n)
                .map(|(i, _)| i)
                .collect();

            if !imperfect.is_empty() {
                let time_per = remaining / imperfect.len() as f64;
                for &i in &imperfect {
                    let now = Instant::now();
                    if now >= global_dl { break; }
                    let sub_remaining = global_dl.saturating_duration_since(now).as_secs_f64();
                    let sub_budget = time_per.min(sub_remaining).max(10.0);
                    let tau = results[i].tau;
                    let k = results[i].k;
                    let prev_score = results[i].serviced_building_ids.len();

                    // Reconstruct Solution from result
                    let serviced_internal: Vec<usize> = (0..n)
                        .filter(|&bid| results[i].serviced_building_ids.contains(&original_ids[bid]))
                        .collect();
                    let solution = crate::optimizer::Solution {
                        antennas: results[i].antennas.clone(),
                        serviced_buildings: serviced_internal,
                        service_score: prev_score,
                    };

                    info!("  Adaptive search for τ={tau} k={k} ({:.0}s budget, {} workers)", sub_budget, n_workers);
                    let improved = adaptive::adaptive_parallel_search(
                        solution,
                        tau,
                        &buildings,
                        &candidates,
                        &rtree,
                        vis_table.as_deref(),
                        effective_spu,
                        sub_budget,
                        n_workers,
                    );

                    // Update results if improved
                    if improved.service_score > prev_score {
                        info!("  Improved τ={tau} k={k}: {} → {} (+{})",
                            prev_score, improved.service_score,
                            improved.service_score - prev_score);
                        let serviced_orig: Vec<String> = improved.serviced_buildings.iter()
                            .map(|&idx| original_ids[idx].clone())
                            .collect();
                        results[i] = SubProblemResult {
                            tau, k,
                            antennas: improved.antennas,
                            serviced_building_ids: serviced_orig,
                        };
                    }

                    // Periodic file write for crash safety
                    io::write_submission_file(&args.output, &results)
                        .expect("Failed to write adaptive output");
                }
            }
        } else if remaining > 15.0 && (viz_sender.is_some() || args.sequential) {
            // ── Live-viz mode: sequential SA restart loop per sub-problem ──
            // Can't share VizSender across parallel workers, so run sequentially.
            timer.start("Sequential SA (live-viz)");
            info!("=== Sequential SA improvement (live-viz): {:.0}s remaining ===", remaining);

            // Distribute remaining time evenly across sub-problems that aren't at 100%
            let imperfect: Vec<usize> = phase_scores.iter().enumerate()
                .filter(|(_, (_, _, verified, _, _))| *verified < n)
                .map(|(i, _)| i)
                .collect();

            if !imperfect.is_empty() {
                let time_per = remaining / imperfect.len() as f64;
                for &i in &imperfect {
                    let now = Instant::now();
                    if now >= global_dl { break; }
                    let sub_deadline = std::cmp::min(
                        now + Duration::from_secs_f64(time_per),
                        global_dl,
                    );
                    let tau = results[i].tau;
                    let k = results[i].k;
                    let prev_score = results[i].serviced_building_ids.len();
                    let eff_temp = if tau >= 0.6 { effective_sa_temp * 2.0 } else { effective_sa_temp };

                    // Reconstruct Solution from result
                    let serviced_internal: Vec<usize> = (0..n)
                        .filter(|&bid| results[i].serviced_building_ids.contains(&original_ids[bid]))
                        .collect();
                    let solution = crate::optimizer::Solution {
                        antennas: results[i].antennas.clone(),
                        serviced_buildings: serviced_internal,
                        service_score: prev_score,
                    };

                    let improved = if let Some(pop_size) = args.memetic {
                        info!("  Memetic search for τ={tau} k={k} ({:.0}s budget, pop={pop_size}, SA={:.0}s/gen)",
                            time_per, args.mutation_sa);
                        memetic_search(
                            solution, k, tau, &buildings, &candidates, &rtree,
                            sub_deadline, effective_sa_temp, vis_table.as_deref(),
                            effective_spu, effective_levy, pop_size,
                            args.mutation_sa, viz_sender.as_ref(),
                        )
                    } else if let Some(sa_secs) = args.iterated_greedy {
                        info!("  Iterated greedy for τ={tau} k={k} ({:.0}s budget, SA={sa_secs:.0}s/iter)", time_per);
                        iterated_greedy(
                            solution, k, tau, &buildings, &candidates, &rtree,
                            sub_deadline, effective_sa_temp, vis_table.as_deref(),
                            effective_spu, sa_secs, effective_levy,
                            viz_sender.as_ref(),
                        )
                    } else if let Some(corr_size) = args.corridor {
                        info!("  Corridor refinement for τ={tau} k={k} ({:.0}s budget, size={})", time_per, corr_size);
                        corridor_refinement(
                            solution, tau, &buildings, &candidates, &rtree,
                            sub_deadline, vis_table.as_deref(),
                            effective_spu, corr_size, viz_sender.as_ref(),
                        )
                    } else {
                        info!("  SA restart loop for τ={tau} k={k} ({:.0}s budget)", time_per);
                        sa_restart_loop(
                            solution, tau, &buildings, &candidates, &rtree,
                            sub_deadline, eff_temp, vis_table.as_deref(),
                            effective_spu, viz_sender.as_ref(), restart_strategy,
                            effective_levy,
                        )
                    };

                    // Update results if improved
                    if improved.service_score > prev_score {
                        info!("  Improved τ={tau} k={k}: {} → {}",
                            prev_score, improved.service_score);
                        let serviced_orig: Vec<String> = improved.serviced_buildings.iter()
                            .map(|&idx| original_ids[idx].clone())
                            .collect();
                        results[i] = SubProblemResult {
                            tau, k,
                            antennas: improved.antennas,
                            serviced_building_ids: serviced_orig,
                        };
                    }
                }
            }
        } else if remaining > 15.0 {
            timer.start("Parallel improvement");
            info!("=== Parallel improvement phase: {:.0}s remaining ===", remaining);

            // Build the scheduler with results from the quick pass
            let sched = Arc::new(Scheduler::new(global_dl));
            // We need to reconstruct Solution objects from results + phase_scores.
            // The quick-pass results are stored in `results` and `phase_scores`.
            for (i, result) in results.iter().enumerate() {
                let (_, greedy_score, verified_score, _, _) = &phase_scores[i];
                // Reconstruct a Solution from the result. The serviced_buildings
                // need internal indices, not original IDs.
                let serviced_internal: Vec<usize> = (0..n)
                    .filter(|&bid| {
                        let orig_id = &original_ids[bid];
                        result.serviced_building_ids.contains(orig_id)
                    })
                    .collect();
                let solution = crate::optimizer::Solution {
                    antennas: result.antennas.clone(),
                    serviced_buildings: serviced_internal.clone(),
                    service_score: *verified_score,
                };
                sched.add_sub_problem(SubProblemState {
                    tau: result.tau,
                    k: result.k,
                    best_solution: solution,
                    best_score: *verified_score,
                    n_buildings: n,
                    restarts_since_improvement: 0,
                    total_restarts: 0,
                    original_ids: original_ids.clone(),
                    greedy_score: *greedy_score,
                });
            }

            // Initial cross-pollination: extract subsets from larger-k solutions
            // to seed smaller-k sub-problems before workers start.
            // Skip for large datasets (extract_subset is O(k*n*samples) per call).
            if n < 5000 {
                let states = sched.states.lock().unwrap();
                let snapshots: Vec<(f64, usize, crate::optimizer::Solution, usize)> = states
                    .iter()
                    .map(|s| (s.tau, s.k, s.best_solution.clone(), s.best_score))
                    .collect();
                drop(states);

                for &(tau, k_large, ref sol, _score) in &snapshots {
                    if Instant::now() >= global_dl { break; }
                    let targets = sched.cross_pollinate_targets(tau, k_large);
                    for (target_idx, target_k, current_score) in targets {
                        if Instant::now() >= global_dl { break; }
                        let subset = extract_subset(
                            sol, target_k, tau, &buildings, &candidates, &rtree,
                            vis_table.as_deref(), effective_spu,
                        );
                        if subset.service_score > current_score {
                            info!("  Cross-pollination: τ={} k={}→k={}: {} → {} (+{})",
                                tau, k_large, target_k, current_score, subset.service_score,
                                subset.service_score - current_score);
                            sched.report(target_idx, subset);
                        }
                    }
                }
            } else {
                info!("  Skipping initial cross-pollination (n={} >= 5000)", n);
            }
            sched.print_progress();

            // Wrap shared data in Arc for thread-safe access
            let buildings_arc = Arc::new(buildings.clone());
            let candidates_arc = Arc::new(candidates.clone());
            let rtree_arc = Arc::new(rtree.clone());
            let vis_table_arc: &Option<Arc<VisibilityTable>> = &vis_table;

            let n_cpus = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(4);
            // Cap workers: too many threads thrash cache on shared vis_table,
            // dropping iteration rate from ~500/s to ~70/s. Fewer workers with
            // higher throughput each is more effective.
            let active_subs = {
                let states = sched.states.lock().unwrap();
                states.iter().filter(|s| s.best_score < s.n_buildings).count()
            };
            // Reserve 1 core for live-viz SSE + rendering when --live-viz is active
            let reserved = if viz_sender.is_some() { 1 } else { 0 };
            let n_workers = (n_cpus - reserved).max(1).min(8).min(active_subs.max(1));
            info!("  Spawning {} worker threads ({} CPUs, {} active sub-problems{})",
                n_workers, n_cpus, active_subs,
                if reserved > 0 { ", 1 reserved for live-viz" } else { "" });

            let output_path = Arc::new(args.output.clone());

            let mut handles = Vec::new();
            let cli_seed = args.seed;
            let use_gpu = args.gpu;
            let is_tiled = n >= effective_tile_threshold;
            for worker_id in 0..n_workers {
                let sched = Arc::clone(&sched);
                let bldgs = Arc::clone(&buildings_arc);
                let cands = Arc::clone(&candidates_arc);
                let rt = Arc::clone(&rtree_arc);
                let vt = vis_table_arc.as_ref().map(|v| Arc::clone(v));
                let sa_temp = effective_sa_temp;
                let greedy_spu = effective_spu;
                let levy_scale = effective_levy;
                let lahc = effective_lahc;
                let output = Arc::clone(&output_path);

                handles.push(std::thread::spawn(move || {
                    // For deterministic mode, use ChaCha8Rng per worker.
                    // ChaCha8Rng is Send-safe; thread_rng is not, but is created inside thread.
                    let mut seeded_rng_opt = cli_seed.map(|seed|
                        rand_chacha::ChaCha8Rng::seed_from_u64(
                            seed.wrapping_add(worker_id as u64 * 100_003)
                        )
                    );
                    let mut thread_rng_val = rand::thread_rng();
                    // Both ChaCha8Rng and ThreadRng implement Rng; pick one mutably.
                    let mut rng: &mut dyn rand::RngCore = match seeded_rng_opt {
                        Some(ref mut r) => r,
                        None => &mut thread_rng_val,
                    };
                    let mut phases_run = 0u32;

                    loop {
                        let (idx, solution, tau, k) = match sched.pick_next() {
                            Some(x) => x,
                            None => break,
                        };
                        let phase_deadline = sched.phase_deadline();

                        // Choose restart strategy:
                        // For tiled datasets, skip GRASP/perturb (they need the full
                        // global vis_table, not available in the parallel phase).
                        // For monolithic (<= tile_threshold), use GRASP/perturb restarts.
                        let start_solution = if is_tiled || phases_run == 0 {
                            solution
                        } else {
                            use rand::Rng;
                            let roll: f64 = rng.gen();
                            if roll < 0.6 {
                                let frac = 0.1 + rng.gen::<f64>() * 0.1;
                                perturb_solution(
                                    &solution, frac, tau, &bldgs, &cands, &rt,
                                    greedy_spu, vt.as_deref(), &mut rng,
                                )
                            } else {
                                grasp_construction(
                                    k, tau, &bldgs, &cands, &rt,
                                    greedy_spu, 0.3, &mut rng, vt.as_deref(),
                                    Some(phase_deadline),
                                )
                            }
                        };

                        // Skip if already perfect
                        if start_solution.service_score >= bldgs.len() {
                            sched.report(idx, start_solution);
                            continue;
                        }

                        let eff_temp = if tau >= 0.6 { sa_temp * 2.0 } else { sa_temp };

                        // Worker 0 uses GPU SA when available; other workers use CPU SA
                        #[cfg(feature = "cuda")]
                        let result = if worker_id == 0 && use_gpu && vt.is_some() {
                            crate::gpu_sa::simulated_annealing_timed_gpu(
                                start_solution, tau, &bldgs, &cands, &rt,
                                phase_deadline, eff_temp, vt.as_ref().unwrap(), greedy_spu,
                            )
                        } else if let Some(seed) = cli_seed {
                            let phase_seed = seed
                                .wrapping_add(worker_id as u64 * 100_003)
                                .wrapping_add(phases_run as u64 * 31);
                            simulated_annealing_timed_seeded(
                                start_solution, tau, &bldgs, &cands, &rt,
                                phase_deadline, eff_temp, vt.as_deref(), greedy_spu,
                                levy_scale, phase_seed,
                            )
                        } else {
                            simulated_annealing_timed(
                                start_solution, tau, &bldgs, &cands, &rt,
                                phase_deadline, eff_temp, vt.as_deref(), greedy_spu,
                                None, levy_scale, lahc,
                            )
                        };
                        #[cfg(not(feature = "cuda"))]
                        let result = if let Some(seed) = cli_seed {
                            let phase_seed = seed
                                .wrapping_add(worker_id as u64 * 100_003)
                                .wrapping_add(phases_run as u64 * 31);
                            simulated_annealing_timed_seeded(
                                start_solution, tau, &bldgs, &cands, &rt,
                                phase_deadline, eff_temp, vt.as_deref(), greedy_spu,
                                levy_scale, phase_seed,
                            )
                        } else {
                            simulated_annealing_timed(
                                start_solution, tau, &bldgs, &cands, &rt,
                                phase_deadline, eff_temp, vt.as_deref(), greedy_spu,
                                None, levy_scale, lahc,
                            )
                        };

                        let improved = sched.report(idx, result.clone());
                        phases_run += 1;

                        // Cross-pollination: if this solution improved, extract
                        // subsets for same-tau, smaller-k sub-problems.
                        // Skip for large datasets where extract_subset is too slow.
                        if improved && bldgs.len() < 5000 {
                            let targets = sched.cross_pollinate_targets(tau, k);
                            for (target_idx, target_k, current_score) in targets {
                                let subset = extract_subset(
                                    &result, target_k, tau, &bldgs, &cands, &rt,
                                    vt.as_deref(), greedy_spu,
                                );
                                if subset.service_score > current_score {
                                    info!("  Cross-pollination: τ={} k={}→k={}: {} → {} (+{})",
                                        tau, k, target_k, current_score, subset.service_score,
                                        subset.service_score - current_score);
                                    sched.report(target_idx, subset);
                                }
                            }
                        }

                        // Periodic file write (only worker 0 to avoid contention)
                        if worker_id == 0 && phases_run % 2 == 0 {
                            let results = sched.collect_results();
                            if let Err(e) = io::write_submission_file(&output, &results) {
                                info!("  Warning: failed to write periodic output: {}", e);
                            }
                        }
                    }

                    info!("  Worker {} finished: {} phases completed", worker_id, phases_run);
                    phases_run
                }));
            }

            // Progress reporting + periodic writes from main thread
            let mut last_progress = Instant::now();
            let progress_interval = Duration::from_secs(30);
            loop {
                // Sleep in short intervals so we don't overshoot the deadline
                std::thread::sleep(Duration::from_secs(2));
                let now = Instant::now();
                if now >= global_dl {
                    break;
                }
                // Check if all workers are done (all sub-problems at 100%)
                if handles.iter().all(|h| h.is_finished()) {
                    break;
                }
                if now.duration_since(last_progress) >= progress_interval {
                    sched.print_progress();
                    last_progress = now;
                    // Periodic file write
                    let sched_results = sched.collect_results();
                    if let Err(e) = io::write_submission_file(&args.output, &sched_results) {
                        info!("  Warning: failed to write periodic output: {}", e);
                    }
                }
            }

            // Join all workers
            let mut total_phases = 0u32;
            for handle in handles {
                total_phases += handle.join().unwrap_or(0);
            }
            info!("  Parallel phase complete: {} total SA phases across all workers", total_phases);

            // Collect final results from the scheduler
            results = sched.collect_results();

            // Update phase_scores for the summary report
            {
                let states = sched.states.lock().unwrap();
                phase_scores.clear();
                for s in states.iter() {
                    phase_scores.push((
                        format!("τ={} k={}", s.tau, s.k),
                        s.greedy_score,
                        s.best_score,
                        Duration::ZERO, // greedy elapsed not tracked per sub-problem here
                        Duration::ZERO,
                    ));
                }
            }

            timer.finish();
        } else {
            info!("  Skipping parallel phase — only {:.0}s remaining", remaining);
        }
    }

    } // end else (non-tiled path)

    // ── Monotonicity enforcement ────────────────────────────────────────────
    // For each τ, ensure score(k_large) >= score(k_small). If a larger-k
    // solution scores lower, extend the smaller-k solution to k_large antennas.
    //
    // For the tiled path (n >= TILE_THRESHOLD): use a lightweight approach
    // that just copies the better solution without expensive extend_solution.
    timer.start("Monotonicity enforcement");
    for &tau in &tau_values {
        // Collect indices of results for this tau, sorted by k ascending
        let mut tau_indices: Vec<usize> = results.iter().enumerate()
            .filter(|(_, r)| (r.tau - tau).abs() < 1e-9)
            .map(|(i, _)| i)
            .collect();
        tau_indices.sort_by_key(|&i| results[i].k);

        // Track the best score seen so far (from smaller k values)
        let mut best_score_so_far = 0usize;
        let mut best_idx_so_far: Option<usize> = None;

        for &idx in &tau_indices {
            let current_score = results[idx].serviced_building_ids.len();
            if current_score < best_score_so_far {
                // Monotonicity violation: larger k scores lower than smaller k.
                let source_idx = best_idx_so_far.unwrap();
                let target_k = results[idx].k;

                if n >= TILE_THRESHOLD {
                    // Lightweight fix: just copy the smaller-k solution's results.
                    // We can't extend easily without global candidates/vis_table.
                    info!("  Monotonicity fix (tiled): τ={} k={} scored {} < k={} scored {} — copying smaller-k solution",
                        tau, target_k, current_score,
                        results[source_idx].k, best_score_so_far);
                    results[idx] = SubProblemResult {
                        tau, k: target_k,
                        antennas: results[source_idx].antennas.clone(),
                        serviced_building_ids: results[source_idx].serviced_building_ids.clone(),
                    };
                    if best_score_so_far > best_score_so_far {
                        // This condition is always false; keep tracking
                    }
                    continue;
                }

                let source_antennas = &results[source_idx].antennas;

                info!("  Monotonicity fix: τ={} k={} scored {} < k={} scored {} — extending smaller-k solution",
                    tau, target_k, current_score,
                    results[source_idx].k, best_score_so_far);

                // Build a Solution from the source result
                let source_serviced: Vec<usize> = (0..n)
                    .filter(|&bid| results[source_idx].serviced_building_ids.contains(&original_ids[bid]))
                    .collect();
                let source_solution = crate::optimizer::Solution {
                    antennas: source_antennas.clone(),
                    serviced_buildings: source_serviced,
                    service_score: best_score_so_far,
                };

                let extended = extend_solution(
                    &source_solution, target_k, tau,
                    &buildings, &candidates, &rtree,
                    vis_table.as_deref(), effective_spu,
                );

                let new_score = extended.service_score;
                info!("    Extended solution: {} antennas, score = {} (was {})",
                    extended.antennas.len(), new_score, current_score);

                // Update the result
                let serviced_orig: Vec<String> = extended.serviced_buildings.iter()
                    .map(|&bid| original_ids[bid].clone())
                    .collect();
                results[idx] = SubProblemResult {
                    tau, k: target_k,
                    antennas: extended.antennas,
                    serviced_building_ids: serviced_orig,
                };

                // Update phase_scores if present
                if let Some(ps) = phase_scores.iter_mut().find(|(label, _, _, _, _)| {
                    label.contains(&format!("τ={tau}")) && label.contains(&format!("k={target_k}"))
                }) {
                    ps.2 = new_score;
                }

                if new_score > best_score_so_far {
                    best_score_so_far = new_score;
                    best_idx_so_far = Some(idx);
                }
            } else {
                best_score_so_far = current_score;
                best_idx_so_far = Some(idx);
            }
        }
    }
    timer.finish();

    // ── Pad solutions to exactly k antennas ─────────────────────────────────
    // The spec requires exactly k antenna coordinates. Greedy may stop early
    // when 100% coverage is achieved, leaving fewer than k antennas. Pad by
    // adding unused building perimeter points (doesn't affect score).
    for result in &mut results {
        if result.antennas.len() < result.k {
            let deficit = result.k - result.antennas.len();
            info!("  Padding τ={} k={}: {} → {} antennas (+{} filler)",
                result.tau, result.k, result.antennas.len(), result.k, deficit);
            let existing: std::collections::HashSet<u64> = result.antennas.iter()
                .map(|p| {
                    let xb = p.x.to_bits();
                    let yb = p.y.to_bits();
                    xb ^ yb.rotate_left(32)
                })
                .collect();
            let mut added = 0usize;
            'outer: for bld in &buildings {
                for edge in bld.edges() {
                    let len = edge.length();
                    if len < 1e-9 { continue; }
                    let n_samples = ((len / 5.0).ceil() as usize).max(1);
                    for i in 0..n_samples {
                        let t = (i as f64 + 0.5) / n_samples as f64;
                        let pt = edge.at(t);
                        let hash = pt.x.to_bits() ^ pt.y.to_bits().rotate_left(32);
                        if !existing.contains(&hash) {
                            result.antennas.push(pt);
                            added += 1;
                            if added >= deficit { break 'outer; }
                        }
                    }
                }
            }
        }
    }

    // ── Final pass: exact-verify each sub-problem's serviced set ──────────
    // The submission's serviced_building_ids must match exactly what the
    // judge will compute via compute_coverage_from_set_exact. Multiple code
    // paths (verification rescue, parallel SA workers, scheduler, tiled
    // per-tile sampling, cross-tile verification) populate this list using
    // either sampled coverage (~0.1m resolution) or partial exact verification
    // restricted to a subset of buildings — and the resulting set can
    // disagree with the judge's exact verification by surprising margins.
    //
    // On the official sample dataset (12860 buildings, tiled path), the
    // tiled solver was reporting 387 serviced for τ=0.5 k=50 while the
    // verify binary independently computed 558 — we were under-claiming
    // by 171 buildings (+44%) because the tiled per-tile + cross-tile
    // checks missed buildings serviced by antennas in non-adjacent tiles.
    //
    // Re-verify here, just before writing, so the submission file is always
    // self-consistent with the judge's view. The cap is loose enough to
    // cover the realistic competition range (Rayon-parallel verification
    // of 100K buildings is ~30s, which is acceptable per sub-problem). At
    // ≥100K we skip — this is the tiled-on-sparse-large case where score
    // is k/n-bounded anyway.
    // For n >= 100K, use a cheap sampled-only rescue (no exact borderline check)
    // so serviced_building_ids gets populated — otherwise the tiled path leaves it
    // empty (best_round_serviced = Vec::new() when skip_per_round_rescue) and
    // the submission reports zero serviced.
    if n >= 100_000 {
        timer.start("Final sampled rescue (100K+ cheap path)");
        info!("Final sampled rescue (n={} >= 100K) of all {} sub-problem submissions", n, results.len());
        let cheap_range = (bbox_diag / 4.0).min(500.0);
        // Lower SPU than the SA path (RESCUE_SPU=0.5) — 100K+ only needs a
        // final serviced list, not score accuracy for SA decisions.
        let cheap_spu: f64 = 0.25;
        results.par_iter_mut().for_each(|result| {
            let (_score, serviced) = crate::optimizer::rescue_with_borderline_exact(
                &result.antennas, result.tau, &buildings, &rtree,
                cheap_spu, 0.0, Some(cheap_range),  // borderline_radius=0 → no exact pass
            );
            let serviced_orig: Vec<String> = serviced.iter()
                .map(|&idx| original_ids[idx].clone())
                .collect();
            result.serviced_building_ids = serviced_orig;
        });
        timer.finish();
    } else if n < 100_000 {
        timer.start("Final verification (borderline rescue)");
        info!("Final verification (borderline rescue) of all {} sub-problem submissions", results.len());
        // Replaced the per-(sub-problem × building) full-exact loop with
        // the borderline-aware rescue introduced for target #1: sampled
        // coverage identifies buildings whose perimeter coverage is far
        // from τ (cheap fast path); only buildings within `borderline_radius`
        // of τ are exact-checked.  On the sample dataset this drops the
        // verify pass from ~20 min to ~1-2 min, at the cost of ~0.04%
        // claim accuracy compared to full exact (one Δ=15 sub-problem out
        // of 9 in the target1_v4 baseline).  The R-tree antenna filter
        // (bbox_diag/4) is preserved inside `rescue_with_borderline_exact`.
        // Cap at 1800m universally: catches the competition sample's
        // bbox_diag/4 = 1625m (no change there), bounds larger datasets to
        // avoid the verification latency cliff observed on synthetic 25k
        // (bbox_diag/4 = 2275m caused 2200s verify, 26x the 12860 case).
        // 1800m covers realistic max-LOS for ~40m urban buildings with
        // margin. See docs/scalability_robustness.md.
        let max_verify_range = (bbox_diag / 4.0).min(1800.0);
        results.par_iter_mut().for_each(|result| {
            let (_score, serviced) = crate::optimizer::rescue_with_borderline_exact(
                &result.antennas, result.tau, &buildings, &rtree,
                RESCUE_SPU, RESCUE_BORDERLINE_RADIUS, Some(max_verify_range),
            );
            let serviced_orig: Vec<String> = serviced.iter()
                .map(|&idx| original_ids[idx].clone())
                .collect();
            let old_count = result.serviced_building_ids.len();
            let new_count = serviced_orig.len();
            if new_count != old_count {
                info!(
                    "  τ={} k={}: serviced {} → {} (Δ {})",
                    result.tau, result.k, old_count, new_count,
                    new_count as i64 - old_count as i64,
                );
            }
            result.serviced_building_ids = serviced_orig;
        });
        timer.finish();

        // ── Cross-tile audit (--audit-cross-tile) ────────────────────────
        // Re-run the rescue with no antenna range limit. Any building it
        // catches that the bbox_diag/4 rescue missed is one that's serviced
        // by an antenna far outside the per-building filter window — i.e.
        // cross-tile coverage that the spatial filter is hiding.  On the
        // sample dataset bbox_diag/4 ≈ 1625m, far larger than any antenna's
        // realistic service range, so the audit is expected to report 0.
        // Runs only when --audit-cross-tile is set.
        if args.audit_cross_tile {
            timer.start("Cross-tile audit");
            info!("Cross-tile audit: re-running rescue with unbounded antenna range");
            let mut audit_total_extra = 0i64;
            for result in results.iter() {
                let (audit_score, audit_serviced) = crate::optimizer::rescue_with_borderline_exact(
                    &result.antennas, result.tau, &buildings, &rtree,
                    RESCUE_SPU, RESCUE_BORDERLINE_RADIUS, None,
                );
                let extra = audit_score as i64 - result.serviced_building_ids.len() as i64;
                audit_total_extra += extra;
                if extra > 0 {
                    let claimed: std::collections::HashSet<&str> = result.serviced_building_ids
                        .iter().map(|s| s.as_str()).collect();
                    let extra_buildings: Vec<usize> = audit_serviced.iter()
                        .filter(|&&bid| !claimed.contains(original_ids[bid].as_str()))
                        .copied()
                        .take(5)
                        .collect();
                    info!(
                        "  AUDIT τ={} k={}: bounded={} unbounded={} Δ={:+}, sample missed bids={:?}",
                        result.tau, result.k,
                        result.serviced_building_ids.len(), audit_score, extra,
                        extra_buildings,
                    );
                } else {
                    info!(
                        "  AUDIT τ={} k={}: bounded={} unbounded={} Δ={:+}",
                        result.tau, result.k,
                        result.serviced_building_ids.len(), audit_score, extra,
                    );
                }
            }
            info!(
                "Cross-tile audit complete: total extra buildings under unbounded rescue = {:+}",
                audit_total_extra,
            );
            timer.finish();
        }
    }

    // ── Write final submission ────────────────────────────────────────────────
    timer.start("Write output");
    info!("Writing final submission to {:?}", args.output);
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

    // Machine-parseable result lines (used by autoresearch/benchmark.sh)
    for r in &results {
        println!("RESULT tau={} k={} final={} n={}", r.tau, r.k, r.serviced_building_ids.len(), n);
    }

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
