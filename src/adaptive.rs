//! Adaptive parallel search with parameter learning.
//!
//! Instead of running the solver once with fixed parameters, this module runs
//! many parallel instances with diverse configurations, learns which configurations
//! work best, and iteratively refines. It uses ALL available time by running
//! progressively more focused searches.
//!
//! Design:
//! - Round 0: short exploration with diverse configs (different SA temps, levy scales, seeds)
//! - Round 1+: evolve configs — keep top 25% as "elite", spawn mutated variants, add fresh randoms
//! - Each round uses a longer time budget than the previous one
//! - Best solution across all rounds/configs is the final answer

use crate::geometry::{Polygon, PolygonEnvelope};
use crate::optimizer::{
    simulated_annealing_timed_seeded, Candidate, Solution,
};
use crate::precompute::VisibilityTable;
use log::info;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rstar::RTree;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// ---------------------------------------------------------------------------
// SolverConfig — parameterizes one SA run
// ---------------------------------------------------------------------------

/// Configuration for a single SA run within the adaptive search.
#[derive(Clone, Debug)]
pub struct SolverConfig {
    /// Random seed for deterministic SA behavior.
    pub seed: u64,
    /// SA initial temperature.
    pub sa_temp: f64,
    /// Levy flight scale fraction (of bounding box diagonal).
    pub levy_scale: f64,
}

impl SolverConfig {
    /// Create a config with the given parameters.
    pub fn new(seed: u64, sa_temp: f64, levy_scale: f64) -> Self {
        Self { seed, sa_temp, levy_scale }
    }
}

// ---------------------------------------------------------------------------
// Config generation and evolution
// ---------------------------------------------------------------------------

/// Generate initial diverse configs for the first round.
fn generate_initial_configs(n: usize, base_seed: u64) -> Vec<SolverConfig> {
    let temps = [2.0, 5.0, 8.0, 10.0, 15.0, 20.0];
    let levy_scales = [0.05, 0.08, 0.1, 0.15, 0.2, 0.25];

    let mut configs = Vec::with_capacity(n);
    let mut rng = ChaCha8Rng::seed_from_u64(base_seed);

    for i in 0..n {
        let temp = temps[i % temps.len()];
        let levy = levy_scales[i % levy_scales.len()];
        let seed = rng.next_u64();
        configs.push(SolverConfig::new(seed, temp, levy));
    }

    configs
}

/// Evolve configs based on results: keep top performers, mutate them, add fresh exploration.
fn evolve_configs(
    results: &[(SolverConfig, usize)],  // (config, score)
    n: usize,
    rng: &mut impl Rng,
    high_tau: bool,
) -> Vec<SolverConfig> {
    if results.is_empty() {
        return generate_initial_configs(n, rng.next_u64());
    }

    // Sort by score descending
    let mut sorted: Vec<(SolverConfig, usize)> = results.to_vec();
    sorted.sort_by(|a, b| b.1.cmp(&a.1));

    let n_elite = (n / 4).max(1);  // top 25%
    let n_fresh = (n / 10).max(1); // 10% exploration
    let n_mutated = n.saturating_sub(n_elite).saturating_sub(n_fresh);

    let mut configs = Vec::with_capacity(n);

    // Keep elite configs (with new seeds)
    for i in 0..n_elite.min(sorted.len()) {
        let mut elite = sorted[i].0.clone();
        elite.seed = rng.next_u64();
        configs.push(elite);
    }

    // Mutate elite configs: +-20% on each parameter
    let elite_pool: Vec<&SolverConfig> = sorted[..n_elite.min(sorted.len())]
        .iter()
        .map(|(c, _)| c)
        .collect();

    for _ in 0..n_mutated {
        let parent = elite_pool[rng.gen_range(0..elite_pool.len())];
        let mut child = parent.clone();
        child.seed = rng.next_u64();

        // Mutate temperature: +-30%
        let temp_factor = 1.0 + (rng.gen::<f64>() - 0.5) * 0.6;
        child.sa_temp = (child.sa_temp * temp_factor).max(0.5).min(50.0);

        // Mutate levy scale: +-30%
        let levy_factor = 1.0 + (rng.gen::<f64>() - 0.5) * 0.6;
        child.levy_scale = (child.levy_scale * levy_factor).max(0.01).min(0.5);

        // For high tau, bias toward higher temperatures
        if high_tau && rng.gen::<f64>() < 0.3 {
            child.sa_temp = child.sa_temp.max(8.0);
        }

        configs.push(child);
    }

    // Fresh random exploration configs
    for _ in 0..n_fresh {
        let sa_temp = 1.0 + rng.gen::<f64>() * 25.0; // 1.0 - 26.0
        let levy = 0.02 + rng.gen::<f64>() * 0.28;    // 0.02 - 0.30
        configs.push(SolverConfig::new(rng.next_u64(), sa_temp, levy));
    }

    // Pad if needed
    while configs.len() < n {
        let sa_temp = 2.0 + rng.gen::<f64>() * 18.0;
        let levy = 0.05 + rng.gen::<f64>() * 0.20;
        configs.push(SolverConfig::new(rng.next_u64(), sa_temp, levy));
    }

    configs.truncate(n);
    configs
}

/// Compute the time budget for a single round.
///
/// Round budgets increase geometrically:
/// - Round 0: 15s per worker
/// - Round 1: 30s per worker
/// - Round 2: 60s per worker
/// - Round 3+: 120s per worker
///
/// Never exceed remaining_time / 2 (always save time for more rounds).
fn compute_round_budget(round: usize, remaining_secs: f64) -> f64 {
    let base: f64 = match round {
        0 => 15.0,
        1 => 30.0,
        2 => 60.0,
        _ => 120.0,
    };
    // Never use more than half the remaining time
    base.min(remaining_secs / 2.0).max(5.0)
}

// ---------------------------------------------------------------------------
// Adaptive parallel search — main entry point
// ---------------------------------------------------------------------------

/// Run adaptive parallel search with parameter learning.
///
/// Takes a starting solution (typically from greedy+GRASP+backtracking) and
/// runs multiple SA instances with diverse configurations in parallel. After
/// each round, the best-performing configs are evolved (top 25% kept, rest
/// mutated or replaced with fresh exploration).
///
/// Returns the best solution found across all rounds.
pub fn adaptive_parallel_search(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    total_budget_secs: f64,
    n_workers: usize,
) -> Solution {
    let start_time = Instant::now();
    let n_buildings = buildings.len();
    let high_tau = tau >= 0.6;

    // Use at least 4 configs, up to n_workers
    let n_configs = n_workers.max(4);

    info!(
        "Adaptive search: tau={}, k={}, budget={:.0}s, workers={}, configs={}",
        tau, initial.antennas.len(), total_budget_secs, n_workers, n_configs,
    );

    let mut master_rng = ChaCha8Rng::seed_from_u64(42);
    let mut configs = generate_initial_configs(n_configs, master_rng.next_u64());
    let mut best_solution = initial.clone();
    let mut round = 0usize;
    let global_best_score = AtomicUsize::new(best_solution.service_score);

    while start_time.elapsed().as_secs_f64() < total_budget_secs * 0.95 {
        let elapsed = start_time.elapsed().as_secs_f64();
        let remaining = total_budget_secs - elapsed;

        if remaining < 8.0 {
            info!("  Adaptive: only {:.1}s remaining, stopping", remaining);
            break;
        }

        let round_budget = compute_round_budget(round, remaining);

        info!(
            "  Adaptive round {}: {} configs, {:.0}s/worker, best={}/{}, elapsed={:.0}s",
            round, configs.len(), round_budget, best_solution.service_score, n_buildings,
            elapsed,
        );

        // Run all configs in parallel
        let deadline = Instant::now() + std::time::Duration::from_secs_f64(round_budget);

        let results: Vec<(SolverConfig, Solution)> = configs.par_iter().map(|cfg| {
            // Each worker gets a seeded RNG derived from the config seed
            let eff_temp = if high_tau { cfg.sa_temp * 2.0 } else { cfg.sa_temp };

            let sol = simulated_annealing_timed_seeded(
                initial.clone(),
                tau,
                buildings,
                candidates,
                rtree,
                deadline,
                eff_temp,
                vis_table,
                samples_per_unit,
                cfg.levy_scale,
                cfg.seed,
            );

            (cfg.clone(), sol)
        }).collect();

        // Collect scores and update best
        let mut round_results: Vec<(SolverConfig, usize)> = Vec::with_capacity(results.len());
        for (cfg, sol) in &results {
            round_results.push((cfg.clone(), sol.service_score));
            if sol.service_score > global_best_score.load(Ordering::Relaxed) {
                global_best_score.store(sol.service_score, Ordering::Relaxed);
            }
        }

        // Find the best solution from this round
        let round_best = results.into_iter()
            .max_by_key(|(_, sol)| sol.service_score)
            .map(|(_, sol)| sol);

        if let Some(rb) = round_best {
            if rb.service_score > best_solution.service_score {
                info!(
                    "  Adaptive round {}: improved {} -> {} (+{})",
                    round, best_solution.service_score, rb.service_score,
                    rb.service_score - best_solution.service_score,
                );
                best_solution = rb;
            }
        }

        // Log config performance for this round
        let mut sorted_results = round_results.clone();
        sorted_results.sort_by(|a, b| b.1.cmp(&a.1));
        if let Some((best_cfg, best_score)) = sorted_results.first() {
            info!(
                "  Adaptive round {} best config: temp={:.1}, levy={:.3}, score={}",
                round, best_cfg.sa_temp, best_cfg.levy_scale, best_score,
            );
        }
        if sorted_results.len() > 1 {
            if let Some((worst_cfg, worst_score)) = sorted_results.last() {
                info!(
                    "  Adaptive round {} worst config: temp={:.1}, levy={:.3}, score={}",
                    round, worst_cfg.sa_temp, worst_cfg.levy_scale, worst_score,
                );
            }
        }

        // Early exit if perfect
        if best_solution.service_score >= n_buildings {
            info!("  Adaptive: all {} buildings serviced, stopping early", n_buildings);
            break;
        }

        // Evolve configs for next round
        configs = evolve_configs(&round_results, n_configs, &mut master_rng, high_tau);
        round += 1;
    }

    let total_elapsed = start_time.elapsed().as_secs_f64();
    info!(
        "Adaptive search complete: {} rounds, best={}/{} ({:.1}%), {:.1}s total",
        round, best_solution.service_score, n_buildings,
        best_solution.service_score as f64 / n_buildings as f64 * 100.0,
        total_elapsed,
    );

    best_solution
}
