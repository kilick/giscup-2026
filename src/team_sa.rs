//! CPU + GPU team simulated annealing.
//!
//! Runs CPU and GPU SA concurrently on the same cell with periodic
//! best-state exchange. After each phase (`phase_secs`), both threads
//! check the shared global-best and restart from it if a peer found
//! better.
//!
//! The intent: GPU's batch=64 broad exploration and CPU's deeper
//! sequential exploitation reach different basins. Phase-sync lets
//! each engine BUILD UPON the other's progress — when one engine
//! finds a better basin, the other resumes search from that basin.
//! Different from per-cell merge (which picks one engine's full run);
//! this lets the engines hand off mid-cell.
//!
//! Validated finding (PR #99 GPU bake-off): GPU dominates τ=0.25
//! cells, CPU dominates τ=0.5 k=1000 + τ=0.75 k=500. With team SA,
//! the engine that finds a better basin first hands its solution to
//! the other for further refinement.

use crate::geometry::{Polygon, PolygonEnvelope};
use crate::optimizer::{simulated_annealing_timed, Candidate, Solution};
use crate::precompute::VisibilityTable;
use log::info;
use rstar::RTree;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Run CPU and GPU SA concurrently on the same cell with periodic
/// best-state exchange. Returns the best solution found.
///
/// `phase_secs` controls sync frequency. 30s is a reasonable default —
/// too short and threads thrash on shared state / GPU re-init; too long
/// and a stuck thread wastes budget before catching up.
#[cfg(feature = "cuda")]
pub fn team_sa_timed(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: &VisibilityTable,
    samples_per_unit: f64,
    levy_scale_frac: f64,
    phase_secs: f64,
) -> Solution {
    if initial.antennas.is_empty() || candidates.is_empty() {
        return initial;
    }

    let total_budget = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
    info!(
        "  Team SA τ={tau} k={} starting (budget={:.0}s, phase={:.0}s)",
        initial.antennas.len(), total_budget, phase_secs,
    );

    let shared_best: Arc<Mutex<Solution>> = Arc::new(Mutex::new(initial.clone()));

    // Use scoped threads so we can borrow buildings/candidates/rtree/vis_table.
    thread::scope(|s| {
        let cpu_best = Arc::clone(&shared_best);
        let gpu_best = Arc::clone(&shared_best);

        // CPU thread
        let cpu_handle = s.spawn(move || {
            let mut phase_idx = 0u32;
            loop {
                let now = Instant::now();
                if now >= deadline { break; }
                let remaining = deadline.saturating_duration_since(now).as_secs_f64();
                if remaining < 5.0 { break; }

                // Pull current best as starting point
                let start = {
                    let g = cpu_best.lock().unwrap();
                    g.clone()
                };

                let phase_dl = std::cmp::min(
                    now + Duration::from_secs_f64(phase_secs.min(remaining)),
                    deadline,
                );

                let phase_start = Instant::now();
                let result = simulated_annealing_timed(
                    start.clone(), tau, buildings, candidates, rtree,
                    phase_dl, initial_temp, Some(vis_table), samples_per_unit,
                    None, levy_scale_frac, 0,
                );
                let phase_elapsed = phase_start.elapsed().as_secs_f64();

                // Push to shared if improved
                let mut g = cpu_best.lock().unwrap();
                if result.service_score > g.service_score {
                    let prev = g.service_score;
                    *g = result;
                    info!(
                        "    [team CPU phase {}] {:.0}s: {} → {} (Δ +{})",
                        phase_idx, phase_elapsed, prev, g.service_score,
                        g.service_score - prev,
                    );
                } else {
                    info!(
                        "    [team CPU phase {}] {:.0}s: {} (no improvement, peer best={})",
                        phase_idx, phase_elapsed, result.service_score, g.service_score,
                    );
                }
                phase_idx += 1;
            }
        });

        // GPU thread
        let gpu_handle = s.spawn(move || {
            let mut phase_idx = 0u32;
            loop {
                let now = Instant::now();
                if now >= deadline { break; }
                let remaining = deadline.saturating_duration_since(now).as_secs_f64();
                if remaining < 8.0 { break; } // GPU init takes ~2s, reserve more

                let start = {
                    let g = gpu_best.lock().unwrap();
                    g.clone()
                };

                let phase_dl = std::cmp::min(
                    now + Duration::from_secs_f64(phase_secs.min(remaining)),
                    deadline,
                );

                let phase_start = Instant::now();
                let result = crate::gpu_sa::simulated_annealing_timed_gpu(
                    start.clone(), tau, buildings, candidates, rtree,
                    phase_dl, initial_temp, vis_table, samples_per_unit,
                );
                let phase_elapsed = phase_start.elapsed().as_secs_f64();

                let mut g = gpu_best.lock().unwrap();
                if result.service_score > g.service_score {
                    let prev = g.service_score;
                    *g = result;
                    info!(
                        "    [team GPU phase {}] {:.0}s: {} → {} (Δ +{})",
                        phase_idx, phase_elapsed, prev, g.service_score,
                        g.service_score - prev,
                    );
                } else {
                    info!(
                        "    [team GPU phase {}] {:.0}s: {} (no improvement, peer best={})",
                        phase_idx, phase_elapsed, result.service_score, g.service_score,
                    );
                }
                phase_idx += 1;
            }
        });

        cpu_handle.join().ok();
        gpu_handle.join().ok();
    });

    let final_best = Arc::into_inner(shared_best).unwrap().into_inner().unwrap();
    info!(
        "  Team SA τ={tau} complete: best score = {}/{}",
        final_best.service_score, buildings.len(),
    );
    final_best
}

/// CPU-only fallback used when CUDA is not compiled in.
#[cfg(not(feature = "cuda"))]
pub fn team_sa_timed(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: &VisibilityTable,
    samples_per_unit: f64,
    levy_scale_frac: f64,
    _phase_secs: f64,
) -> Solution {
    info!("  Team SA: --features cuda not enabled; falling back to single-engine CPU SA");
    simulated_annealing_timed(
        initial, tau, buildings, candidates, rtree,
        deadline, initial_temp, Some(vis_table), samples_per_unit,
        None, levy_scale_frac, 0,
    )
}
