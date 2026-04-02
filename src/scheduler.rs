//! Dynamic scheduler for parallel SA workers.
//!
//! After the quick sequential pass produces baseline solutions for all 9
//! sub-problems, workers grab the highest-priority sub-problem, run one SA
//! restart phase, report the result, and repeat until the global deadline.

use crate::io::SubProblemResult;
use crate::optimizer::Solution;
use log::info;
use std::sync::Mutex;
use std::time::Instant;

/// Tracks the state of a single (tau, k) sub-problem during parallel search.
pub struct SubProblemState {
    pub tau: f64,
    pub k: usize,
    pub best_solution: Solution,
    pub best_score: usize,
    pub n_buildings: usize,
    /// How many SA restart phases have been run without improvement.
    pub restarts_since_improvement: usize,
    /// Total restarts completed for this sub-problem.
    pub total_restarts: usize,
    /// Original IDs for output formatting.
    pub original_ids: Vec<String>,
    /// Greedy score (for reporting).
    pub greedy_score: usize,
}

/// Coordinates parallel SA workers across sub-problems.
pub struct Scheduler {
    pub states: Mutex<Vec<SubProblemState>>,
    pub deadline: Instant,
}

impl Scheduler {
    pub fn new(deadline: Instant) -> Self {
        Self {
            states: Mutex::new(Vec::new()),
            deadline,
        }
    }

    /// Add a sub-problem after the quick pass completes it.
    pub fn add_sub_problem(&self, state: SubProblemState) {
        self.states.lock().unwrap().push(state);
    }

    /// Pick the sub-problem with the highest improvement priority.
    /// Returns (index, cloned solution, tau, k) or None if all are maxed/deadline near.
    pub fn pick_next(&self) -> Option<(usize, Solution, f64, usize)> {
        let now = Instant::now();
        if now >= self.deadline {
            return None;
        }
        let remaining = self.deadline.saturating_duration_since(now).as_secs_f64();
        if remaining < 10.0 {
            return None; // not enough time for a meaningful SA phase
        }

        let states = self.states.lock().unwrap();
        if states.is_empty() {
            return None;
        }

        let mut best_idx = None;
        let mut best_priority = -1.0_f64;

        for (i, s) in states.iter().enumerate() {
            // Skip sub-problems already at 100%
            if s.best_score >= s.n_buildings {
                continue;
            }

            let gap = (s.n_buildings - s.best_score) as f64 / s.n_buildings as f64;
            let tau_weight = if s.tau >= 0.7 { 2.0 } else { 1.0 };
            // Decaying staleness: drops to 0.3 after 3 restarts, then continues
            // decaying so hopelessly stuck sub-problems eventually get deprioritized
            // in favor of ones that still have room to improve.
            let staleness = if s.restarts_since_improvement <= 3 {
                1.0
            } else {
                0.3 / (1.0 + (s.restarts_since_improvement - 3) as f64 * 0.02)
            };
            let priority = gap * tau_weight * staleness;

            if priority > best_priority {
                best_priority = priority;
                best_idx = Some(i);
            }
        }

        best_idx.map(|i| {
            let s = &states[i];
            (i, s.best_solution.clone(), s.tau, s.k)
        })
    }

    /// Report an SA restart result. Updates best if improved.
    /// Returns true if this was an improvement.
    pub fn report(&self, idx: usize, solution: Solution) -> bool {
        let mut states = self.states.lock().unwrap();
        let s = &mut states[idx];
        s.total_restarts += 1;

        if solution.service_score > s.best_score {
            info!("  Worker improved τ={} k={}: {} → {} (+{})",
                s.tau, s.k, s.best_score, solution.service_score,
                solution.service_score - s.best_score);
            s.best_score = solution.service_score;
            s.best_solution = solution;
            s.restarts_since_improvement = 0;
            true
        } else {
            s.restarts_since_improvement += 1;
            false
        }
    }

    /// Compute a deadline for a single SA phase.
    /// Each phase gets min(remaining/active_sub_problems, 60s), at least 10s.
    pub fn phase_deadline(&self) -> Instant {
        let now = Instant::now();
        let remaining = self.deadline.saturating_duration_since(now).as_secs_f64();
        let states = self.states.lock().unwrap();
        let active = states.iter().filter(|s| s.best_score < s.n_buildings).count().max(1);
        drop(states);

        let phase_secs = (remaining / active as f64).min(60.0).max(10.0);
        let phase_end = now + std::time::Duration::from_secs_f64(phase_secs);
        std::cmp::min(phase_end, self.deadline)
    }

    /// Collect final results for output, sorted by (tau, k).
    pub fn collect_results(&self) -> Vec<SubProblemResult> {
        let states = self.states.lock().unwrap();
        let mut results: Vec<SubProblemResult> = states.iter().map(|s| {
            // Map internal indices → original IDs
            let serviced_orig_ids: Vec<String> = s.best_solution.serviced_buildings
                .iter()
                .map(|&idx| s.original_ids[idx].clone())
                .collect();

            SubProblemResult {
                tau: s.tau,
                k: s.k,
                antennas: s.best_solution.antennas.clone(),
                serviced_building_ids: serviced_orig_ids,
            }
        }).collect();

        // Sort by (tau, k) for consistent output ordering
        results.sort_by(|a, b| {
            a.tau.partial_cmp(&b.tau).unwrap()
                .then(a.k.cmp(&b.k))
        });
        results
    }

    /// Find sub-problems with the same tau and smaller k that could benefit
    /// from a cross-pollinated subset. Returns Vec<(sub_idx, target_k, current_best_score)>.
    pub fn cross_pollinate_targets(&self, tau: f64, k: usize) -> Vec<(usize, usize, usize)> {
        let states = self.states.lock().unwrap();
        let mut targets = Vec::new();
        for (i, s) in states.iter().enumerate() {
            if (s.tau - tau).abs() < 1e-9 && s.k < k && s.best_score < s.n_buildings {
                targets.push((i, s.k, s.best_score));
            }
        }
        targets
    }

    /// Print a progress summary table.
    pub fn print_progress(&self) {
        let states = self.states.lock().unwrap();
        let remaining = self.deadline.saturating_duration_since(Instant::now()).as_secs_f64();
        println!();
        println!("  Progress ({:.0}s remaining):", remaining);
        for s in states.iter() {
            let pct = s.best_score as f64 / s.n_buildings as f64 * 100.0;
            let status = if s.best_score >= s.n_buildings { "DONE" } else { "    " };
            println!("    τ={:.1} k={:>3}: {}/{} ({:.1}%) restarts={} {}",
                s.tau, s.k, s.best_score, s.n_buildings, pct,
                s.total_restarts, status);
        }
    }
}
