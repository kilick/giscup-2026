//! Antenna placement optimization.
//!
//! Two main strategies:
//! 1. **Greedy placement** — iteratively pick the candidate position that
//!    maximizes marginal gain in service score.  With lazy evaluation for speed.
//! 2. **Local search / simulated annealing** — refine the greedy solution by
//!    perturbing antenna positions.

use crate::coverage::CoverageState;
use crate::geometry::*;
use crate::visibility::*;
use log::info;
use rand::prelude::*;
use rayon::prelude::*;
use rstar::RTree;

/// A candidate antenna position on a building boundary.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub position: Point,
    /// Which building this candidate is on.
    pub building_id: usize,
    /// Parameter along the edge (for perturbation).
    pub edge_index: usize,
    pub edge_t: f64,
}

/// Result of the optimization: antenna placements and the buildings they service.
#[derive(Clone, Debug)]
pub struct Solution {
    pub antennas: Vec<Point>,
    pub serviced_buildings: Vec<usize>,
    pub service_score: usize,
}

// ---------------------------------------------------------------------------
// Candidate generation
// ---------------------------------------------------------------------------

/// Generate candidate antenna positions by sampling building perimeters.
///
/// Places candidates at:
/// - Every vertex
/// - Midpoint of every edge
/// - Additional samples on long edges (one per `sample_spacing` units of length)
pub fn generate_candidates(
    buildings: &[Polygon],
    sample_spacing: f64,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();

    for building in buildings {
        for (edge_idx, edge) in building.edges().enumerate() {
            // Vertex
            candidates.push(Candidate {
                position: edge.a,
                building_id: building.id,
                edge_index: edge_idx,
                edge_t: 0.0,
            });

            // Midpoint
            candidates.push(Candidate {
                position: edge.at(0.5),
                building_id: building.id,
                edge_index: edge_idx,
                edge_t: 0.5,
            });

            // Additional samples on long edges
            let len = edge.length();
            if len > sample_spacing * 2.0 {
                let n_extra = (len / sample_spacing).ceil() as usize;
                for i in 1..n_extra {
                    let t = i as f64 / n_extra as f64;
                    if (t - 0.5).abs() > 0.01 {
                        // Don't duplicate midpoint
                        candidates.push(Candidate {
                            position: edge.at(t),
                            building_id: building.id,
                            edge_index: edge_idx,
                            edge_t: t,
                        });
                    }
                }
            }
        }
    }

    info!("Generated {} candidate positions", candidates.len());
    candidates
}

// ---------------------------------------------------------------------------
// Greedy placement
// ---------------------------------------------------------------------------

/// Greedy antenna placement with correct union coverage tracking.
///
/// Samples are precomputed once per building. A sample becomes "visible"
/// as soon as ANY placed antenna can see it. Coverage = union, not max.
pub fn greedy_placement(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
) -> Solution {
    // 2 samples per unit length on each edge (matches previous density)
    let mut state = CoverageState::new(buildings, rtree, 2.0);
    let mut placed_antennas: Vec<Point> = Vec::with_capacity(k);

    for round in 0..k {
        info!(
            "Greedy round {}/{}: evaluating {} candidates ({} unserviced buildings)",
            round + 1, k, candidates.len(),
            buildings.len() - state.service_score()
        );

        // Evaluate all candidates in parallel using the shared (read-only) state
        let gains: Vec<(usize, usize)> = candidates
            .par_iter()
            .enumerate()
            .map(|(cand_idx, cand)| {
                let gain = state.marginal_gain(cand.position, tau);
                (cand_idx, gain)
            })
            .collect();

        let (best_idx, best_gain) = gains
            .iter()
            .max_by_key(|(_, gain)| *gain)
            .copied()
            .unwrap_or((0, 0));

        let best_candidate = candidates[best_idx];
        placed_antennas.push(best_candidate.position);

        info!(
            "  Placed antenna {} at {} (building {}), marginal gain = {}",
            round + 1,
            best_candidate.position,
            best_candidate.building_id,
            best_gain,
        );

        // Update coverage state incrementally (union)
        state.place_antenna(best_candidate.position, tau);

        info!(
            "  Service score after round {}: {}",
            round + 1,
            state.service_score()
        );

        if best_gain == 0 {
            info!("  No further gain possible, stopping early at {} antennas", round + 1);
            break;
        }
    }

    let service_score = state.service_score();
    info!("Greedy placement complete: service score = {}", service_score);

    Solution {
        antennas: placed_antennas,
        serviced_buildings: state.serviced_ids(),
        service_score,
    }
}

// ---------------------------------------------------------------------------
// Local search refinement (simulated annealing)
// ---------------------------------------------------------------------------

/// Refine a solution using simulated annealing.
///
/// Perturbation moves:
/// - Slide an antenna along its current building edge
/// - Move an antenna to a random candidate position
/// - Swap two antenna positions
pub fn simulated_annealing(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    max_iterations: usize,
    initial_temp: f64,
    cooling_rate: f64,
) -> Solution {
    let mut rng = thread_rng();
    let mut current = initial.clone();
    let mut best = initial;
    let mut temp = initial_temp;

    for iter in 0..max_iterations {
        if current.antennas.is_empty() {
            break;
        }

        // Choose a random perturbation
        let antenna_idx = rng.gen_range(0..current.antennas.len());

        // Move to a random candidate position
        let new_cand = &candidates[rng.gen_range(0..candidates.len())];
        let mut new_antennas = current.antennas.clone();
        new_antennas[antenna_idx] = new_cand.position;

        // Evaluate new solution
        let new_score = evaluate_service_score(&new_antennas, tau, buildings, rtree);

        let delta = new_score as i64 - current.service_score as i64;

        // Accept or reject
        let accept = if delta > 0 {
            true
        } else {
            let prob = (delta as f64 / temp).exp();
            rng.gen::<f64>() < prob
        };

        if accept {
            current.antennas = new_antennas;
            current.service_score = new_score;

            if new_score > best.service_score {
                best.antennas = current.antennas.clone();
                best.service_score = new_score;
                info!(
                    "  SA iter {}: new best score = {}",
                    iter, best.service_score
                );
            }
        }

        temp *= cooling_rate;

        if iter % 1000 == 0 {
            info!(
                "  SA iter {}: current = {}, best = {}, temp = {:.4}",
                iter, current.service_score, best.service_score, temp
            );
        }
    }

    // Recompute serviced buildings for best solution
    best.serviced_buildings = compute_serviced_buildings(&best.antennas, tau, buildings, rtree);
    best.service_score = best.serviced_buildings.len();

    info!("SA complete: best score = {}", best.service_score);
    best
}

/// Evaluate the service score for a set of antennas using proper union coverage.
pub fn evaluate_service_score(
    antennas: &[Point],
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> usize {
    let mut state = CoverageState::new(buildings, rtree, 2.0);
    for &ant in antennas {
        state.place_antenna(ant, tau);
    }
    state.service_score()
}

/// Compute the list of building IDs that are serviced using proper union coverage.
pub fn compute_serviced_buildings(
    antennas: &[Point],
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> Vec<usize> {
    let mut state = CoverageState::new(buildings, rtree, 2.0);
    for &ant in antennas {
        state.place_antenna(ant, tau);
    }
    state.serviced_ids()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_candidate_generation() {
        let square = Polygon::new(
            0,
            vec![
                Point::new(0.0, 0.0),
                Point::new(10.0, 0.0),
                Point::new(10.0, 10.0),
                Point::new(0.0, 10.0),
            ],
        );
        let candidates = generate_candidates(&[square], 5.0);
        // Should have at least vertices (4) + midpoints (4)
        assert!(candidates.len() >= 8, "Expected >= 8 candidates, got {}", candidates.len());
    }
}
