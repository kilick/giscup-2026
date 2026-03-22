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
    greedy_placement_with_snapshots(k, tau, buildings, candidates, rtree, &[])
        .pop()
        .expect("greedy_placement_with_snapshots returned empty vec")
}

/// Run greedy up to `k` antennas, capturing snapshots at the given `snapshot_ks`.
///
/// `snapshot_ks` must be sorted ascending and all ≤ k.
/// Returns one Solution per snapshot_k (in order), plus the final solution at k.
/// If `snapshot_ks` is empty, returns only the final solution at k.
pub fn greedy_placement_with_snapshots(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    snapshot_ks: &[usize],
) -> Vec<Solution> {
    let mut state = CoverageState::new(buildings, rtree, 2.0);
    let mut placed_antennas: Vec<Point> = Vec::with_capacity(k);
    let mut solutions: Vec<Solution> = Vec::new();

    // snapshot_ks sorted ascending; track which we've emitted
    let mut snap_iter = snapshot_ks.iter().peekable();

    for round in 0..k {
        info!(
            "Greedy round {}/{}: evaluating {} candidates ({} unserviced buildings)",
            round + 1, k, candidates.len(),
            buildings.len() - state.service_score()
        );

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

        state.place_antenna(best_candidate.position, tau);

        info!(
            "  Service score after round {}: {}",
            round + 1,
            state.service_score()
        );

        // Capture snapshot if this round matches a requested k
        let antennas_placed = round + 1;
        while snap_iter.peek() == Some(&&antennas_placed) {
            snap_iter.next();
            solutions.push(Solution {
                antennas: placed_antennas.clone(),
                serviced_buildings: state.serviced_ids(),
                service_score: state.service_score(),
            });
        }

        if best_gain == 0 {
            info!("  No further gain possible, stopping early at {} antennas", antennas_placed);
            break;
        }
    }

    let service_score = state.service_score();
    info!("Greedy placement complete: service score = {}", service_score);

    solutions.push(Solution {
        antennas: placed_antennas,
        serviced_buildings: state.serviced_ids(),
        service_score,
    });

    solutions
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
    use rstar::RTree;
    use crate::geometry::PolygonEnvelope;

    fn make_square(id: usize, x: f64, y: f64, size: f64) -> Polygon {
        Polygon::new(id, vec![
            Point::new(x, y),
            Point::new(x + size, y),
            Point::new(x + size, y + size),
            Point::new(x, y + size),
        ])
    }

    #[test]
    fn test_candidate_generation() {
        let square = make_square(0, 0.0, 0.0, 10.0);
        let candidates = generate_candidates(&[square], 5.0);
        // Should have at least vertices (4) + midpoints (4)
        assert!(candidates.len() >= 8, "Expected >= 8 candidates, got {}", candidates.len());
    }

    #[test]
    fn test_greedy_snapshots_produce_correct_k_solutions() {
        // Two separate buildings far apart.
        // A single antenna should service the nearer one; two antennas service both.
        let b0 = make_square(0, 0.0, 0.0, 4.0);
        let b1 = make_square(1, 100.0, 0.0, 4.0);
        let buildings = vec![b0, b1];
        let rtree = RTree::bulk_load(
            buildings.iter().map(PolygonEnvelope::from_polygon).collect(),
        );
        let candidates = generate_candidates(&buildings, 2.0);

        // Run up to k=2 with a snapshot at k=1
        let solutions = greedy_placement_with_snapshots(
            2, 0.20, &buildings, &candidates, &rtree, &[1],
        );

        // Should return 2 solutions: snapshot at k=1 and final at k=2
        assert_eq!(solutions.len(), 2, "Expected snapshot + final");
        assert_eq!(solutions[0].antennas.len(), 1, "Snapshot should have 1 antenna");
        assert_eq!(solutions[1].antennas.len(), 2, "Final should have 2 antennas");

        // The k=2 solution should service at least as many buildings as k=1
        assert!(
            solutions[1].service_score >= solutions[0].service_score,
            "More antennas should not reduce service score"
        );
    }
}
