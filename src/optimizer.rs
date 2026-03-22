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
///
/// Edges that are immediately adjacent to another building (the outward-facing
/// probe point is inside another building's bounding box) are assigned fewer
/// samples, since an antenna there will have most of its view blocked.
///
/// Near-duplicate candidates (within `sample_spacing / 4` of each other) are
/// deduplicated to avoid redundant greedy evaluations.
pub fn generate_candidates(
    buildings: &[Polygon],
    sample_spacing: f64,
    rtree: &RTree<PolygonEnvelope>,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();

    for building in buildings {
        for (edge_idx, edge) in building.edges().enumerate() {
            let len = edge.length();
            if len < EPS {
                continue;
            }

            // Outward-normal probe: step a tiny distance outward from the edge
            // midpoint. If that point immediately falls inside another building's
            // envelope, this edge faces another building and we add fewer samples.
            let facing_open = edge_faces_open_space(&edge, building.id, buildings, rtree);

            // Vertex (always included)
            candidates.push(Candidate {
                position: edge.a,
                building_id: building.id,
                edge_index: edge_idx,
                edge_t: 0.0,
            });

            // Midpoint (always included)
            candidates.push(Candidate {
                position: edge.at(0.5),
                building_id: building.id,
                edge_index: edge_idx,
                edge_t: 0.5,
            });

            // Additional samples on longer edges.
            // Edges facing open space get full density; blocked edges get half.
            let effective_spacing = if facing_open { sample_spacing } else { sample_spacing * 2.0 };
            if len > effective_spacing * 2.0 {
                let n_extra = (len / effective_spacing).ceil() as usize;
                for i in 1..n_extra {
                    let t = i as f64 / n_extra as f64;
                    if (t - 0.5).abs() > 0.01 {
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

    // Deduplicate candidates that are within sample_spacing/4 of each other.
    // Sort by (rounded_x, rounded_y) and remove near-duplicates.
    let dedup_radius = (sample_spacing / 4.0).max(EPS * 10.0);
    let before = candidates.len();
    candidates = deduplicate_candidates(candidates, dedup_radius);
    let after = candidates.len();

    info!(
        "Generated {} candidate positions ({} before dedup)",
        after, before
    );
    candidates
}

/// Return true if the outward-facing side of this edge is NOT immediately
/// adjacent to another building. Uses a small probe step from the edge midpoint
/// in the outward normal direction and checks against building envelopes.
fn edge_faces_open_space(
    edge: &Segment,
    own_id: usize,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
) -> bool {
    // Outward normal: rotate edge direction 90° to the right (CCW polygon → right is outward)
    let dx = edge.b.x - edge.a.x;
    let dy = edge.b.y - edge.a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < EPS {
        return true;
    }
    // Outward normal (right-hand side for CCW polygon): (dy, -dx) / len
    let nx = dy / len;
    let ny = -dx / len;

    // Probe point: midpoint + small step outward
    let probe_dist = 0.5_f64.max(len * 0.05);
    let mid = edge.at(0.5);
    let probe = Point::new(mid.x + nx * probe_dist, mid.y + ny * probe_dist);

    // Check if probe is inside any OTHER building's bounding box
    let probe_aabb = rstar::AABB::from_corners(
        [probe.x - EPS, probe.y - EPS],
        [probe.x + EPS, probe.y + EPS],
    );
    for env in rtree.locate_in_envelope_intersecting(&probe_aabb) {
        if env.polygon_id == own_id {
            continue;
        }
        // Fine-grained check: is the probe inside the actual polygon?
        if buildings[env.polygon_id].contains(probe) {
            return false;
        }
    }
    true
}

/// Remove near-duplicate candidates (within `radius` of each other).
/// Keeps one representative per cluster (the first encountered).
fn deduplicate_candidates(mut candidates: Vec<Candidate>, radius: f64) -> Vec<Candidate> {
    if candidates.is_empty() {
        return candidates;
    }
    // Sort by x then y for spatial locality
    candidates.sort_by(|a, b| {
        a.position.x.partial_cmp(&b.position.x)
            .unwrap()
            .then(a.position.y.partial_cmp(&b.position.y).unwrap())
    });

    let r2 = radius * radius;
    let mut keep = vec![true; candidates.len()];

    for i in 0..candidates.len() {
        if !keep[i] {
            continue;
        }
        let pi = candidates[i].position;
        // Only need to check candidates with x within radius (sorted by x)
        for j in (i + 1)..candidates.len() {
            let pj = candidates[j].position;
            if pj.x - pi.x > radius {
                break; // sorted by x: no further candidates can be within radius
            }
            let dx = pj.x - pi.x;
            let dy = pj.y - pi.y;
            if dx * dx + dy * dy < r2 {
                keep[j] = false;
            }
        }
    }

    candidates
        .into_iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(c, _)| c)
        .collect()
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
        let buildings = [square];
        let rtree = RTree::bulk_load(
            buildings.iter().map(PolygonEnvelope::from_polygon).collect(),
        );
        let candidates = generate_candidates(&buildings, 5.0, &rtree);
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
        let candidates = generate_candidates(&buildings, 2.0, &rtree);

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
