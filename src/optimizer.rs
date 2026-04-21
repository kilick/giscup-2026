//! Antenna placement optimization.
//!
//! Two main strategies:
//! 1. **Greedy placement** — iteratively pick the candidate position that
//!    maximizes marginal gain in service score.  With lazy evaluation for speed.
//! 2. **Local search / simulated annealing** — refine the greedy solution by
//!    perturbing antenna positions.

use crate::coverage::{CoverageState, SampledBuilding};
use crate::geometry::*;
use crate::live_viz::{VizSender, VizSnapshot, VizPhase};
use crate::precompute::VisibilityTable;
use crate::visibility::{is_visible, compute_coverage_from_set_exact};
use log::info;
use ordered_float::OrderedFloat;
use rand::prelude::*;
#[allow(unused_imports)]
use rand::SeedableRng;
use rayon::prelude::*;
use rstar::RTree;
use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Spatial grid for fast nearest-candidate lookup
// ---------------------------------------------------------------------------

/// Simple spatial hash grid for O(1) candidate neighbor queries.
pub struct CandidateGrid {
    cell_size: f64,
    cells: HashMap<(i32, i32), Vec<usize>>,
}

impl CandidateGrid {
    /// Build a grid from candidate positions. `cell_size` controls resolution.
    pub fn build(candidates: &[Candidate], cell_size: f64) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (i, c) in candidates.iter().enumerate() {
            let gx = (c.position.x / cell_size).floor() as i32;
            let gy = (c.position.y / cell_size).floor() as i32;
            cells.entry((gx, gy)).or_default().push(i);
        }
        Self { cell_size, cells }
    }

    /// Find the nearest candidate to `(tx, ty)` by searching a 3x3 neighborhood.
    /// Returns candidate index, or `fallback` if grid is empty near target.
    pub fn nearest(&self, tx: f64, ty: f64, candidates: &[Candidate], fallback: usize) -> usize {
        let gx = (tx / self.cell_size).floor() as i32;
        let gy = (ty / self.cell_size).floor() as i32;
        let mut best_ci = fallback;
        let mut best_d2 = f64::MAX;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(cell) = self.cells.get(&(gx + dx, gy + dy)) {
                    for &ci in cell {
                        let d2 = (candidates[ci].position.x - tx).powi(2)
                                + (candidates[ci].position.y - ty).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_ci = ci;
                        }
                    }
                }
            }
        }
        best_ci
    }

}

/// SA restart strategy for the restart loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RestartStrategy {
    /// Perturb/GRASP for first N failures, then reheat only.
    Adaptive { stagnation_threshold: u32 },
    /// Always reheat from global best (never perturb/GRASP).
    Reheat,
    /// Always perturb/GRASP restart (original behavior).
    Always,
    /// Single long SA run — no restarts at all.
    Never,
}

/// A candidate antenna position on a building boundary.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub position: Point,
    /// Which building this candidate is on.
    pub building_id: usize,
    /// Parameter along the edge (reserved for SA edge-sliding perturbation).
    #[allow(dead_code)]
    pub edge_index: usize,
    #[allow(dead_code)]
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

/// Run greedy up to `k` antennas, capturing snapshots at the given `snapshot_ks`.
/// Lower values (e.g. 0.5) run ~4x faster with slightly less accurate candidate ranking.
///
/// When `vis_table` is provided, uses the precomputed visibility table for gain
/// evaluation (O(reachable_buildings) per candidate instead of O(all_buildings)
/// with geometric ray-casting). Combined with lazy evaluation via BinaryHeap,
/// this reduces greedy from O(k * candidates * buildings) to approximately
/// O(k * reeval_count * avg_reachable) where reeval_count << candidates.
pub fn greedy_placement_with_snapshots_spu(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    snapshot_ks: &[usize],
    samples_per_unit: f64,
    vis_table: Option<&VisibilityTable>,
    deadline: Option<Instant>,
) -> Vec<Solution> {
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
    let mut placed_antennas: Vec<Point> = Vec::with_capacity(k);
    let mut solutions: Vec<Solution> = Vec::new();

    let use_vis_table = vis_table.is_some();

    // Compute max_range with adaptive scaling based on dataset size.
    // Only needed when vis_table is NOT provided (on-the-fly visibility).
    let max_range: Option<f64> = if !use_vis_table && buildings.len() >= 50 {
        let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
        let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
        for b in buildings {
            for v in &b.vertices {
                min_x = min_x.min(v.x);
                min_y = min_y.min(v.y);
                max_x = max_x.max(v.x);
                max_y = max_y.max(v.y);
            }
        }
        let diag = ((max_x - min_x).powi(2) + (max_y - min_y).powi(2)).sqrt();
        let n = buildings.len();
        let divisor = if n >= 10000 { 15.0 }
            else if n >= 5000 { 8.0 }
            else if n >= 3000 { 6.0 }
            else if n >= 1000 { 4.0 }
            else { 3.0 };
        let range = diag / divisor;
        info!("  Range-limited eval: max_range = {:.1} (diag/{:.0}, diag = {:.1})", range, divisor, diag);
        Some(range)
    } else {
        None // small datasets or vis_table mode
    };

    // snapshot_ks sorted ascending; track which we've emitted
    let mut snap_iter = snapshot_ks.iter().peekable();

    // --- Round 1: evaluate ALL candidates in parallel to seed the heap ---
    // Process in batches so we can check the deadline between chunks.
    // Without batching, a single par_iter on 100K+ candidates can block for minutes.
    info!(
        "Greedy round 1/{}: evaluating all {} candidates ({} unserviced buildings){}",
        k, candidates.len(),
        buildings.len() - state.service_score(),
        if use_vis_table { " [vis_table]" } else { "" },
    );

    // Heap entries: (binary_gain, fractional_gain, candidate_index)
    // BinaryHeap is a max-heap with lexicographic ordering on tuples.
    let mut heap: BinaryHeap<(usize, OrderedFloat<f64>, usize)> =
        BinaryHeap::with_capacity(candidates.len());

    let chunk_size = 2000;
    let mut round1_interrupted = false;
    if let Some(vt) = vis_table {
        // vis_table path: table lookups are fast, but still batch for deadline
        for chunk_start in (0..candidates.len()).step_by(chunk_size) {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    info!("  Round 1 interrupted by deadline after {} of {} candidates",
                        chunk_start, candidates.len());
                    round1_interrupted = true;
                    break;
                }
            }
            let chunk_end = (chunk_start + chunk_size).min(candidates.len());
            let chunk_gains: Vec<_> = candidates[chunk_start..chunk_end]
                .par_iter()
                .enumerate()
                .map(|(i, _)| {
                    let cand_idx = chunk_start + i;
                    let (bg, fg) = state.marginal_gain_from_table(cand_idx, tau, vt);
                    (bg, fg, cand_idx)
                })
                .collect();
            heap.extend(chunk_gains);
        }
    } else {
        // On-the-fly path: expensive is_visible calls, batching is critical
        for chunk_start in (0..candidates.len()).step_by(chunk_size) {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    info!("  Round 1 interrupted by deadline after {} of {} candidates",
                        chunk_start, candidates.len());
                    round1_interrupted = true;
                    break;
                }
            }
            let chunk_end = (chunk_start + chunk_size).min(candidates.len());
            let chunk_gains: Vec<_> = candidates[chunk_start..chunk_end]
                .par_iter()
                .enumerate()
                .map(|(i, _)| {
                    let cand_idx = chunk_start + i;
                    let (bg, fg) = state.marginal_gain_ranged(
                        candidates[cand_idx].position, tau, max_range,
                    );
                    (bg, fg, cand_idx)
                })
                .collect();
            heap.extend(chunk_gains);
        }
    };
    if round1_interrupted {
        info!("  Round 1: evaluated {} of {} candidates before deadline",
            heap.len(), candidates.len());
    }

    for round in 0..k {
        // Deadline check: return partial solution if time is up
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                info!("  Greedy: deadline reached at round {}/{}, returning partial solution", round, k);
                // Emit snapshots for all remaining snapshot_ks we haven't reached
                while snap_iter.peek().is_some() {
                    snap_iter.next();
                    solutions.push(Solution {
                        antennas: placed_antennas.clone(),
                        serviced_buildings: state.serviced_ids(),
                        service_score: state.service_score(),
                    });
                }
                break;
            }
        }

        let unserviced = buildings.len() - state.service_score();
        if round > 0 {
            info!(
                "Greedy round {}/{}: lazy evaluation ({} unserviced buildings)",
                round + 1, k, unserviced
            );
        }

        // --- Lazy greedy: pop-and-reeval until the top is fresh ---
        let mut reeval_count = 0usize;
        let (best_bg, best_fg, best_idx) = loop {
            let (stale_bg, stale_fg, cand_idx) = match heap.pop() {
                Some(entry) => entry,
                None => {
                    // Heap exhausted (e.g., round 1 interrupted before any candidates evaluated)
                    info!("  Heap exhausted at round {}, stopping greedy early", round);
                    break (0usize, OrderedFloat(0.0), 0usize);
                }
            };

            if round == 0 {
                // First round: all gains are fresh from the parallel eval
                break (stale_bg, stale_fg, cand_idx);
            }

            // Re-evaluate this candidate's gain with current state
            let (fresh_bg, fresh_fg) = if let Some(vt) = vis_table {
                state.marginal_gain_from_table(cand_idx, tau, vt)
            } else {
                state.marginal_gain_ranged(candidates[cand_idx].position, tau, max_range)
            };
            reeval_count += 1;

            // If fresh gain is still >= the next best stale gain, it's the true best
            let next_best = heap.peek().map_or(
                (0usize, OrderedFloat(0.0)),
                |&(bg, fg, _)| (bg, fg),
            );
            if (fresh_bg, fresh_fg) >= next_best {
                break (fresh_bg, fresh_fg, cand_idx);
            }

            // Push back with updated gain
            heap.push((fresh_bg, fresh_fg, cand_idx));
        };

        if round > 0 {
            info!("  Re-evaluated {} candidates to find best", reeval_count);
        }

        let best_candidate = candidates[best_idx];
        placed_antennas.push(best_candidate.position);

        info!(
            "  Placed antenna {} at {} (building {}), marginal gain = {} (fractional = {:.4})",
            round + 1,
            best_candidate.position,
            best_candidate.building_id,
            best_bg,
            best_fg.into_inner(),
        );

        if let Some(vt) = vis_table {
            state.place_antenna_from_table(best_idx, tau, vt);
        } else {
            state.place_antenna_ranged(best_candidate.position, tau, max_range);
        }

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

        if best_bg == 0 && best_fg.into_inner() < 1e-9 {
            info!("  No further gain possible, stopping early at {} antennas", antennas_placed);
            // Emit snapshots for all remaining snapshot_ks we haven't reached yet.
            // The current solution is already optimal (no further gain), so duplicate it.
            while snap_iter.peek().is_some() {
                snap_iter.next();
                solutions.push(Solution {
                    antennas: placed_antennas.clone(),
                    serviced_buildings: state.serviced_ids(),
                    service_score: state.service_score(),
                });
            }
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
// GRASP construction (randomized greedy)
// ---------------------------------------------------------------------------

/// Build one solution using GRASP: at each step, pick randomly from a
/// Restricted Candidate List (RCL) of near-best candidates instead of
/// always choosing the absolute best.
///
/// `alpha = 0.0` is pure greedy (deterministic). `alpha = 1.0` is fully random.
/// Typical: `alpha = 0.3` admits candidates within 30% of the best gain.
pub fn grasp_construction(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    alpha: f64,
    rng: &mut impl Rng,
    vis_table: Option<&VisibilityTable>,
    deadline: Option<Instant>,
) -> Solution {
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
    let mut placed_antennas: Vec<Point> = Vec::with_capacity(k);

    // Compute max_range (fallback when no vis_table)
    let max_range: Option<f64> = if vis_table.is_none() && buildings.len() >= 50 {
        let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
        let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
        for b in buildings {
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

    for _round in 0..k {
        // Deadline check: return partial solution if time is up
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                break;
            }
        }

        // Evaluate all candidates — use vis_table if available
        let gains: Vec<(usize, OrderedFloat<f64>, usize)> = if let Some(vt) = vis_table {
            candidates.par_iter().enumerate()
                .map(|(ci, _)| {
                    let (bg, fg) = state.marginal_gain_from_table(ci, tau, vt);
                    (bg, fg, ci)
                })
                .collect()
        } else {
            candidates.par_iter().enumerate()
                .map(|(ci, cand)| {
                    let (bg, fg) = state.marginal_gain_ranged(cand.position, tau, max_range);
                    (bg, fg, ci)
                })
                .collect()
        };

        // Find the best gain
        let best = gains.iter().max().copied();
        let (best_bg, best_fg, _) = match best {
            Some(b) => b,
            None => break,
        };

        if best_bg == 0 && best_fg.into_inner() < 1e-9 {
            break; // no improvement possible
        }

        // Build RCL: candidates with gain >= (1 - alpha) * best_gain
        let threshold_bg = ((1.0 - alpha) * best_bg as f64) as usize;
        let threshold_fg = OrderedFloat(best_fg.into_inner() * (1.0 - alpha));

        let rcl: Vec<usize> = gains.iter()
            .filter(|&&(bg, fg, _)| (bg, fg) >= (threshold_bg, threshold_fg))
            .map(|&(_, _, ci)| ci)
            .collect();

        // Pick randomly from RCL
        let chosen_ci = if rcl.is_empty() {
            break;
        } else {
            rcl[rng.gen_range(0..rcl.len())]
        };

        let chosen = candidates[chosen_ci];
        placed_antennas.push(chosen.position);
        if let Some(vt) = vis_table {
            state.place_antenna_from_table(chosen_ci, tau, vt);
        } else {
            state.place_antenna_ranged(chosen.position, tau, max_range);
        }
    }

    Solution {
        antennas: placed_antennas,
        serviced_buildings: state.serviced_ids(),
        service_score: state.service_score(),
    }
}

// ---------------------------------------------------------------------------
// Backtracking refinement
// ---------------------------------------------------------------------------

/// Try removing each antenna and re-placing it optimally.
/// Repeats until no swap improves the score.
pub fn backtracking_refinement(
    solution: &mut Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    vis_table: Option<&VisibilityTable>,
    deadline: Option<Instant>,
) {
    let k = solution.antennas.len();
    if k == 0 || candidates.is_empty() {
        return;
    }

    let max_range: Option<f64> = if vis_table.is_none() && buildings.len() >= 50 {
        let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
        let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
        for b in buildings {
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

    // Build antenna→candidate index map for table-based placement
    let find_cand = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let mut improved = true;
    let mut pass = 0;
    while improved {
        improved = false;
        pass += 1;

        // Deadline check: stop refinement if time is up
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                info!("  Backtracking: deadline reached at pass {}, stopping", pass);
                return;
            }
        }

        for i in 0..k {
            // Rebuild state WITHOUT antenna i
            let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
            for (j, &ant) in solution.antennas.iter().enumerate() {
                if j != i {
                    if let Some(vt) = vis_table {
                        state.place_antenna_from_table(find_cand(&ant), tau, vt);
                    } else {
                        state.place_antenna_ranged(ant, tau, max_range);
                    }
                }
            }

            // Find the best candidate for this freed slot
            let best = if let Some(vt) = vis_table {
                candidates.par_iter().enumerate()
                    .map(|(ci, _)| {
                        let (bg, fg) = state.marginal_gain_from_table(ci, tau, vt);
                        (bg, fg, ci)
                    })
                    .max()
            } else {
                candidates.par_iter().enumerate()
                    .map(|(ci, cand)| {
                        let (bg, fg) = state.marginal_gain_ranged(cand.position, tau, max_range);
                        (bg, fg, ci)
                    })
                    .max()
            };

            if let Some((_bg, _fg, best_ci)) = best {
                let old_pos = solution.antennas[i];
                let new_pos = candidates[best_ci].position;
                if (new_pos.x - old_pos.x).abs() < EPS && (new_pos.y - old_pos.y).abs() < EPS {
                    continue; // same position, skip
                }

                // Test full score with the swap
                solution.antennas[i] = new_pos;
                let mut full_state = CoverageState::new(buildings, rtree, samples_per_unit);
                for &ant in solution.antennas.iter() {
                    if let Some(vt) = vis_table {
                        full_state.place_antenna_from_table(find_cand(&ant), tau, vt);
                    } else {
                        full_state.place_antenna_ranged(ant, tau, max_range);
                    }
                }
                let full_score = full_state.service_score();

                if full_score > solution.service_score {
                    solution.service_score = full_score;
                    solution.serviced_buildings = full_state.serviced_ids();
                    improved = true;
                    info!("  Backtrack pass {pass}: swapped antenna {i}, score → {full_score}");
                } else {
                    solution.antennas[i] = old_pos; // revert
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Local search refinement (simulated annealing)
// ---------------------------------------------------------------------------

/// Refine a solution using simulated annealing with an **incremental warm start**.
///
/// Select the next candidate position for an SA move.
///
/// Returns (candidate_index, move_type_index, swap_partner) where move_type:
///   0 = slide, 1 = gradient, 2 = targeted/levy, 3 = swap
/// For swap moves, swap_partner is Some(other_antenna_index).
#[allow(clippy::too_many_arguments)]
pub fn sa_pick_move(
    cur_pos: Point,
    ant_idx: usize,
    k: usize,
    temp: f64,
    initial_temp: f64,
    candidates: &[Candidate],
    cands_by_building: &[Vec<usize>],
    antenna_building: &[usize],
    antenna_cand_idx: &[usize],
    near_threshold: &[usize],
    gap_building: Option<usize>,
    _coverage: &[f64],
    vis_count: &[Vec<u8>],
    antenna_sees: &[Vec<Vec<bool>>],
    sampled: &[SampledBuilding],
    _tau: f64,
    levy_scale: f64,
    cand_grid: &CandidateGrid,
    rng: &mut impl Rng,
) -> (usize, usize, Option<usize>) {
    let temp_frac = (temp / initial_temp).max(0.01);
    // Gradient fraction increases as temp drops: 20% at hot → 60% at cold
    let grad_frac = 0.2 + 0.4 * (1.0 - temp_frac);

    let roll = rng.gen::<f64>();

    if roll < 0.05 && gap_building.is_some() {
        // Gap analysis: move to the nearest candidate to the worst-gap building's
        // uncovered centroid. Deterministic, focused on the hardest building.
        let b = gap_building.unwrap();
        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        let mut cw = 0.0f64;
        for (s, &(pt, w)) in sampled[b].samples.iter().enumerate() {
            if vis_count[b][s] == 0 {
                cx += pt.x * w;
                cy += pt.y * w;
                cw += w;
            }
        }
        if cw > 0.0 {
            cx /= cw;
            cy /= cw;
            let ci = cand_grid.nearest(cx, cy, candidates, rng.gen_range(0..candidates.len()));
            (ci, 2, None) // counted as targeted
        } else {
            // All samples are covered — fall through to targeted
            let bld_cands = &cands_by_building[b];
            let ci = if bld_cands.is_empty() {
                rng.gen_range(0..candidates.len())
            } else {
                bld_cands[rng.gen_range(0..bld_cands.len())]
            };
            (ci, 2, None)
        }
    } else if roll < 0.10 && k >= 2 {
        // Swap: exchange positions with a random other antenna
        let mut partner = rng.gen_range(0..k);
        if partner == ant_idx {
            partner = (ant_idx + 1) % k;
        }
        // Move ant_idx to partner's current candidate
        let ci = antenna_cand_idx[partner];
        (ci, 3, Some(partner))
    } else if roll < 0.20 {
        // Slide: reposition on same building
        let bld = antenna_building[ant_idx];
        let bld_cands = &cands_by_building[bld];
        let ci = if bld_cands.is_empty() {
            rng.gen_range(0..candidates.len())
        } else {
            bld_cands[rng.gen_range(0..bld_cands.len())]
        };
        (ci, 0, None)
    } else if roll < 0.20 + grad_frac && !near_threshold.is_empty() {
        // Gradient: pick ONE near-threshold building, pull toward its uncovered
        // perimeter. Cheap (one building's samples) but still directional.
        let b = near_threshold[rng.gen_range(0..near_threshold.len())];
        let old_sees = &antenna_sees[ant_idx];
        let mut pull_x = 0.0f64;
        let mut pull_y = 0.0f64;
        let mut pull_w = 0.0f64;
        for (s, &(pt, w)) in sampled[b].samples.iter().enumerate() {
            if vis_count[b][s] == 0 || (vis_count[b][s] == 1 && old_sees[b][s]) {
                pull_x += (pt.x - cur_pos.x) * w;
                pull_y += (pt.y - cur_pos.y) * w;
                pull_w += w;
            }
        }
        if pull_w > 0.0 {
            let step = levy_scale.max(50.0) * temp_frac.max(0.1);
            let mag = (pull_x * pull_x + pull_y * pull_y).sqrt().max(1e-9);
            let target_x = cur_pos.x + pull_x / mag * step;
            let target_y = cur_pos.y + pull_y / mag * step;
            let best_ci = cand_grid.nearest(target_x, target_y, candidates,
                rng.gen_range(0..candidates.len()));
            (best_ci, 1, None)
        } else {
            // No uncovered samples on this building — fall back to targeted
            let bld_cands = &cands_by_building[b];
            let ci = if bld_cands.is_empty() {
                rng.gen_range(0..candidates.len())
            } else {
                bld_cands[rng.gen_range(0..bld_cands.len())]
            };
            (ci, 1, None)
        }
    } else if roll < 0.20 + grad_frac + 0.20 && !near_threshold.is_empty() {
        // Targeted: pick a near-threshold building, move to its perimeter
        let target_bld = near_threshold[rng.gen_range(0..near_threshold.len())];
        let bld_cands = &cands_by_building[target_bld];
        let ci = if bld_cands.is_empty() {
            rng.gen_range(0..candidates.len())
        } else {
            bld_cands[rng.gen_range(0..bld_cands.len())]
        };
        (ci, 2, None)
    } else {
        // Levy flight with temperature-adaptive scale
        let ci = if levy_scale > 0.0 {
            let eff_scale = levy_scale * temp_frac;
            let radius = -eff_scale * rng.gen::<f64>().max(1e-10).ln();
            let r2 = radius * radius;
            let mut chosen = rng.gen_range(0..candidates.len());
            for _ in 0..8 {
                let ci = rng.gen_range(0..candidates.len());
                let dx = candidates[ci].position.x - cur_pos.x;
                let dy = candidates[ci].position.y - cur_pos.y;
                if dx * dx + dy * dy <= r2 {
                    chosen = ci;
                    break;
                }
            }
            chosen
        } else {
            rng.gen_range(0..candidates.len())
        };
        (ci, 2, None)
    }
}

/// ### Key design: incremental coverage state
///
/// The naive approach calls `evaluate_service_score` every iteration, which
/// rebuilds `CoverageState` from all k antennas — O(k × n_samples) per move.
/// For k = 200 and 50 000 iterations that is ~10^7 visibility queries just
/// for bookkeeping.
///
/// Instead we maintain:
/// - `antenna_sees[a][b][s]` — does antenna `a` see sample `s` of building `b`?
///   Computed once per antenna when it is placed or moved.
/// - `vis_count[b][s]` — number of antennas currently seeing that sample.
///   A sample is visible iff `vis_count > 0`.
///
/// A move (antenna `i`: old_pos → new_pos) costs O(n_buildings × n_samples):
/// - **Evaluate**: for each sample, subtract the old contribution, add the new,
///   and count buildings that flip across τ.  Read-only; no state changes.
/// - **Apply** (if accepted): update `vis_count`, `coverage`, `serviced`, `score`.
///
/// This is a factor of k/2 faster than the old approach (≈100× for k = 200).
pub fn simulated_annealing(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    max_iterations: usize,
    initial_temp: f64,
    cooling_rate: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    viz: Option<&VizSender>,
    levy_scale_frac: f64,
    mut rng: &mut impl Rng,
) -> Solution {
    if initial.antennas.is_empty() || candidates.is_empty() {
        return initial;
    }
    let n_buildings = buildings.len();

    // --- Build sampled buildings (must match vis_table SPU for consistency) ---
    let sampled: Vec<SampledBuilding> = buildings
        .iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    // --- Map antenna positions to candidate indices ---
    let k = initial.antennas.len();

    // Build position→candidate_idx lookup for warm start.
    let find_cand_idx = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let mut antenna_cand_idx: Vec<usize> = initial.antennas.iter()
        .map(|ant| find_cand_idx(ant))
        .collect();

    // --- Warm start: build per-antenna visibility ---
    info!(
        "SA warm start: {} antennas × {} buildings (precomputed={})",
        k, n_buildings, vis_table.is_some()
    );

    let mut antenna_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
        // Use precomputed table — instant lookup
        antenna_cand_idx.iter()
            .map(|&ci| vt.expand(ci, n_buildings))
            .collect()
    } else {
        // Fallback: compute visibility at runtime
        initial.antennas.iter()
            .map(|&ant_pos| {
                sampled.iter().zip(buildings.iter())
                    .map(|(sb, bld)| {
                        sb.samples.iter()
                            .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    };

    // vis_count[b][s] = number of antennas currently illuminating sample s.
    let mut vis_count: Vec<Vec<u8>> = sampled
        .iter()
        .map(|sb| vec![0u8; sb.samples.len()])
        .collect();
    for sees in &antenna_sees {
        for (b, b_sees) in sees.iter().enumerate() {
            for (s, &v) in b_sees.iter().enumerate() {
                if v {
                    vis_count[b][s] = vis_count[b][s].saturating_add(1);
                }
            }
        }
    }

    // Derive coverage and serviced from vis_count.
    let mut coverage: Vec<f64> = (0..n_buildings)
        .map(|b| {
            sampled[b].coverage_from_counts(&vis_count[b])
        })
        .collect();
    let mut serviced: Vec<bool> = coverage.iter().map(|&c| c >= tau).collect();
    let mut score: usize = serviced.iter().filter(|&&s| s).count();

    let mut current_antennas = initial.antennas.clone();
    let mut best_antennas = current_antennas.clone();
    let mut best_serviced = serviced.clone();
    let mut best_score = score;
    let mut temp = initial_temp;

    // Track which building each antenna sits on (for slide moves).
    let mut antenna_building: Vec<usize> = antenna_cand_idx.iter()
        .map(|&ci| candidates[ci].building_id)
        .collect();

    // Pre-index candidates by building for efficient slide moves.
    let mut cands_by_building: Vec<Vec<usize>> = vec![Vec::new(); buildings.len()];
    for (ci, cand) in candidates.iter().enumerate() {
        cands_by_building[cand.building_id].push(ci);
    }

    // Levy flight scale: fraction of bounding box diagonal.
    // 0 = uniform random (old behavior), >0 = exponential distance distribution.
    let levy_scale = if levy_scale_frac > 0.0 {
        let (mut mn_x, mut mn_y) = (f64::MAX, f64::MAX);
        let (mut mx_x, mut mx_y) = (f64::MIN, f64::MIN);
        for c in candidates {
            mn_x = mn_x.min(c.position.x); mn_y = mn_y.min(c.position.y);
            mx_x = mx_x.max(c.position.x); mx_y = mx_y.max(c.position.y);
        }
        ((mx_x - mn_x).powi(2) + (mx_y - mn_y).powi(2)).sqrt() * levy_scale_frac
    } else {
        0.0 // disabled — uniform random
    };

    // Near-threshold buildings: coverage in [tau-0.2, tau). These are the
    // buildings most likely to be pushed over the threshold by repositioning
    // an antenna. Refreshed every 500 iterations.
    let mut near_threshold: Vec<usize> = Vec::new();
    let mut gap_building: Option<usize> = None;
    let refresh_interval = 500;

    // Spatial grid for fast nearest-candidate lookup in gradient moves.
    let cand_grid = CandidateGrid::build(candidates, levy_scale.max(50.0));

    info!("SA starting: score = {}, levy_scale = {:.1}", score, levy_scale);

    let sa_start = Instant::now();
    let mut moves_total: u64 = 0;
    let mut moves_accepted: u64 = 0;
    let mut moves_by_type: [u64; 4] = [0, 0, 0, 0]; // slide, targeted, global, swap
    let mut accepted_by_type: [u64; 4] = [0, 0, 0, 0];

    // Redundancy-weighted antenna selection: antennas whose coverage overlaps
    // with other antennas are more likely to be moved (they're "expendable").
    let mut redundancy = vec![1.0f64; k];
    let mut redundancy_cumsum = Vec::with_capacity(k);
    let redundancy_interval = 2000usize;

    for iter in 0..max_iterations {
        // Refresh near-threshold list and gap building (cheap, every 500 iters)
        if iter % refresh_interval == 0 {
            near_threshold.clear();
            let mut worst_gap = 0.0f64;
            gap_building = None;
            for b in 0..n_buildings {
                if !serviced[b] && coverage[b] >= (tau - 0.2).max(0.0) {
                    near_threshold.push(b);
                }
                if !serviced[b] {
                    let gap = tau - coverage[b];
                    if gap > worst_gap {
                        worst_gap = gap;
                        gap_building = Some(b);
                    }
                }
            }
        }

        // Refresh redundancy scores (less often — more expensive)
        if iter % redundancy_interval == 0 {
            for a in 0..k {
                let mut redundant = 0u32;
                let mut total = 0u32;
                for b in 0..n_buildings {
                    for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                        if sees {
                            total += 1;
                            if vis_count[b][s] > 1 { redundant += 1; }
                        }
                    }
                }
                redundancy[a] = if total > 0 { (redundant as f64 / total as f64).max(0.01) } else { 1.0 };
            }
            redundancy_cumsum.clear();
            let mut cum = 0.0;
            for &r in &redundancy {
                cum += r;
                redundancy_cumsum.push(cum);
            }
        }

        // Large Neighborhood Search: every 3000 iters, destroy-and-repair a spatial region
        if iter % 3000 == 0 && iter > 0 && !near_threshold.is_empty() && k >= 2 {
            let center_bld = near_threshold[rng.gen_range(0..near_threshold.len())];
            let cx = sampled[center_bld].samples.iter().map(|&(p, _)| p.x).sum::<f64>()
                / sampled[center_bld].samples.len().max(1) as f64;
            let cy = sampled[center_bld].samples.iter().map(|&(p, _)| p.y).sum::<f64>()
                / sampled[center_bld].samples.len().max(1) as f64;
            let radius = levy_scale.max(100.0) * 0.5;
            let r2 = radius * radius;

            // Find antennas in the region
            let mut region_ants: Vec<usize> = Vec::new();
            for a in 0..k {
                let dx = current_antennas[a].x - cx;
                let dy = current_antennas[a].y - cy;
                if dx * dx + dy * dy <= r2 {
                    region_ants.push(a);
                }
            }
            if region_ants.len() >= 2 && region_ants.len() <= 6 {
                // Save state for revert
                let saved_vis_count = vis_count.clone();
                let saved_coverage = coverage.clone();
                let saved_serviced = serviced.clone();
                let saved_score = score;
                let saved_antennas: Vec<(usize, Point, usize, Vec<Vec<bool>>)> = region_ants.iter()
                    .map(|&a| (a, current_antennas[a], antenna_cand_idx[a], antenna_sees[a].clone()))
                    .collect();

                // Remove region antennas from vis_count
                for &a in &region_ants {
                    for b in 0..n_buildings {
                        for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                            if sees { vis_count[b][s] -= 1; }
                        }
                    }
                }

                // Find candidates in the region
                let region_cands: Vec<usize> = (0..candidates.len())
                    .filter(|&ci| {
                        let dx = candidates[ci].position.x - cx;
                        let dy = candidates[ci].position.y - cy;
                        dx * dx + dy * dy <= r2 * 4.0 // wider region for candidates
                    })
                    .collect();

                if !region_cands.is_empty() {
                    // Mini greedy: re-place each antenna in the region
                    for &a in &region_ants {
                        let mut best_ci = region_cands[0];
                        let mut best_gain = i64::MIN;
                        let mut best_frac = f64::NEG_INFINITY;
                        for &ci in &region_cands {
                            let ci_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                                vt.expand(ci, n_buildings)
                            } else {
                                sampled.iter().zip(buildings.iter())
                                    .map(|(sb, bld)| {
                                        sb.samples.iter()
                                            .map(|&(pt, _)| is_visible(candidates[ci].position, pt, bld.id, buildings, rtree))
                                            .collect()
                                    })
                                    .collect()
                            };
                            let mut gain: i64 = 0;
                            let mut frac = 0.0f64;
                            for b in 0..n_buildings {
                                if sampled[b].perimeter < EPS { continue; }
                                let mut new_vis_len = 0.0f64;
                                for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                                    if vis_count[b][s] > 0 || ci_sees[b][s] {
                                        new_vis_len += w;
                                    }
                                }
                                let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                                let now_svc = new_cov >= tau;
                                let was_svc = coverage[b] >= tau;
                                if now_svc && !was_svc { gain += 1; }
                                if !now_svc && was_svc { gain -= 1; }
                                if !was_svc { frac += new_cov - coverage[b]; }
                            }
                            if (gain, OrderedFloat(frac)) > (best_gain, OrderedFloat(best_frac)) {
                                best_gain = gain;
                                best_frac = frac;
                                best_ci = ci;
                            }
                        }
                        // Place antenna at best candidate
                        let new_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                            vt.expand(best_ci, n_buildings)
                        } else {
                            sampled.iter().zip(buildings.iter())
                                .map(|(sb, bld)| {
                                    sb.samples.iter()
                                        .map(|&(pt, _)| is_visible(candidates[best_ci].position, pt, bld.id, buildings, rtree))
                                        .collect()
                                })
                                .collect()
                        };
                        for b in 0..n_buildings {
                            for (s, &sees) in new_sees[b].iter().enumerate() {
                                if sees { vis_count[b][s] += 1; }
                            }
                        }
                        antenna_sees[a] = new_sees;
                        current_antennas[a] = candidates[best_ci].position;
                        antenna_cand_idx[a] = best_ci;
                        antenna_building[a] = candidates[best_ci].building_id;
                    }

                    // Recompute coverage and score
                    for b in 0..n_buildings {
                        coverage[b] = sampled[b].coverage_from_counts(&vis_count[b]);
                        serviced[b] = coverage[b] >= tau;
                    }
                    score = serviced.iter().filter(|&&s| s).count();

                    // Accept only if improved
                    if score >= saved_score {
                        // Keep the new placement
                    } else {
                        // Revert
                        vis_count = saved_vis_count;
                        coverage = saved_coverage;
                        serviced = saved_serviced;
                        score = saved_score;
                        for (a, pos, ci, sees) in saved_antennas {
                            current_antennas[a] = pos;
                            antenna_cand_idx[a] = ci;
                            antenna_building[a] = candidates[ci].building_id;
                            antenna_sees[a] = sees;
                        }
                    }
                } else {
                    // No candidates in region, revert removal
                    vis_count = saved_vis_count;
                    coverage = saved_coverage;
                    serviced = saved_serviced;
                }

                if score > best_score {
                    best_score = score;
                    best_antennas = current_antennas.clone();
                    best_serviced = serviced.clone();
                    info!("  SA iter {} LNS: new best score = {}", iter, best_score);
                }
            }
        }

        // Redundancy-weighted antenna selection: prefer moving expendable antennas
        let ant_idx = if !redundancy_cumsum.is_empty() {
            let total = *redundancy_cumsum.last().unwrap_or(&1.0);
            let r = rng.gen::<f64>() * total;
            redundancy_cumsum.partition_point(|&c| c < r).min(k - 1)
        } else {
            rng.gen_range(0..k)
        };
        let cur_pos = current_antennas[ant_idx];

        let (new_cand_idx, move_type_idx, swap_partner) = sa_pick_move(
            cur_pos, ant_idx, k, temp, initial_temp,
            candidates, &cands_by_building, &antenna_building,
            &antenna_cand_idx,
            &near_threshold, gap_building, &coverage, &vis_count, &antenna_sees,
            &sampled, tau, levy_scale, &cand_grid, &mut rng,
        );
        moves_total += 1;
        moves_by_type[move_type_idx] += 1;

        let new_pos = candidates[new_cand_idx].position;

        // Skip no-op moves.
        let old_pos = current_antennas[ant_idx];
        if (new_pos.x - old_pos.x).abs() < EPS && (new_pos.y - old_pos.y).abs() < EPS {
            temp *= cooling_rate;
            continue;
        }

        // --- Evaluate: compute visibility of new position (read-only) ---
        let new_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
            vt.expand(new_cand_idx, n_buildings)
        } else {
            sampled.iter().zip(buildings.iter())
                .map(|(sb, bld)| {
                    sb.samples.iter()
                        .map(|&(pt, _)| is_visible(new_pos, pt, bld.id, buildings, rtree))
                        .collect()
                })
                .collect()
        };

        // Compute score delta without modifying state.
        // Track both binary (threshold crossing) and fractional (coverage improvement).
        let old_sees = &antenna_sees[ant_idx];
        let mut delta: i64 = 0;
        let mut frac_delta: f64 = 0.0;
        for b in 0..n_buildings {
            if sampled[b].perimeter < EPS {
                continue;
            }
            let was_serviced = serviced[b];
            let mut new_vis_len = 0.0f64;
            for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                let count = vis_count[b][s];
                let loses = old_sees[b][s] as u8;
                let gains = new_sees[b][s] as u8;
                let new_count = count.saturating_sub(loses) + gains;
                if new_count > 0 {
                    new_vis_len += w;
                }
            }
            let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
            let now_serviced = new_cov >= tau;
            if now_serviced && !was_serviced {
                delta += 1;
            }
            if !now_serviced && was_serviced {
                delta -= 1;
            }
            // Fractional improvement on unserviced buildings near threshold
            if !was_serviced {
                let cov_change = new_cov - coverage[b];
                frac_delta += cov_change;
            }
        }

        // --- Accept / reject ---
        // Use combined score: binary delta (integer) + fractional bonus (< 1.0).
        // This lets SA prefer moves that improve partial coverage even when
        // no threshold crossing occurs.
        let effective_delta = delta as f64 + frac_delta * 0.5;
        let accept = if effective_delta > 0.0 {
            true
        } else {
            let prob = (effective_delta / temp).exp();
            rng.gen::<f64>() < prob
        };

        if accept {
            moves_accepted += 1;
            accepted_by_type[move_type_idx] += 1;

            // Apply the move: update vis_count, coverage, serviced, score.
            for b in 0..n_buildings {
                if sampled[b].perimeter < EPS {
                    continue;
                }
                let mut changed = false;
                for s in 0..sampled[b].samples.len() {
                    let o = antenna_sees[ant_idx][b][s];
                    let n = new_sees[b][s];
                    if o != n {
                        if o {
                            vis_count[b][s] -= 1;
                        } else {
                            vis_count[b][s] += 1;
                        }
                        changed = true;
                    }
                }
                if changed {
                    let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                    let was = serviced[b];
                    let now = new_cov >= tau;
                    coverage[b] = new_cov;
                    serviced[b] = now;
                    if now && !was {
                        score += 1;
                    }
                    if !now && was {
                        score -= 1;
                    }
                }
            }
            antenna_sees[ant_idx] = new_sees;
            current_antennas[ant_idx] = new_pos;
            antenna_cand_idx[ant_idx] = new_cand_idx;
            antenna_building[ant_idx] = candidates[new_cand_idx].building_id;

            // Swap: move partner antenna to ant_idx's old position
            if let Some(partner) = swap_partner {
                let old_cand_idx = cand_grid.nearest(old_pos.x, old_pos.y, candidates,
                    rng.gen_range(0..candidates.len()));
                let partner_new_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                    vt.expand(old_cand_idx, n_buildings)
                } else {
                    sampled.iter().zip(buildings.iter())
                        .map(|(sb, bld)| {
                            sb.samples.iter()
                                .map(|&(pt, _)| is_visible(old_pos, pt, bld.id, buildings, rtree))
                                .collect()
                        })
                        .collect()
                };
                // Apply partner move unconditionally (it's the swap complement)
                for b in 0..n_buildings {
                    if sampled[b].perimeter < EPS { continue; }
                    let mut changed = false;
                    for s in 0..sampled[b].samples.len() {
                        let o = antenna_sees[partner][b][s];
                        let n = partner_new_sees[b][s];
                        if o != n {
                            if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                            changed = true;
                        }
                    }
                    if changed {
                        let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                        let was = serviced[b];
                        let now = new_cov >= tau;
                        coverage[b] = new_cov;
                        serviced[b] = now;
                        if now && !was { score += 1; }
                        if !now && was { score -= 1; }
                    }
                }
                antenna_sees[partner] = partner_new_sees;
                current_antennas[partner] = old_pos;
                antenna_cand_idx[partner] = old_cand_idx;
                antenna_building[partner] = candidates[old_cand_idx].building_id;
            }

            // Chain relocation: ~10% of accepted moves trigger a secondary move
            // for the most-overlapping antenna
            if swap_partner.is_none() && k >= 2 && !near_threshold.is_empty()
                && rng.gen::<f64>() < 0.03
            {
                // Find the antenna with most sample overlap with ant_idx's new position
                let a_sees = &antenna_sees[ant_idx];
                let mut best_overlap = 0u32;
                let mut chain_ant = usize::MAX;
                for other in 0..k {
                    if other == ant_idx { continue; }
                    let mut overlap = 0u32;
                    for b in 0..n_buildings {
                        for (s, &a_vis) in a_sees[b].iter().enumerate() {
                            if a_vis && antenna_sees[other][b][s] {
                                overlap += 1;
                            }
                        }
                    }
                    if overlap > best_overlap {
                        best_overlap = overlap;
                        chain_ant = other;
                    }
                }
                if chain_ant != usize::MAX && best_overlap > 0 {
                    // Move chain_ant to a near-threshold building's perimeter
                    let target_bld = near_threshold[rng.gen_range(0..near_threshold.len())];
                    let bld_cands = &cands_by_building[target_bld];
                    let chain_cand = if bld_cands.is_empty() {
                        rng.gen_range(0..candidates.len())
                    } else {
                        bld_cands[rng.gen_range(0..bld_cands.len())]
                    };
                    let chain_pos = candidates[chain_cand].position;
                    let chain_old = current_antennas[chain_ant];
                    if (chain_pos.x - chain_old.x).abs() > EPS || (chain_pos.y - chain_old.y).abs() > EPS {
                        let chain_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                            vt.expand(chain_cand, n_buildings)
                        } else {
                            sampled.iter().zip(buildings.iter())
                                .map(|(sb, bld)| {
                                    sb.samples.iter()
                                        .map(|&(pt, _)| is_visible(chain_pos, pt, bld.id, buildings, rtree))
                                        .collect()
                                })
                                .collect()
                        };
                        // Evaluate chain move delta
                        let chain_old_sees = &antenna_sees[chain_ant];
                        let mut chain_delta: i64 = 0;
                        let mut chain_frac: f64 = 0.0;
                        for b in 0..n_buildings {
                            if sampled[b].perimeter < EPS { continue; }
                            let was_serviced = serviced[b];
                            let mut new_vis_len = 0.0f64;
                            for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                                let count = vis_count[b][s];
                                let loses = chain_old_sees[b][s] as u8;
                                let gains = chain_sees[b][s] as u8;
                                let new_count = count.saturating_sub(loses) + gains;
                                if new_count > 0 { new_vis_len += w; }
                            }
                            let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                            let now_serviced = new_cov >= tau;
                            if now_serviced && !was_serviced { chain_delta += 1; }
                            if !now_serviced && was_serviced { chain_delta -= 1; }
                            if !was_serviced { chain_frac += new_cov - coverage[b]; }
                        }
                        let chain_eff = chain_delta as f64 + chain_frac * 0.5;
                        let chain_accept = if chain_eff > 0.0 { true }
                            else { rng.gen::<f64>() < (chain_eff / temp).exp() };
                        if chain_accept {
                            for b in 0..n_buildings {
                                if sampled[b].perimeter < EPS { continue; }
                                let mut changed = false;
                                for s in 0..sampled[b].samples.len() {
                                    let o = antenna_sees[chain_ant][b][s];
                                    let n = chain_sees[b][s];
                                    if o != n {
                                        if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                                        changed = true;
                                    }
                                }
                                if changed {
                                    let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                                    let was = serviced[b];
                                    let now = new_cov >= tau;
                                    coverage[b] = new_cov;
                                    serviced[b] = now;
                                    if now && !was { score += 1; }
                                    if !now && was { score -= 1; }
                                }
                            }
                            antenna_sees[chain_ant] = chain_sees;
                            current_antennas[chain_ant] = chain_pos;
                            antenna_cand_idx[chain_ant] = chain_cand;
                            antenna_building[chain_ant] = candidates[chain_cand].building_id;
                        }
                    }
                }
            }

            if score > best_score {
                best_score = score;
                best_antennas = current_antennas.clone();
                best_serviced = serviced.clone();
                info!("  SA iter {}: new best score = {}", iter, best_score);
            }
        }

        temp *= cooling_rate;

        if iter % 1000 == 0 {
            info!(
                "  SA iter {}: current = {}, best = {}, temp = {:.4}",
                iter, score, best_score, temp
            );
        }

        // Live visualization snapshot (check throttle before allocating)
        if let Some(viz) = viz { if viz.should_send() {
            viz.try_send(VizSnapshot {
                tau, k,
                phase: VizPhase::SA,
                iteration: iter as u64,
                temperature: temp,
                score, best_score, n_buildings,
                antennas: current_antennas.iter().map(|p| [p.x, p.y]).collect(),
                coverage: coverage.clone(),
                moves_total, moves_accepted, moves_by_type, accepted_by_type,
                elapsed_secs: sa_start.elapsed().as_secs_f64(),
                levy_scale: if levy_scale > 0.0 { levy_scale * (temp / initial_temp).max(0.01) } else { 0.0 },
                tiles: None,
                last_move: None, newly_serviced: 0, time_budget: 0.0,
                recent_deltas: Vec::new(), antenna_uniqueness: Vec::new(),
                near_threshold_count: 0, stagnant_iters: 0,
            });
        }}
    }

    // Build serviced list from tracked best_serviced vec (avoids expensive recompute).
    let serviced_ids: Vec<usize> = best_serviced.iter().enumerate()
        .filter(|(_, &s)| s)
        .map(|(i, _)| i)
        .collect();
    info!("SA complete: best score = {}", best_score);

    Solution {
        antennas: best_antennas,
        serviced_buildings: serviced_ids,
        service_score: best_score,
    }
}

// ---------------------------------------------------------------------------
// Time-based SA with restarts (anytime algorithm)
// ---------------------------------------------------------------------------

/// Simulated annealing with a wall-clock deadline instead of a fixed iteration count.
///
/// The cooling rate is auto-calibrated: after the first 1000 iterations, the
/// iteration rate is measured and a cooling rate is computed so that temperature
/// reaches near-zero (`T_min = 0.001`) at the deadline.
/// Time-limited simulated annealing. Pass `seed: None` for non-deterministic,
/// or `Some(seed)` for reproducible runs. Pass `lahc_length: 0` for standard SA.
pub fn simulated_annealing_timed(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    viz: Option<&VizSender>,
    levy_scale_frac: f64,
    lahc_length: usize,
) -> Solution {
    let mut rng = thread_rng();
    simulated_annealing_timed_inner(
        initial, tau, buildings, candidates, rtree, deadline, initial_temp,
        vis_table, samples_per_unit, viz, levy_scale_frac, &mut rng, lahc_length,
    )
}

/// Seeded variant for deterministic/parallel SA runs.
pub fn simulated_annealing_timed_seeded(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    levy_scale_frac: f64,
    seed: u64,
) -> Solution {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    simulated_annealing_timed_inner(
        initial, tau, buildings, candidates, rtree, deadline, initial_temp,
        vis_table, samples_per_unit, None, levy_scale_frac, &mut rng, 0,
    )
}

fn simulated_annealing_timed_inner(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    viz: Option<&VizSender>,
    levy_scale_frac: f64,
    mut rng: &mut impl Rng,
    lahc_length: usize,
) -> Solution {
    if initial.antennas.is_empty() || candidates.is_empty() {
        return initial;
    }

    let n_buildings = buildings.len();

    let sampled: Vec<SampledBuilding> = buildings
        .iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    let k = initial.antennas.len();

    let find_cand_idx = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let mut antenna_cand_idx: Vec<usize> = initial.antennas.iter()
        .map(|ant| find_cand_idx(ant))
        .collect();

    // Warm start: build per-antenna visibility
    let mut antenna_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
        antenna_cand_idx.iter()
            .map(|&ci| vt.expand(ci, n_buildings))
            .collect()
    } else {
        initial.antennas.iter()
            .map(|&ant_pos| {
                sampled.iter().zip(buildings.iter())
                    .map(|(sb, bld)| {
                        sb.samples.iter()
                            .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    };

    let mut vis_count: Vec<Vec<u8>> = sampled
        .iter()
        .map(|sb| vec![0u8; sb.samples.len()])
        .collect();
    for sees in &antenna_sees {
        for (b, b_sees) in sees.iter().enumerate() {
            for (s, &v) in b_sees.iter().enumerate() {
                if v {
                    vis_count[b][s] = vis_count[b][s].saturating_add(1);
                }
            }
        }
    }

    let mut coverage: Vec<f64> = (0..n_buildings)
        .map(|b| {
            sampled[b].coverage_from_counts(&vis_count[b])
        })
        .collect();
    let mut serviced: Vec<bool> = coverage.iter().map(|&c| c >= tau).collect();
    let mut score: usize = serviced.iter().filter(|&&s| s).count();

    let mut current_antennas = initial.antennas.clone();
    let mut best_antennas = current_antennas.clone();
    let mut best_serviced = serviced.clone();
    let mut best_score = score;
    let mut temp = initial_temp;

    let mut antenna_building: Vec<usize> = antenna_cand_idx.iter()
        .map(|&ci| candidates[ci].building_id)
        .collect();

    let mut cands_by_building: Vec<Vec<usize>> = vec![Vec::new(); buildings.len()];
    for (ci, cand) in candidates.iter().enumerate() {
        cands_by_building[cand.building_id].push(ci);
    }

    let levy_scale = {
        let (mut mn_x, mut mn_y) = (f64::MAX, f64::MAX);
        let (mut mx_x, mut mx_y) = (f64::MIN, f64::MIN);
        for c in candidates {
            mn_x = mn_x.min(c.position.x); mn_y = mn_y.min(c.position.y);
            mx_x = mx_x.max(c.position.x); mx_y = mx_y.max(c.position.y);
        }
        ((mx_x - mn_x).powi(2) + (mx_y - mn_y).powi(2)).sqrt() * levy_scale_frac
    };

    let mut near_threshold: Vec<usize> = Vec::new();
    let mut gap_building: Option<usize> = None;
    let refresh_interval = 500;

    let cand_grid = CandidateGrid::build(candidates, levy_scale.max(50.0));

    let use_lahc = lahc_length > 0;
    let mut lahc_buffer: Vec<f64> = if use_lahc {
        // Initialize LAHC buffer with current effective score
        let effective_score = score as f64 + 0.5 * coverage.iter()
            .enumerate()
            .filter(|(_, &c)| c < tau)
            .map(|(_, &c)| c)
            .sum::<f64>();
        vec![effective_score; lahc_length]
    } else {
        vec![]
    };
    let mut lahc_idx: usize = 0;

    info!("SA-timed starting: score = {}, levy_scale = {:.1}, lahc={}, deadline in {:.1}s",
        score, levy_scale, if use_lahc { lahc_length as i64 } else { 0 },
        deadline.saturating_duration_since(Instant::now()).as_secs_f64());

    let sa_start = Instant::now();
    let mut moves_total: u64 = 0;
    let mut moves_accepted: u64 = 0;
    let mut moves_by_type: [u64; 4] = [0, 0, 0, 0];
    let mut accepted_by_type: [u64; 4] = [0, 0, 0, 0];

    let mut redundancy: Vec<f64> = vec![1.0; k];
    let mut redundancy_cumsum: Vec<f64> = Vec::with_capacity(k);
    let redundancy_interval = 2500usize;

    // Auto-calibrate cooling rate after first 1000 iterations.
    let t_min = 0.001;
    let mut cooling_rate = 0.9999_f64; // initial guess, refined after calibration
    let mut calibrated = false;
    let calibration_start = Instant::now();
    let mut iter: u64 = 0;

    // Tracking for live viz
    let mut last_accepted_move: Option<([f64; 2], [f64; 2], u8)> = None;
    let mut viz_newly_serviced: u32 = 0;
    let mut recent_deltas: Vec<(i64, f64, f64, bool)> = Vec::new();
    let recent_deltas_cap = 50usize;
    let mut stagnant_iters: u64 = 0;

    loop {
        // Check deadline every 100 iterations to avoid syscall overhead
        if iter % 100 == 0 && iter > 0 {
            if Instant::now() >= deadline {
                break;
            }
        }

        // Calibrate cooling rate after 1000 iterations
        if iter == 1000 && !calibrated {
            calibrated = true;
            let elapsed = calibration_start.elapsed().as_secs_f64();
            let remaining = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            if elapsed > 0.0 && remaining > 0.0 {
                let iters_per_sec = 1000.0 / elapsed;
                let estimated_remaining_iters = (iters_per_sec * remaining) as f64;
                if estimated_remaining_iters > 1.0 {
                    cooling_rate = (t_min / temp).powf(1.0 / estimated_remaining_iters);
                    info!("  SA calibrated: {:.0} iters/sec, ~{:.0} remaining iters, cooling={:.8}",
                        iters_per_sec, estimated_remaining_iters, cooling_rate);
                }
            }
        }

        // Refresh near-threshold list and gap building (cheap, every 500 iters)
        if iter % refresh_interval as u64 == 0 {
            near_threshold.clear();
            let mut worst_gap = 0.0f64;
            gap_building = None;
            for b in 0..n_buildings {
                if !serviced[b] && coverage[b] >= (tau - 0.2).max(0.0) {
                    near_threshold.push(b);
                }
                if !serviced[b] {
                    let gap = tau - coverage[b];
                    if gap > worst_gap {
                        worst_gap = gap;
                        gap_building = Some(b);
                    }
                }
            }
        }
        // Refresh redundancy scores (expensive, less often)
        if iter % redundancy_interval as u64 == 0 {
            for a in 0..k {
                let mut redundant = 0u32;
                let mut total = 0u32;
                for b in 0..n_buildings {
                    for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                        if sees {
                            total += 1;
                            if vis_count[b][s] > 1 { redundant += 1; }
                        }
                    }
                }
                redundancy[a] = if total > 0 { (redundant as f64 / total as f64).max(0.01) } else { 1.0 };
            }
            redundancy_cumsum.clear();
            let mut cum = 0.0;
            for &r in &redundancy {
                cum += r;
                redundancy_cumsum.push(cum);
            }
        }

        // Large Neighborhood Search: every 3000 iters, destroy-and-repair a spatial region
        if iter % 3000 == 0 && iter > 0 && !near_threshold.is_empty() && k >= 2 {
            let center_bld = near_threshold[rng.gen_range(0..near_threshold.len())];
            let cx = sampled[center_bld].samples.iter().map(|&(p, _)| p.x).sum::<f64>()
                / sampled[center_bld].samples.len().max(1) as f64;
            let cy = sampled[center_bld].samples.iter().map(|&(p, _)| p.y).sum::<f64>()
                / sampled[center_bld].samples.len().max(1) as f64;
            let radius = levy_scale.max(100.0) * 0.5;
            let r2 = radius * radius;

            let mut region_ants: Vec<usize> = Vec::new();
            for a in 0..k {
                let dx = current_antennas[a].x - cx;
                let dy = current_antennas[a].y - cy;
                if dx * dx + dy * dy <= r2 {
                    region_ants.push(a);
                }
            }
            if region_ants.len() >= 2 && region_ants.len() <= 6 {
                let saved_vis_count = vis_count.clone();
                let saved_coverage = coverage.clone();
                let saved_serviced = serviced.clone();
                let saved_score = score;
                let saved_antennas: Vec<(usize, Point, usize, Vec<Vec<bool>>)> = region_ants.iter()
                    .map(|&a| (a, current_antennas[a], antenna_cand_idx[a], antenna_sees[a].clone()))
                    .collect();

                for &a in &region_ants {
                    for b in 0..n_buildings {
                        for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                            if sees { vis_count[b][s] -= 1; }
                        }
                    }
                }

                let region_cands: Vec<usize> = (0..candidates.len())
                    .filter(|&ci| {
                        let dx = candidates[ci].position.x - cx;
                        let dy = candidates[ci].position.y - cy;
                        dx * dx + dy * dy <= r2 * 4.0
                    })
                    .collect();

                if !region_cands.is_empty() {
                    for &a in &region_ants {
                        let mut best_ci = region_cands[0];
                        let mut best_gain = i64::MIN;
                        let mut best_frac = f64::NEG_INFINITY;
                        for &ci in &region_cands {
                            let ci_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                                vt.expand(ci, n_buildings)
                            } else {
                                sampled.iter().zip(buildings.iter())
                                    .map(|(sb, bld)| {
                                        sb.samples.iter()
                                            .map(|&(pt, _)| is_visible(candidates[ci].position, pt, bld.id, buildings, rtree))
                                            .collect()
                                    })
                                    .collect()
                            };
                            let mut gain: i64 = 0;
                            let mut frac = 0.0f64;
                            for b in 0..n_buildings {
                                if sampled[b].perimeter < EPS { continue; }
                                let mut new_vis_len = 0.0f64;
                                for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                                    if vis_count[b][s] > 0 || ci_sees[b][s] {
                                        new_vis_len += w;
                                    }
                                }
                                let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                                let now_svc = new_cov >= tau;
                                let was_svc = coverage[b] >= tau;
                                if now_svc && !was_svc { gain += 1; }
                                if !now_svc && was_svc { gain -= 1; }
                                if !was_svc { frac += new_cov - coverage[b]; }
                            }
                            if (gain, OrderedFloat(frac)) > (best_gain, OrderedFloat(best_frac)) {
                                best_gain = gain;
                                best_frac = frac;
                                best_ci = ci;
                            }
                        }
                        let new_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                            vt.expand(best_ci, n_buildings)
                        } else {
                            sampled.iter().zip(buildings.iter())
                                .map(|(sb, bld)| {
                                    sb.samples.iter()
                                        .map(|&(pt, _)| is_visible(candidates[best_ci].position, pt, bld.id, buildings, rtree))
                                        .collect()
                                })
                                .collect()
                        };
                        for b in 0..n_buildings {
                            for (s, &sees) in new_sees[b].iter().enumerate() {
                                if sees { vis_count[b][s] += 1; }
                            }
                        }
                        antenna_sees[a] = new_sees;
                        current_antennas[a] = candidates[best_ci].position;
                        antenna_cand_idx[a] = best_ci;
                        antenna_building[a] = candidates[best_ci].building_id;
                    }

                    for b in 0..n_buildings {
                        coverage[b] = sampled[b].coverage_from_counts(&vis_count[b]);
                        serviced[b] = coverage[b] >= tau;
                    }
                    score = serviced.iter().filter(|&&s| s).count();

                    if score >= saved_score {
                        // Keep
                    } else {
                        vis_count = saved_vis_count;
                        coverage = saved_coverage;
                        serviced = saved_serviced;
                        score = saved_score;
                        for (a, pos, ci, sees) in saved_antennas {
                            current_antennas[a] = pos;
                            antenna_cand_idx[a] = ci;
                            antenna_building[a] = candidates[ci].building_id;
                            antenna_sees[a] = sees;
                        }
                    }
                } else {
                    vis_count = saved_vis_count;
                    coverage = saved_coverage;
                    serviced = saved_serviced;
                }

                if score > best_score {
                    best_score = score;
                    best_antennas = current_antennas.clone();
                    best_serviced = serviced.clone();
                    info!("  SA-timed iter {} LNS: new best score = {}", iter, best_score);
                }
            }
        }

        let ant_idx = {
            let total = *redundancy_cumsum.last().unwrap_or(&1.0);
            let r = rng.gen::<f64>() * total;
            redundancy_cumsum.partition_point(|&c| c < r).min(k - 1)
        };
        let cur_pos = current_antennas[ant_idx];

        let (new_cand_idx, move_type_idx, swap_partner) = sa_pick_move(
            cur_pos, ant_idx, k, temp, initial_temp,
            candidates, &cands_by_building, &antenna_building,
            &antenna_cand_idx,
            &near_threshold, gap_building, &coverage, &vis_count, &antenna_sees,
            &sampled, tau, levy_scale, &cand_grid, &mut rng,
        );
        moves_total += 1;
        moves_by_type[move_type_idx] += 1;

        let new_pos = candidates[new_cand_idx].position;
        let old_pos = current_antennas[ant_idx];
        if (new_pos.x - old_pos.x).abs() < EPS && (new_pos.y - old_pos.y).abs() < EPS {
            temp *= cooling_rate;
            iter += 1;
            continue;
        }

        // Evaluate: compute visibility of new position and score delta.
        // When vis_table is available, use SPARSE evaluation — only iterate
        // buildings reachable from the old or new candidate position, not all
        // n_buildings. This reduces per-iteration cost from O(n_buildings × S)
        // to O(R × S) where R is typically 10-100 reachable buildings.
        let new_sees: Vec<Vec<bool>>;
        let mut delta: i64 = 0;
        let mut frac_delta: f64 = 0.0;

        // Collect affected building indices for sparse iteration
        let affected_buildings: Vec<usize>;

        if let Some(vt) = vis_table {
            // SPARSE PATH: only evaluate buildings reachable from old or new position.
            // LAZY EXPAND: compute delta using sparse reachable() entries directly
            // (no allocation). Only expand() when the move is accepted.
            let old_ci = antenna_cand_idx[ant_idx];
            let old_entries = vt.reachable(old_ci);
            let new_entries = vt.reachable(new_cand_idx);

            // Collect union of affected building indices
            let mut affected_set: Vec<usize> = Vec::with_capacity(old_entries.len() + new_entries.len());
            for bv in old_entries.iter() { affected_set.push(bv.building_idx); }
            for bv in new_entries.iter() { affected_set.push(bv.building_idx); }
            affected_set.sort_unstable();
            affected_set.dedup();

            // Delta evaluation using sparse entries directly (no expand allocation).
            // For each affected building, look up new candidate's visibility via
            // binary search in new_entries (sorted by building_idx).
            let old_sees = &antenna_sees[ant_idx];
            for &b in &affected_set {
                if sampled[b].perimeter < EPS { continue; }
                let was_serviced = serviced[b];
                // Find new candidate's visibility for building b via binary search
                let new_bv = new_entries.binary_search_by_key(&b, |bv| bv.building_idx).ok();
                let mut new_vis_len = 0.0f64;
                for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                    let count = vis_count[b][s];
                    let loses = old_sees[b][s] as u8;
                    let gains = match new_bv {
                        Some(idx) => new_entries[idx].sees(s) as u8,
                        None => 0u8,
                    };
                    let new_count = count.saturating_sub(loses) + gains;
                    if new_count > 0 { new_vis_len += w; }
                }
                let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                let now_serviced = new_cov >= tau;
                if now_serviced && !was_serviced { delta += 1; }
                if !now_serviced && was_serviced { delta -= 1; }
                if !was_serviced {
                    frac_delta += new_cov - coverage[b];
                }
            }
            // Defer new_sees expansion until accept (avoid allocation for rejected moves)
            new_sees = Vec::new(); // placeholder; expanded lazily on accept
            affected_buildings = affected_set;
        } else {
            // DENSE PATH (no vis_table): evaluate all buildings
            new_sees = sampled.iter().zip(buildings.iter())
                .map(|(sb, bld)| {
                    sb.samples.iter()
                        .map(|&(pt, _)| is_visible(new_pos, pt, bld.id, buildings, rtree))
                        .collect()
                })
                .collect();

            let old_sees = &antenna_sees[ant_idx];
            for b in 0..n_buildings {
                if sampled[b].perimeter < EPS { continue; }
                let was_serviced = serviced[b];
                let mut new_vis_len = 0.0f64;
                for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                    let count = vis_count[b][s];
                    let loses = old_sees[b][s] as u8;
                    let gains = new_sees[b][s] as u8;
                    let new_count = count.saturating_sub(loses) + gains;
                    if new_count > 0 { new_vis_len += w; }
                }
                let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                let now_serviced = new_cov >= tau;
                if now_serviced && !was_serviced { delta += 1; }
                if !now_serviced && was_serviced { delta -= 1; }
                if !was_serviced {
                    frac_delta += new_cov - coverage[b];
                }
            }
            affected_buildings = (0..n_buildings).collect();
        }

        // Accept / reject
        let effective_delta = delta as f64 + frac_delta * 0.5;
        let current_effective_score = score as f64 + frac_delta * 0.5;
        let new_effective_score = current_effective_score + effective_delta;

        let accept = if use_lahc {
            let old_score = lahc_buffer[lahc_idx % lahc_length];
            new_effective_score >= old_score || effective_delta > 0.0
        } else {
            if effective_delta > 0.0 {
                true
            } else {
                let prob = (effective_delta / temp).exp();
                rng.gen::<f64>() < prob
            }
        };

        // Track delta for live viz
        if recent_deltas.len() >= recent_deltas_cap { recent_deltas.remove(0); }
        recent_deltas.push((delta, frac_delta, temp, accept));

        if accept {
            moves_accepted += 1;
            accepted_by_type[move_type_idx] += 1;

            // Track for viz
            let old_pos = current_antennas[ant_idx];
            last_accepted_move = Some(([old_pos.x, old_pos.y], [new_pos.x, new_pos.y], move_type_idx as u8));
            stagnant_iters = 0;

            if use_lahc {
                lahc_buffer[lahc_idx % lahc_length] = new_effective_score;
                lahc_idx += 1;
            }

            // State update: sparse vis_count update + in-place antenna_sees mutation.
            // Avoids allocating a new Vec<Vec<bool>> — instead updates affected
            // buildings in-place from the vis_table's sparse reachable entries.
            if vis_table.is_some() {
                let vt = vis_table.unwrap();
                let new_entries = vt.reachable(new_cand_idx);

                // Update vis_count and antenna_sees for affected buildings
                for &b in &affected_buildings {
                    if sampled[b].perimeter < EPS { continue; }
                    let new_bv = new_entries.binary_search_by_key(&b, |bv| bv.building_idx).ok();
                    let mut changed = false;
                    for s in 0..sampled[b].samples.len() {
                        let o = antenna_sees[ant_idx][b][s];
                        let n = match new_bv {
                            Some(idx) => new_entries[idx].sees(s),
                            None => false,
                        };
                        if o != n {
                            if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                            antenna_sees[ant_idx][b][s] = n;
                            changed = true;
                        }
                    }
                    if changed {
                        let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                        let was = serviced[b];
                        let now = new_cov >= tau;
                        coverage[b] = new_cov;
                        serviced[b] = now;
                        if now && !was { score += 1; }
                        if !now && was { score -= 1; }
                    }
                }
                // No need to clear old_sees separately — the affected_buildings loop
                // above already set all samples to false for buildings not in new_entries.
            } else {
                // Dense path: use the pre-computed new_sees
                for &b in &affected_buildings {
                    if sampled[b].perimeter < EPS { continue; }
                    let mut changed = false;
                    for s in 0..sampled[b].samples.len() {
                        let o = antenna_sees[ant_idx][b][s];
                        let n = new_sees[b][s];
                        if o != n {
                            if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                            changed = true;
                        }
                    }
                    if changed {
                        let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                        let was = serviced[b];
                        let now = new_cov >= tau;
                        coverage[b] = new_cov;
                        serviced[b] = now;
                        if now && !was { score += 1; }
                        if !now && was { score -= 1; }
                    }
                }
                antenna_sees[ant_idx] = new_sees;
            }
            current_antennas[ant_idx] = new_pos;
            antenna_cand_idx[ant_idx] = new_cand_idx;
            antenna_building[ant_idx] = candidates[new_cand_idx].building_id;

            // Swap: move partner antenna to ant_idx's old position
            if let Some(partner) = swap_partner {
                let old_cand_idx = cand_grid.nearest(old_pos.x, old_pos.y, candidates,
                    rng.gen_range(0..candidates.len()));
                let partner_new_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                    vt.expand(old_cand_idx, n_buildings)
                } else {
                    sampled.iter().zip(buildings.iter())
                        .map(|(sb, bld)| {
                            sb.samples.iter()
                                .map(|&(pt, _)| is_visible(old_pos, pt, bld.id, buildings, rtree))
                                .collect()
                        })
                        .collect()
                };
                for b in 0..n_buildings {
                    if sampled[b].perimeter < EPS { continue; }
                    let mut changed = false;
                    for s in 0..sampled[b].samples.len() {
                        let o = antenna_sees[partner][b][s];
                        let n = partner_new_sees[b][s];
                        if o != n {
                            if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                            changed = true;
                        }
                    }
                    if changed {
                        let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                        let was = serviced[b];
                        let now = new_cov >= tau;
                        coverage[b] = new_cov;
                        serviced[b] = now;
                        if now && !was { score += 1; }
                        if !now && was { score -= 1; }
                    }
                }
                antenna_sees[partner] = partner_new_sees;
                current_antennas[partner] = old_pos;
                antenna_cand_idx[partner] = old_cand_idx;
                antenna_building[partner] = candidates[old_cand_idx].building_id;
            }

            // Chain relocation: ~10% of accepted moves trigger a secondary move
            // for the most-overlapping antenna
            if swap_partner.is_none() && k >= 2 && !near_threshold.is_empty()
                && rng.gen::<f64>() < 0.03
            {
                let a_sees = &antenna_sees[ant_idx];
                let mut best_overlap = 0u32;
                let mut chain_ant = usize::MAX;
                for other in 0..k {
                    if other == ant_idx { continue; }
                    let mut overlap = 0u32;
                    for b in 0..n_buildings {
                        for (s, &a_vis) in a_sees[b].iter().enumerate() {
                            if a_vis && antenna_sees[other][b][s] {
                                overlap += 1;
                            }
                        }
                    }
                    if overlap > best_overlap {
                        best_overlap = overlap;
                        chain_ant = other;
                    }
                }
                if chain_ant != usize::MAX && best_overlap > 0 {
                    let target_bld = near_threshold[rng.gen_range(0..near_threshold.len())];
                    let bld_cands = &cands_by_building[target_bld];
                    let chain_cand = if bld_cands.is_empty() {
                        rng.gen_range(0..candidates.len())
                    } else {
                        bld_cands[rng.gen_range(0..bld_cands.len())]
                    };
                    let chain_pos = candidates[chain_cand].position;
                    let chain_old = current_antennas[chain_ant];
                    if (chain_pos.x - chain_old.x).abs() > EPS || (chain_pos.y - chain_old.y).abs() > EPS {
                        let chain_sees: Vec<Vec<bool>> = if let Some(vt) = vis_table {
                            vt.expand(chain_cand, n_buildings)
                        } else {
                            sampled.iter().zip(buildings.iter())
                                .map(|(sb, bld)| {
                                    sb.samples.iter()
                                        .map(|&(pt, _)| is_visible(chain_pos, pt, bld.id, buildings, rtree))
                                        .collect()
                                })
                                .collect()
                        };
                        let chain_old_sees = &antenna_sees[chain_ant];
                        let mut chain_delta: i64 = 0;
                        let mut chain_frac: f64 = 0.0;
                        for b in 0..n_buildings {
                            if sampled[b].perimeter < EPS { continue; }
                            let was_serviced = serviced[b];
                            let mut new_vis_len = 0.0f64;
                            for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                                let count = vis_count[b][s];
                                let loses = chain_old_sees[b][s] as u8;
                                let gains = chain_sees[b][s] as u8;
                                let new_count = count.saturating_sub(loses) + gains;
                                if new_count > 0 { new_vis_len += w; }
                            }
                            let new_cov = (new_vis_len / sampled[b].perimeter).min(1.0);
                            let now_serviced = new_cov >= tau;
                            if now_serviced && !was_serviced { chain_delta += 1; }
                            if !now_serviced && was_serviced { chain_delta -= 1; }
                            if !was_serviced { chain_frac += new_cov - coverage[b]; }
                        }
                        let chain_eff = chain_delta as f64 + chain_frac * 0.5;
                        let chain_accept = if chain_eff > 0.0 { true }
                            else { rng.gen::<f64>() < (chain_eff / temp).exp() };
                        if chain_accept {
                            for b in 0..n_buildings {
                                if sampled[b].perimeter < EPS { continue; }
                                let mut changed = false;
                                for s in 0..sampled[b].samples.len() {
                                    let o = antenna_sees[chain_ant][b][s];
                                    let n = chain_sees[b][s];
                                    if o != n {
                                        if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                                        changed = true;
                                    }
                                }
                                if changed {
                                    let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                                    let was = serviced[b];
                                    let now = new_cov >= tau;
                                    coverage[b] = new_cov;
                                    serviced[b] = now;
                                    if now && !was { score += 1; }
                                    if !now && was { score -= 1; }
                                }
                            }
                            antenna_sees[chain_ant] = chain_sees;
                            current_antennas[chain_ant] = chain_pos;
                            antenna_cand_idx[chain_ant] = chain_cand;
                            antenna_building[chain_ant] = candidates[chain_cand].building_id;
                        }
                    }
                }
            }

            if score > best_score {
                best_score = score;
                best_antennas = current_antennas.clone();
                best_serviced = serviced.clone();
                info!("  SA-timed iter {}: new best score = {}", iter, best_score);
            }
        }

        if !accept {
            stagnant_iters += 1;
        }

        temp *= cooling_rate;
        iter += 1;

        if iter % 10000 == 0 {
            let remaining = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            info!(
                "  SA-timed iter {}: current = {}, best = {}, temp = {:.4}, remaining = {:.1}s",
                iter, score, best_score, temp, remaining
            );
        }

        // Live visualization snapshot (check throttle before allocating)
        if let Some(viz) = viz { if viz.should_send() {
            // Compute per-antenna uniqueness for viz
            let viz_uniqueness: Vec<f64> = (0..k).map(|a| {
                let mut unique = 0u32;
                let mut total = 0u32;
                for b in 0..n_buildings {
                    for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                        if sees {
                            total += 1;
                            if vis_count[b][s] == 1 { unique += 1; }
                        }
                    }
                }
                if total > 0 { unique as f64 / total as f64 } else { 0.0 }
            }).collect();

            viz.try_send(VizSnapshot {
                tau, k,
                phase: VizPhase::SATimed,
                iteration: iter,
                temperature: temp,
                score, best_score, n_buildings,
                antennas: current_antennas.iter().map(|p| [p.x, p.y]).collect(),
                coverage: coverage.clone(),
                moves_total, moves_accepted, moves_by_type, accepted_by_type,
                elapsed_secs: sa_start.elapsed().as_secs_f64(),
                levy_scale: if levy_scale > 0.0 { levy_scale * (temp / initial_temp).max(0.01) } else { 0.0 },
                tiles: None,
                last_move: last_accepted_move.take(),
                newly_serviced: viz_newly_serviced,
                time_budget: 0.0,
                recent_deltas: recent_deltas.clone(),
                antenna_uniqueness: viz_uniqueness,
                near_threshold_count: near_threshold.len(),
                stagnant_iters,
            });
            viz_newly_serviced = 0;
        }}
    }

    // Build serviced list from tracked best_serviced vec (avoids expensive recompute).
    let serviced_ids: Vec<usize> = best_serviced.iter().enumerate()
        .filter(|(_, &s)| s)
        .map(|(i, _)| i)
        .collect();
    info!("SA-timed complete: {} iters, best score = {}", iter, best_score);

    Solution {
        antennas: best_antennas,
        serviced_buildings: serviced_ids,
        service_score: best_score,
    }
}

/// Perturb a solution by randomly replacing a fraction of antennas with fresh
/// GRASP-style picks. This provides diverse starting points near a known-good region.
pub fn perturb_solution(
    solution: &Solution,
    fraction: f64,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    vis_table: Option<&VisibilityTable>,
    rng: &mut impl Rng,
) -> Solution {
    let k = solution.antennas.len();
    let n_remove = ((k as f64 * fraction).round() as usize).max(1).min(k);

    // Pick which antenna indices to remove
    let mut indices: Vec<usize> = (0..k).collect();
    indices.shuffle(rng);
    let remove_set: std::collections::HashSet<usize> =
        indices[..n_remove].iter().copied().collect();

    // Build coverage state from the antennas we keep
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
    let mut kept_antennas: Vec<Point> = Vec::with_capacity(k);

    let find_cand = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    for (i, &ant) in solution.antennas.iter().enumerate() {
        if !remove_set.contains(&i) {
            kept_antennas.push(ant);
            if let Some(vt) = vis_table {
                state.place_antenna_from_table(find_cand(&ant), tau, vt);
            } else {
                state.place_antenna_ranged(ant, tau, None);
            }
        }
    }

    // Fill removed slots with GRASP-style picks (RCL with alpha=0.3)
    let alpha = 0.3;
    for _ in 0..n_remove {
        let gains: Vec<(usize, OrderedFloat<f64>, usize)> = if let Some(vt) = vis_table {
            candidates.par_iter().enumerate()
                .map(|(ci, _)| {
                    let (bg, fg) = state.marginal_gain_from_table(ci, tau, vt);
                    (bg, fg, ci)
                })
                .collect()
        } else {
            candidates.par_iter().enumerate()
                .map(|(ci, cand)| {
                    let (bg, fg) = state.marginal_gain_ranged(cand.position, tau, None);
                    (bg, fg, ci)
                })
                .collect()
        };

        let best = gains.iter().max().copied();
        let (best_bg, best_fg, _) = match best {
            Some(b) => b,
            None => break,
        };

        if best_bg == 0 && best_fg.into_inner() < 1e-9 {
            // No improvement, just pick a random candidate
            let ci = rng.gen_range(0..candidates.len());
            kept_antennas.push(candidates[ci].position);
            if let Some(vt) = vis_table {
                state.place_antenna_from_table(ci, tau, vt);
            } else {
                state.place_antenna_ranged(candidates[ci].position, tau, None);
            }
            continue;
        }

        let threshold_bg = ((1.0 - alpha) * best_bg as f64) as usize;
        let threshold_fg = OrderedFloat(best_fg.into_inner() * (1.0 - alpha));
        let rcl: Vec<usize> = gains.iter()
            .filter(|&&(bg, fg, _)| (bg, fg) >= (threshold_bg, threshold_fg))
            .map(|&(_, _, ci)| ci)
            .collect();

        let chosen_ci = if rcl.is_empty() {
            rng.gen_range(0..candidates.len())
        } else {
            rcl[rng.gen_range(0..rcl.len())]
        };

        kept_antennas.push(candidates[chosen_ci].position);
        if let Some(vt) = vis_table {
            state.place_antenna_from_table(chosen_ci, tau, vt);
        } else {
            state.place_antenna_ranged(candidates[chosen_ci].position, tau, None);
        }
    }

    Solution {
        antennas: kept_antennas,
        serviced_buildings: state.serviced_ids(),
        service_score: state.service_score(),
    }
}

/// SA restart loop: orchestrates multiple SA phases until a deadline.
///
/// Adaptive restart strategy:
/// - Runs SA in phases with a time budget per phase.
/// - After each phase, if no improvement for `stagnation_restarts` consecutive
///   phases, switches to **reheat mode**: restarts from the global best with
///   fresh temperature (no perturbation, no GRASP). This keeps the good
///   solution and just re-enables uphill moves.
/// - If a perturbation/GRASP restart does improve, the stagnation counter resets.
pub fn sa_restart_loop(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    viz: Option<&VizSender>,
    strategy: RestartStrategy,
    levy_scale_frac: f64,
) -> Solution {
    // "Never" strategy: run a single SA phase until the deadline.
    if strategy == RestartStrategy::Never {
        info!("SA restart strategy: never (single long run)");
        let eff_temp = if tau >= 0.6 { initial_temp * 2.0 } else { initial_temp };
        return simulated_annealing_timed(
            initial, tau, buildings, candidates, rtree,
            deadline, eff_temp, vis_table, samples_per_unit, viz, levy_scale_frac, 0,
        );
    }

    let mut rng = thread_rng();
    let mut global_best = initial.clone();
    let n_buildings = buildings.len();
    let mut restart_count = 0u32;
    let mut stagnant_count = 0u32;
    let stagnation_threshold = match strategy {
        RestartStrategy::Adaptive { stagnation_threshold: t } => t,
        _ => u32::MAX, // Reheat/Always never switch via stagnation
    };

    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now).as_secs_f64();

        if remaining < 5.0 {
            break;
        }
        let phase_duration_secs = remaining.min(60.0).min(remaining / 4.0).max(10.0);
        let phase_deadline = now + std::time::Duration::from_secs_f64(phase_duration_secs);
        let phase_deadline = if phase_deadline > deadline { deadline } else { phase_deadline };

        // Choose starting solution for this phase
        let use_reheat = match strategy {
            RestartStrategy::Reheat => true,
            RestartStrategy::Always => false,
            RestartStrategy::Adaptive { .. } => stagnant_count >= stagnation_threshold,
            RestartStrategy::Never => unreachable!(),
        };

        let start_solution = if restart_count == 0 {
            initial.clone()
        } else if use_reheat {
            info!("  Restart {}: REHEAT from global best (stagnant for {} phases)",
                restart_count, stagnant_count);
            global_best.clone()
        } else {
            let roll: f64 = rng.gen();
            if roll < 0.6 {
                let frac = 0.1 + rng.gen::<f64>() * 0.1;
                info!("  Restart {}: perturbed best (removing {:.0}% of {} antennas)",
                    restart_count, frac * 100.0, global_best.antennas.len());
                perturb_solution(
                    &global_best, frac, tau, buildings, candidates, rtree,
                    samples_per_unit, vis_table, &mut rng,
                )
            } else {
                info!("  Restart {}: fresh GRASP construction", restart_count);
                grasp_construction(
                    global_best.antennas.len(), tau, buildings, candidates, rtree,
                    samples_per_unit, 0.3, &mut rng, vis_table, Some(deadline),
                )
            }
        };

        let eff_temp = if tau >= 0.6 { initial_temp * 2.0 } else { initial_temp };

        // Notify viz of restart
        if let Some(viz) = viz {
            let k = start_solution.antennas.len();
            let phase_label = if stagnant_count >= stagnation_threshold {
                VizPhase::SARestart { restart_num: restart_count }  // reheat
            } else {
                VizPhase::SARestart { restart_num: restart_count }
            };
            viz.force_send(VizSnapshot {
                tau, k,
                phase: phase_label,
                iteration: 0,
                temperature: eff_temp,
                score: start_solution.service_score,
                best_score: global_best.service_score,
                n_buildings,
                antennas: start_solution.antennas.iter().map(|p| [p.x, p.y]).collect(),
                coverage: vec![],
                moves_total: 0, moves_accepted: 0,
                moves_by_type: [0, 0, 0, 0], accepted_by_type: [0, 0, 0, 0],
                elapsed_secs: deadline.saturating_duration_since(Instant::now()).as_secs_f64(),
                levy_scale: 0.0,
                tiles: None,
                last_move: None, newly_serviced: 0, time_budget: 0.0,
                recent_deltas: Vec::new(), antenna_uniqueness: Vec::new(),
                near_threshold_count: 0, stagnant_iters: 0,
            });
        }

        // Skip SA if already perfect
        if start_solution.service_score >= n_buildings {
            if start_solution.service_score > global_best.service_score {
                global_best = start_solution;
            }
            info!("  All {} buildings serviced — no further improvement possible", n_buildings);
            break;
        }

        let phase_result = simulated_annealing_timed(
            start_solution,
            tau,
            buildings,
            candidates,
            rtree,
            phase_deadline,
            eff_temp,
            vis_table,
            samples_per_unit,
            viz,
            levy_scale_frac,
            0,
        );

        if phase_result.service_score > global_best.service_score {
            info!("  Restart {} improved: {} → {} (+{})",
                restart_count, global_best.service_score, phase_result.service_score,
                phase_result.service_score - global_best.service_score);
            global_best = phase_result;
            stagnant_count = 0; // reset stagnation on improvement
        } else {
            info!("  Restart {} no improvement (phase best = {}, global best = {})",
                restart_count, phase_result.service_score, global_best.service_score);
            stagnant_count += 1;
        }

        restart_count += 1;

        if global_best.service_score >= n_buildings {
            info!("  All {} buildings serviced after {} restarts", n_buildings, restart_count);
            break;
        }
    }

    info!("SA restart loop complete: {} restarts ({} stagnant), best score = {}/{}",
        restart_count, stagnant_count, global_best.service_score, n_buildings);
    global_best
}

// ---------------------------------------------------------------------------
// Cross-pollination: extract subset from larger-k solution
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Population-based memetic search
// ---------------------------------------------------------------------------

/// Memetic algorithm: maintain a population of diverse solutions, evolve them
/// via crossover (greedy recombination) and mutation (short SA).
///
/// Crossover: given two parent solutions with k antennas each, pool all 2k
/// positions and greedily select the best k. This naturally combines the
/// best antenna placements from both parents.
///
/// The population is initialized with diverse GRASP constructions + the
/// initial (greedy+backtracking) solution.
pub fn memetic_search(
    initial: Solution,
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    levy_scale_frac: f64,
    pop_size: usize,
    sa_seconds: f64,
    viz: Option<&VizSender>,
) -> Solution {
    let mut rng = thread_rng();
    let n_buildings = buildings.len();
    let init_start = Instant::now();

    // --- Phase 1: Initialize population with diverse solutions ---
    info!("Memetic: initializing population of {} (deadline in {:.0}s)",
        pop_size, deadline.saturating_duration_since(Instant::now()).as_secs_f64());

    let mut population: Vec<Solution> = Vec::with_capacity(pop_size);
    population.push(initial.clone()); // seed #0: the greedy+backtracking solution

    for i in 1..pop_size {
        if Instant::now() >= deadline { break; }
        let alpha = 0.15 + (i as f64 / pop_size as f64) * 0.4; // spread alpha 0.15-0.55
        let mut sol = grasp_construction(
            k, tau, buildings, candidates, rtree,
            samples_per_unit, alpha, &mut rng, vis_table, Some(deadline),
        );
        backtracking_refinement(&mut sol, tau, buildings, candidates, rtree,
            samples_per_unit, vis_table, Some(deadline));
        info!("  Pop init #{}: score={} (alpha={:.2})", i, sol.service_score, alpha);
        population.push(sol);
    }

    population.sort_by(|a, b| b.service_score.cmp(&a.service_score));
    let init_elapsed = init_start.elapsed().as_secs_f64();
    info!("Memetic: population initialized in {:.1}s, best={}, worst={}",
        init_elapsed,
        population.first().map_or(0, |s| s.service_score),
        population.last().map_or(0, |s| s.service_score));

    let mut generation = 0u32;
    let mut global_best = population[0].clone();

    // --- Phase 2: Evolve ---
    loop {
        let now = Instant::now();
        if now >= deadline { break; }
        let remaining = deadline.saturating_duration_since(now).as_secs_f64();
        if remaining < 5.0 { break; }

        // Tournament selection: pick 2 parents
        let p1 = tournament_select(&population, &mut rng);
        let mut p2 = tournament_select(&population, &mut rng);
        // Ensure different parents
        for _ in 0..5 {
            if p2 != p1 { break; }
            p2 = tournament_select(&population, &mut rng);
        }

        // Crossover: take better parent, replace redundant antennas with donor's
        let offspring = crossover_surgical(
            &population[p1], &population[p2],
            k, tau, buildings, candidates, rtree,
            samples_per_unit, vis_table, &mut rng,
        );
        let cross_score = offspring.service_score;

        // Mutation: short SA refinement
        let mutated = if sa_seconds > 0.0 && offspring.service_score < n_buildings {
            let sa_budget = sa_seconds.min(remaining - 2.0).max(1.0);
            let sa_deadline = Instant::now() + std::time::Duration::from_secs_f64(sa_budget);
            let sa_deadline = std::cmp::min(sa_deadline, deadline);
            let eff_temp = if tau >= 0.6 { initial_temp * 2.0 } else { initial_temp };
            simulated_annealing_timed(
                offspring, tau, buildings, candidates, rtree,
                sa_deadline, eff_temp, vis_table, samples_per_unit,
                viz, levy_scale_frac, 0,
            )
        } else {
            offspring
        };

        // Replace worst in population if offspring is better
        let worst_score = population.last().map_or(0, |s| s.service_score);
        if mutated.service_score > worst_score {
            let pop_len = population.len();
            population[pop_len - 1] = mutated.clone();
            population.sort_by(|a, b| b.service_score.cmp(&a.service_score));
        }

        if mutated.service_score > global_best.service_score {
            info!("  Gen {}: NEW BEST {} (cross={}, parents=[{}]#{} x [{}]#{})",
                generation, mutated.service_score, cross_score,
                population[p1].service_score, p1,
                population[p2].service_score, p2);
            global_best = mutated;
        } else if generation % 5 == 0 {
            info!("  Gen {}: {} (cross={}, best={}, pop=[{}..{}])",
                generation, mutated.service_score, cross_score,
                global_best.service_score,
                population.first().map_or(0, |s| s.service_score),
                population.last().map_or(0, |s| s.service_score));
        }

        generation += 1;

        if global_best.service_score >= n_buildings {
            info!("  All buildings serviced after {} generations", generation);
            break;
        }
    }

    info!("Memetic complete: {} generations, best score = {}/{}, pop=[{}..{}]",
        generation, global_best.service_score, n_buildings,
        population.first().map_or(0, |s| s.service_score),
        population.last().map_or(0, |s| s.service_score));
    global_best
}

/// Tournament selection: pick 3 random individuals, return the index of the best.
fn tournament_select(population: &[Solution], rng: &mut impl Rng) -> usize {
    let n = population.len();
    let mut best_idx = rng.gen_range(0..n);
    for _ in 0..2 {
        let idx = rng.gen_range(0..n);
        if population[idx].service_score > population[best_idx].service_score {
            best_idx = idx;
        }
    }
    best_idx
}

/// Crossover: take the better parent, replace its most-redundant antennas
/// with the other parent's most-unique antennas. This surgically combines
/// the best traits without destroying the solution structure.
fn crossover_surgical(
    parent_a: &Solution,
    parent_b: &Solution,
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    vis_table: Option<&VisibilityTable>,
    rng: &mut impl Rng,
) -> Solution {
    // Better parent is the base, worse parent donates antennas
    let (base, donor) = if parent_a.service_score >= parent_b.service_score {
        (parent_a, parent_b)
    } else {
        (parent_b, parent_a)
    };

    // Replace 20-40% of base's antennas with donor's
    let n_replace = ((k as f64 * (0.2 + rng.gen::<f64>() * 0.2)).round() as usize).max(1).min(k);

    let sampled: Vec<SampledBuilding> = buildings.iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();
    let n_buildings = buildings.len();

    // Find candidate indices for base solution
    let find_cand_idx = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    // Build vis_count for base solution
    let base_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
        base.antennas.iter()
            .map(|ant| {
                let ci = find_cand_idx(ant);
                vt.expand(ci, n_buildings)
            })
            .collect()
    } else {
        base.antennas.iter()
            .map(|&ant_pos| {
                sampled.iter().zip(buildings.iter())
                    .map(|(sb, bld)| {
                        sb.samples.iter()
                            .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    };

    let mut vis_count: Vec<Vec<u8>> = sampled.iter()
        .map(|sb| vec![0u8; sb.samples.len()])
        .collect();
    for sees in &base_sees {
        for (b, b_sees) in sees.iter().enumerate() {
            for (s, &v) in b_sees.iter().enumerate() {
                if v { vis_count[b][s] = vis_count[b][s].saturating_add(1); }
            }
        }
    }

    // Score each base antenna by redundancy (high = safe to remove)
    let mut redundancy: Vec<(usize, f64)> = (0..k).map(|a| {
        let mut redundant = 0u32;
        let mut total = 0u32;
        for b in 0..n_buildings {
            for (s, &sees) in base_sees[a][b].iter().enumerate() {
                if sees {
                    total += 1;
                    if vis_count[b][s] > 1 { redundant += 1; }
                }
            }
        }
        let r = if total > 0 { redundant as f64 / total as f64 } else { 1.0 };
        (a, r)
    }).collect();
    redundancy.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); // most redundant first

    // Remove the n_replace most redundant antennas
    let remove_set: std::collections::HashSet<usize> = redundancy[..n_replace]
        .iter().map(|&(a, _)| a).collect();

    let mut new_antennas: Vec<Point> = base.antennas.iter().enumerate()
        .filter(|(i, _)| !remove_set.contains(i))
        .map(|(_, &p)| p)
        .collect();

    // Add donor's antennas that are most different from what we kept
    // (furthest from any kept antenna)
    let mut donor_ranked: Vec<(usize, f64)> = donor.antennas.iter().enumerate()
        .map(|(i, &ant)| {
            let min_dist = new_antennas.iter()
                .map(|&kept| (kept.x - ant.x).powi(2) + (kept.y - ant.y).powi(2))
                .fold(f64::MAX, f64::min);
            (i, min_dist)
        })
        .collect();
    donor_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap()); // most distant first

    for &(di, _) in donor_ranked.iter().take(n_replace) {
        new_antennas.push(donor.antennas[di]);
    }

    // Evaluate the combined solution
    let serviced = compute_serviced_buildings(&new_antennas, tau, buildings, rtree, samples_per_unit);
    let score = serviced.len();
    Solution {
        antennas: new_antennas,
        serviced_buildings: serviced,
        service_score: score,
    }
}

// ---------------------------------------------------------------------------
// Iterated greedy: diverse full reconstructions + short SA refinement
// ---------------------------------------------------------------------------

/// Iterated greedy: alternates between large-scale destruction (removing 40-60%
/// of antennas) and reconstruction (GRASP rebuild) + short SA refinement.
///
/// Unlike pure iterated GRASP (which starts from scratch each time), this
/// preserves the strong greedy+backtracking structure and only reshuffles a
/// portion each iteration. This explores diverse configurations while
/// keeping the good parts of the solution.
///
/// The `sa_seconds` parameter controls SA refinement per iteration.
pub fn iterated_greedy(
    initial: Solution,
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    sa_seconds: f64,
    levy_scale_frac: f64,
    viz: Option<&VizSender>,
) -> Solution {
    let mut rng = thread_rng();
    let n_buildings = buildings.len();
    let mut global_best = initial;
    let mut iteration = 0u32;

    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now).as_secs_f64();
        if remaining < 3.0 {
            break;
        }

        // --- Destroy: remove 20-40% of antennas from the best solution ---
        let destroy_frac = 0.2 + rng.gen::<f64>() * 0.2;
        let n_remove = ((k as f64 * destroy_frac).round() as usize).max(1).min(k);
        let n_keep = k - n_remove;

        // Keep the least-redundant antennas (most unique coverage).
        // Score each antenna by how many samples it uniquely covers.
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
            .collect();

        // Build vis_count for current best solution
        let find_cand_idx = |pos: &Point| -> usize {
            candidates.iter().enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                    let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                    da.partial_cmp(&db).unwrap()
                })
                .map_or(0, |(i, _)| i)
        };

        let antenna_cand_idx: Vec<usize> = global_best.antennas.iter()
            .map(|ant| find_cand_idx(ant))
            .collect();

        let antenna_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
            antenna_cand_idx.iter()
                .map(|&ci| vt.expand(ci, n_buildings))
                .collect()
        } else {
            global_best.antennas.iter()
                .map(|&ant_pos| {
                    sampled.iter().zip(buildings.iter())
                        .map(|(sb, bld)| {
                            sb.samples.iter()
                                .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };

        // Count unique coverage per antenna
        let mut vis_count: Vec<Vec<u8>> = sampled.iter()
            .map(|sb| vec![0u8; sb.samples.len()])
            .collect();
        for sees in &antenna_sees {
            for (b, b_sees) in sees.iter().enumerate() {
                for (s, &v) in b_sees.iter().enumerate() {
                    if v { vis_count[b][s] = vis_count[b][s].saturating_add(1); }
                }
            }
        }

        let mut uniqueness: Vec<(usize, u32)> = (0..k).map(|a| {
            let mut unique = 0u32;
            for b in 0..n_buildings {
                for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                    if sees && vis_count[b][s] == 1 { unique += 1; }
                }
            }
            (a, unique)
        }).collect();

        // Sort by uniqueness descending — keep the most unique, remove the rest
        uniqueness.sort_by(|a, b| b.1.cmp(&a.1));
        let kept_indices: Vec<usize> = uniqueness[..n_keep].iter().map(|&(a, _)| a).collect();
        let kept_antennas: Vec<Point> = kept_indices.iter().map(|&a| global_best.antennas[a]).collect();

        // --- Rebuild: use GRASP to fill the removed slots ---
        // Build a coverage state from just the kept antennas, then greedily add more
        let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
        for &ant in &kept_antennas {
            if let Some(vt) = vis_table {
                // Find candidate index for this antenna
                let ci = find_cand_idx(&ant);
                state.place_antenna_from_table(ci, tau, vt);
            } else {
                state.place_antenna(ant, tau);
            }
        }

        // Greedy/GRASP fill for the remaining n_remove slots
        let alpha = 0.2 + rng.gen::<f64>() * 0.3;
        let mut rebuilt_antennas = kept_antennas.clone();
        for _ in 0..n_remove {
            if let Some(vt) = vis_table {
                // Evaluate all candidates and pick from RCL
                let gains: Vec<(usize, (usize, OrderedFloat<f64>))> = candidates.par_iter()
                    .enumerate()
                    .map(|(ci, _)| {
                        let g = state.marginal_gain_from_table(ci, tau, vt);
                        (ci, g)
                    })
                    .collect();

                let best_gain = gains.iter()
                    .map(|(_, (bg, _))| *bg)
                    .max()
                    .unwrap_or(0);

                let threshold_gain = ((best_gain as f64) * (1.0 - alpha)).ceil() as usize;
                let rcl: Vec<usize> = gains.iter()
                    .filter(|(_, (bg, _))| *bg >= threshold_gain)
                    .map(|(ci, _)| *ci)
                    .collect();

                let chosen_ci = if rcl.is_empty() {
                    gains.iter().max_by_key(|(_, g)| g).map(|(ci, _)| *ci).unwrap_or(0)
                } else {
                    rcl[rng.gen_range(0..rcl.len())]
                };

                let pos = candidates[chosen_ci].position;
                state.place_antenna_from_table(chosen_ci, tau, vt);
                rebuilt_antennas.push(pos);
            } else {
                // No vis_table — just pick a random candidate on a near-threshold building
                let ci = rng.gen_range(0..candidates.len());
                let pos = candidates[ci].position;
                state.place_antenna(pos, tau);
                rebuilt_antennas.push(pos);
            }
        }

        let rebuild_score = state.service_score();
        let rebuilt_serviced = state.serviced_ids();
        let rebuilt_solution = Solution {
            antennas: rebuilt_antennas,
            serviced_buildings: rebuilt_serviced,
            service_score: rebuild_score,
        };

        // --- Optional short SA refinement ---
        let refined = if sa_seconds > 0.0 && rebuild_score < n_buildings {
            let sa_budget = sa_seconds.min(remaining - 1.0).max(1.0);
            let sa_deadline = Instant::now() + std::time::Duration::from_secs_f64(sa_budget);
            let sa_deadline = std::cmp::min(sa_deadline, deadline);
            let eff_temp = if tau >= 0.6 { initial_temp * 2.0 } else { initial_temp };

            simulated_annealing_timed(
                rebuilt_solution, tau, buildings, candidates, rtree,
                sa_deadline, eff_temp, vis_table, samples_per_unit,
                viz, levy_scale_frac, 0,
            )
        } else {
            rebuilt_solution
        };

        if refined.service_score > global_best.service_score {
            info!("  Iterated greedy #{}: NEW BEST {} (rebuild={}, destroy={:.0}%, alpha={:.2})",
                iteration, refined.service_score, rebuild_score,
                destroy_frac * 100.0, alpha);
            global_best = refined;
        } else {
            info!("  Iterated greedy #{}: {} (rebuild={}, best={})",
                iteration, refined.service_score, rebuild_score,
                global_best.service_score);
        }

        iteration += 1;

        if global_best.service_score >= n_buildings {
            info!("  All buildings serviced after {} iterations", iteration);
            break;
        }
    }

    info!("Iterated greedy complete: {} iterations, best score = {}/{}",
        iteration, global_best.service_score, n_buildings);
    global_best
}

// ---------------------------------------------------------------------------
// Corridor method: fix most antennas, optimize a small subset at a time
// ---------------------------------------------------------------------------

/// Corridor method: systematically optimize small subsets of antennas.
///
/// Repeatedly:
/// 1. Pick the `corridor_size` (3-5) most redundant antennas
/// 2. Remove them from the solution
/// 3. Greedily re-place them (k=1 greedy for each slot)
/// 4. If improved, keep. Otherwise restore.
/// 5. Rotate to different corridors via different redundancy rankings.
///
/// This is like LNS but more systematic — each corridor is a small
/// optimization subproblem that can be solved exactly with greedy.
pub fn corridor_refinement(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
    corridor_size: usize,
    viz: Option<&VizSender>,
) -> Solution {
    let mut rng = thread_rng();
    let n_buildings = buildings.len();
    let k = initial.antennas.len();
    if k == 0 || candidates.is_empty() || corridor_size == 0 {
        return initial;
    }
    let effective_corridor = corridor_size.min(k);

    let sampled: Vec<SampledBuilding> = buildings.iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    let find_cand_idx = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let mut global_best = initial;
    let mut iteration = 0u32;
    let mut no_improve_count = 0u32;

    info!("Corridor refinement starting: score={}/{}, k={}, corridor_size={}, deadline in {:.1}s",
        global_best.service_score, n_buildings, k, effective_corridor,
        deadline.saturating_duration_since(Instant::now()).as_secs_f64());

    loop {
        let now = Instant::now();
        if now >= deadline { break; }
        let remaining = deadline.saturating_duration_since(now).as_secs_f64();
        if remaining < 2.0 { break; }

        // Build per-antenna visibility for current best solution
        let antenna_cand_idx: Vec<usize> = global_best.antennas.iter()
            .map(|ant| find_cand_idx(ant))
            .collect();

        let antenna_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
            antenna_cand_idx.iter()
                .map(|&ci| vt.expand(ci, n_buildings))
                .collect()
        } else {
            global_best.antennas.iter()
                .map(|&ant_pos| {
                    sampled.iter().zip(buildings.iter())
                        .map(|(sb, bld)| {
                            sb.samples.iter()
                                .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                                .collect()
                        })
                        .collect()
                })
                .collect()
        };

        // Build vis_count
        let mut vis_count: Vec<Vec<u8>> = sampled.iter()
            .map(|sb| vec![0u8; sb.samples.len()])
            .collect();
        for sees in &antenna_sees {
            for (b, b_sees) in sees.iter().enumerate() {
                for (s, &v) in b_sees.iter().enumerate() {
                    if v { vis_count[b][s] = vis_count[b][s].saturating_add(1); }
                }
            }
        }

        // Score each antenna by redundancy (high redundancy = most of its coverage
        // is duplicated by other antennas, making it a good removal candidate)
        let mut redundancy_scores: Vec<(usize, f64)> = (0..k).map(|a| {
            let mut redundant_weight = 0.0_f64;
            let mut total_weight = 0.0_f64;
            for b in 0..n_buildings {
                for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                    if sees {
                        let w = sampled[b].samples[s].1;
                        total_weight += w;
                        if vis_count[b][s] > 1 {
                            redundant_weight += w;
                        }
                    }
                }
            }
            let score = if total_weight > 0.0 { redundant_weight / total_weight } else { 1.0 };
            (a, score)
        }).collect();

        // Vary the corridor selection:
        // - Even iterations: pick most redundant (deterministic)
        // - Odd iterations: add randomness to explore different corridors
        if iteration % 2 == 0 || no_improve_count == 0 {
            // Deterministic: sort by redundancy descending
            redundancy_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        } else {
            // Random perturbation to explore different corridors
            for item in &mut redundancy_scores {
                item.1 += rng.gen::<f64>() * 0.3;
            }
            redundancy_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        }

        let corridor_indices: Vec<usize> = redundancy_scores[..effective_corridor]
            .iter().map(|&(a, _)| a).collect();

        // Remove corridor antennas, keep the rest
        let remove_set: std::collections::HashSet<usize> =
            corridor_indices.iter().copied().collect();

        // Build coverage state from kept antennas
        let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
        let mut kept_antennas: Vec<Point> = Vec::with_capacity(k);

        for (i, &ant) in global_best.antennas.iter().enumerate() {
            if !remove_set.contains(&i) {
                kept_antennas.push(ant);
                if let Some(vt) = vis_table {
                    state.place_antenna_from_table(find_cand_idx(&ant), tau, vt);
                } else {
                    state.place_antenna_ranged(ant, tau, None);
                }
            }
        }

        let score_before_refill = state.service_score();

        // Greedily re-place the removed antennas (pure greedy, no randomness)
        let mut refilled_antennas = kept_antennas.clone();
        for _ in 0..effective_corridor {
            if Instant::now() >= deadline { break; }

            // Find best candidate
            let best = if let Some(vt) = vis_table {
                candidates.par_iter().enumerate()
                    .map(|(ci, _)| {
                        let (bg, fg) = state.marginal_gain_from_table(ci, tau, vt);
                        (bg, fg, ci)
                    })
                    .max()
            } else {
                candidates.par_iter().enumerate()
                    .map(|(ci, c)| {
                        let (bg, fg) = state.marginal_gain_ranged(c.position, tau, None);
                        (bg, fg, ci)
                    })
                    .max()
            };

            if let Some((_bg, _fg, ci)) = best {
                let pos = candidates[ci].position;
                refilled_antennas.push(pos);
                if let Some(vt) = vis_table {
                    state.place_antenna_from_table(ci, tau, vt);
                } else {
                    state.place_antenna(pos, tau);
                }
            }
        }

        let new_score = state.service_score();
        let new_solution = Solution {
            antennas: refilled_antennas,
            serviced_buildings: state.serviced_ids(),
            service_score: new_score,
        };

        if new_score > global_best.service_score {
            info!("  Corridor #{}: IMPROVED {} → {} (removed {} antennas, pre-refill={})",
                iteration, global_best.service_score, new_score,
                effective_corridor, score_before_refill);
            global_best = new_solution;
            no_improve_count = 0;

            // Send viz update
            if let Some(viz) = viz {
                viz.force_send(VizSnapshot {
                    tau, k,
                    phase: VizPhase::SA,
                    iteration: iteration as u64,
                    temperature: 0.0,
                    score: new_score,
                    best_score: new_score,
                    n_buildings,
                    antennas: global_best.antennas.iter().map(|p| [p.x, p.y]).collect(),
                    coverage: vec![],
                    moves_total: iteration as u64, moves_accepted: 0,
                    moves_by_type: [0; 4], accepted_by_type: [0; 4],
                    elapsed_secs: deadline.saturating_duration_since(Instant::now()).as_secs_f64(),
                    levy_scale: 0.0,
                    tiles: None,
                    last_move: None, newly_serviced: 0, time_budget: 0.0,
                recent_deltas: Vec::new(), antenna_uniqueness: Vec::new(),
                near_threshold_count: 0, stagnant_iters: 0,
                });
            }
        } else {
            no_improve_count += 1;
            if iteration % 10 == 0 {
                info!("  Corridor #{}: no improvement (score={}, best={}, no_improve={})",
                    iteration, new_score, global_best.service_score, no_improve_count);
            }
        }

        // Early exit if perfect
        if global_best.service_score >= n_buildings {
            info!("  Corridor: all {} buildings serviced after {} iterations", n_buildings, iteration);
            break;
        }

        iteration += 1;
    }

    info!("Corridor refinement complete: {} iterations, best score = {}/{}",
        iteration, global_best.service_score, n_buildings);
    global_best
}

// ---------------------------------------------------------------------------
// Cross-pollination: extract subset from larger-k solution
// ---------------------------------------------------------------------------

/// Greedy-drop: from a larger solution with k antennas, repeatedly remove the
/// antenna whose removal causes the least score decrease, until target_k
/// antennas remain.
///
/// Used for cross-pollination: a good k=200 solution contains a good k=100
/// subset. This extracts that subset efficiently.
pub fn extract_subset(
    solution: &Solution,
    target_k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
) -> Solution {
    let k = solution.antennas.len();
    if target_k >= k {
        return solution.clone();
    }

    let n_buildings = buildings.len();
    let sampled: Vec<SampledBuilding> = buildings
        .iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    // Find candidate indices for each antenna
    let find_cand_idx = |pos: &Point| -> usize {
        candidates
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let antenna_cand_idx: Vec<usize> = solution
        .antennas
        .iter()
        .map(|ant| find_cand_idx(ant))
        .collect();

    // Build per-antenna visibility: antenna_sees[ant][building][sample]
    let antenna_sees: Vec<Vec<Vec<bool>>> = if let Some(vt) = vis_table {
        antenna_cand_idx
            .iter()
            .map(|&ci| vt.expand(ci, n_buildings))
            .collect()
    } else {
        solution
            .antennas
            .iter()
            .map(|&ant_pos| {
                sampled
                    .iter()
                    .zip(buildings.iter())
                    .map(|(sb, bld)| {
                        sb.samples
                            .iter()
                            .map(|&(pt, _)| is_visible(ant_pos, pt, bld.id, buildings, rtree))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    };

    // Build vis_count[building][sample] = number of active antennas seeing it
    let mut vis_count: Vec<Vec<u8>> = sampled
        .iter()
        .map(|sb| vec![0u8; sb.samples.len()])
        .collect();
    let mut active: Vec<bool> = vec![true; k];

    for (ant_idx, sees) in antenna_sees.iter().enumerate() {
        if !active[ant_idx] {
            continue;
        }
        for (b, b_sees) in sees.iter().enumerate() {
            for (s, &v) in b_sees.iter().enumerate() {
                if v {
                    vis_count[b][s] = vis_count[b][s].saturating_add(1);
                }
            }
        }
    }

    let n_to_remove = k - target_k;

    for _round in 0..n_to_remove {
        // Find the active antenna whose removal causes the least score loss
        let mut best_remove: Option<usize> = None;
        let mut best_score_after = 0usize;

        for ant_idx in 0..k {
            if !active[ant_idx] {
                continue;
            }

            // Compute score if we remove this antenna
            let mut score_after = 0usize;
            for b in 0..n_buildings {
                if sampled[b].perimeter < EPS {
                    score_after += 1; // degenerate buildings always count
                    continue;
                }
                let sees = &antenna_sees[ant_idx][b];
                let mut vis_len = 0.0f64;
                for (s, &(_, w)) in sampled[b].samples.iter().enumerate() {
                    let count = vis_count[b][s];
                    let loses = sees[s] as u8;
                    if count > loses {
                        vis_len += w;
                    }
                }
                let cov = (vis_len / sampled[b].perimeter).min(1.0);
                if cov >= tau {
                    score_after += 1;
                }
            }

            if best_remove.is_none() || score_after > best_score_after {
                best_remove = Some(ant_idx);
                best_score_after = score_after;
            }
        }

        // Remove the chosen antenna
        let remove_idx = best_remove.unwrap();
        active[remove_idx] = false;
        for b in 0..n_buildings {
            for (s, &v) in antenna_sees[remove_idx][b].iter().enumerate() {
                if v {
                    vis_count[b][s] -= 1;
                }
            }
        }
    }

    // Build the final solution from remaining active antennas
    let remaining_antennas: Vec<Point> = (0..k)
        .filter(|&i| active[i])
        .map(|i| solution.antennas[i])
        .collect();

    let serviced = compute_serviced_buildings(&remaining_antennas, tau, buildings, rtree, samples_per_unit);
    let score = serviced.len();

    Solution {
        antennas: remaining_antennas,
        serviced_buildings: serviced,
        service_score: score,
    }
}

/// Extend a smaller-k solution to target_k by greedy-filling the remaining slots.
/// Used to enforce monotonicity: if k_small scores better than k_large, we extend
/// k_small's solution to k_large antennas, guaranteeing score(k_large) >= score(k_small).
pub fn extend_solution(
    solution: &Solution,
    target_k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    vis_table: Option<&VisibilityTable>,
    samples_per_unit: f64,
) -> Solution {
    let current_k = solution.antennas.len();
    if target_k <= current_k {
        return solution.clone();
    }

    // Warm-start a CoverageState with the existing antennas
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
    for (i, &ant) in solution.antennas.iter().enumerate() {
        if let Some(vt) = vis_table {
            // Find the candidate index for this antenna position
            let ci = candidates.iter().enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.position.x - ant.x).powi(2) + (a.position.y - ant.y).powi(2);
                    let db = (b.position.x - ant.x).powi(2) + (b.position.y - ant.y).powi(2);
                    da.partial_cmp(&db).unwrap()
                })
                .map_or(0, |(idx, _)| idx);
            state.place_antenna_from_table(ci, tau, vt);
        } else {
            state.place_antenna(ant, tau);
        }
        let _ = i; // suppress unused warning
    }

    let mut placed_antennas = solution.antennas.clone();
    let existing_positions: std::collections::HashSet<usize> = if let Some(_vt) = vis_table {
        solution.antennas.iter().map(|ant| {
            candidates.iter().enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.position.x - ant.x).powi(2) + (a.position.y - ant.y).powi(2);
                    let db = (b.position.x - ant.x).powi(2) + (b.position.y - ant.y).powi(2);
                    da.partial_cmp(&db).unwrap()
                })
                .map_or(0, |(idx, _)| idx)
        }).collect()
    } else {
        std::collections::HashSet::new()
    };

    let slots_to_fill = target_k - current_k;
    for _round in 0..slots_to_fill {
        // Find the best candidate (greedy: highest marginal gain)
        let best = if let Some(vt) = vis_table {
            candidates.par_iter().enumerate()
                .filter(|(ci, _)| !existing_positions.contains(ci))
                .map(|(ci, _)| {
                    let (bg, fg) = state.marginal_gain_from_table(ci, tau, vt);
                    (bg, fg, ci)
                })
                .max()
        } else {
            candidates.par_iter().enumerate()
                .map(|(ci, c)| {
                    let (bg, fg) = state.marginal_gain_ranged(c.position, tau, None);
                    (bg, fg, ci)
                })
                .max()
        };

        if let Some((bg, fg, ci)) = best {
            let pos = candidates[ci].position;
            placed_antennas.push(pos);
            if let Some(vt) = vis_table {
                state.place_antenna_from_table(ci, tau, vt);
            } else {
                state.place_antenna(pos, tau);
            }
            if bg == 0 && fg.into_inner() < 1e-9 {
                break; // No further gain possible
            }
        } else {
            break;
        }
    }

    // Pad with duplicate of last antenna if we ran out of gain early
    while placed_antennas.len() < target_k {
        placed_antennas.push(*placed_antennas.last().unwrap());
    }

    let serviced = state.serviced_ids();
    let score = serviced.len();
    Solution {
        antennas: placed_antennas,
        serviced_buildings: serviced,
        service_score: score,
    }
}

/// Evaluate the service score for a set of antennas using proper union coverage.
/// Kept for use in tests and external callers; SA uses its own incremental state.
#[allow(dead_code)]
pub fn evaluate_service_score(
    antennas: &[Point],
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
) -> usize {
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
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
    samples_per_unit: f64,
) -> Vec<usize> {
    let mut state = CoverageState::new(buildings, rtree, samples_per_unit);
    for &ant in antennas {
        state.place_antenna(ant, tau);
    }
    state.serviced_ids()
}

/// Compute serviced buildings with **borderline-aware exact rescue**.
///
/// The sampled coverage pass identifies buildings whose perimeter coverage is
/// within `borderline_radius` of τ — those are exactly the cases where
/// sampling noise causes the +51.5% under-count gap observed at τ=0.5 k=50
/// on the official sample dataset.  For only those borderline buildings,
/// re-evaluate with `compute_coverage_from_set_exact` (the same precision
/// the post-hoc rescue and the competition judge use), then merge with the
/// non-borderline sampled answers.
///
/// Implementation notes — both passes (sampled + exact) iterate buildings
/// in parallel and query an antenna R-tree to find only nearby antennas
/// per building.  This is the same per-building filter the final exact
/// verify uses (main.rs) and is essential for tractability at competition
/// k values: a naïve antenna-outer/building-inner walk is O(k * n) which
/// blows up to minutes per call at k=500/1000 on 12K buildings.
///
/// `max_range` (optional) is the per-building antenna search radius.
/// Pass `bbox_diag/4` (same as the final exact-verify) for a near-lossless
/// speedup.  `None` evaluates against every antenna.
///
/// Returns `(corrected_score, serviced_ids)`.  The serviced_ids list is what
/// the verifier will see.
pub fn rescue_with_borderline_exact(
    antennas: &[Point],
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    borderline_radius: f64,
    max_range: Option<f64>,
) -> (usize, Vec<usize>) {
    use crate::coverage::SampledBuilding;
    use rstar::{RTreeObject, AABB};

    let n = buildings.len();
    if antennas.is_empty() || n == 0 {
        return (0, Vec::new());
    }

    // Antenna R-tree (degenerate AABBs over points) for per-building filtering.
    #[derive(Clone)]
    struct AntPt { x: f64, y: f64 }
    impl RTreeObject for AntPt {
        type Envelope = AABB<[f64; 2]>;
        fn envelope(&self) -> Self::Envelope {
            AABB::from_point([self.x, self.y])
        }
    }
    let antenna_pts: Vec<AntPt> = antennas.iter()
        .map(|p| AntPt { x: p.x, y: p.y })
        .collect();
    let antenna_tree = RTree::bulk_load(antenna_pts);

    let max_r = max_range.unwrap_or(f64::INFINITY);
    let max_r_sq = if max_r.is_finite() { max_r * max_r } else { f64::INFINITY };

    // Helper: collect antennas near a building
    let nearby_antennas = |bld: &Polygon| -> Vec<Point> {
        let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for v in &bld.vertices {
            if v.x < min_x { min_x = v.x; }
            if v.y < min_y { min_y = v.y; }
            if v.x > max_x { max_x = v.x; }
            if v.y > max_y { max_y = v.y; }
        }
        let query = AABB::from_corners(
            [min_x - max_r, min_y - max_r],
            [max_x + max_r, max_y + max_r],
        );
        antenna_tree.locate_in_envelope_intersecting(&query)
            .filter(|ap| {
                if max_r_sq.is_infinite() { return true; }
                bld.vertices.iter().any(|v| {
                    let dx = ap.x - v.x;
                    let dy = ap.y - v.y;
                    dx * dx + dy * dy <= max_r_sq
                })
            })
            .map(|ap| Point::new(ap.x, ap.y))
            .collect()
    };

    // Step 1: per-building sampled coverage (parallel).  Also cache the
    // per-building "nearby antennas" list — step 3 needs the same lookup
    // for borderline buildings, and re-querying the R-tree there would
    // duplicate the per-vertex distance loop.
    let coverage_and_nearby: Vec<(f64, Vec<Point>)> = (0..n).into_par_iter().map(|bid| {
        let bld = &buildings[bid];
        let nearby = nearby_antennas(bld);
        if nearby.is_empty() { return (0.0, nearby); }
        let sb = SampledBuilding::from_polygon(bld, samples_per_unit);
        let mut visible = vec![false; sb.samples.len()];
        for &ant in &nearby {
            for (i, &(pt, _)) in sb.samples.iter().enumerate() {
                if !visible[i] && is_visible(ant, pt, bld.id, buildings, rtree) {
                    visible[i] = true;
                }
            }
        }
        (sb.coverage(&visible), nearby)
    }).collect();

    let mut serviced: Vec<bool> = coverage_and_nearby.iter().map(|(c, _)| *c >= tau).collect();

    // Step 2: identify borderline buildings (sampled coverage close to τ)
    let borderline: Vec<usize> = (0..n)
        .filter(|&b| (coverage_and_nearby[b].0 - tau).abs() <= borderline_radius)
        .collect();

    // Step 3: exact-check borderline buildings reusing the cached nearby set
    if !borderline.is_empty() {
        let exact_results: Vec<bool> = borderline.par_iter().map(|&b| {
            let nearby = &coverage_and_nearby[b].1;
            if nearby.is_empty() { return false; }
            let cov = compute_coverage_from_set_exact(nearby, &buildings[b], buildings, rtree);
            cov >= tau
        }).collect();
        for (i, &b) in borderline.iter().enumerate() {
            serviced[b] = exact_results[i];
        }
    }

    let serviced_ids: Vec<usize> = serviced.iter().enumerate()
        .filter(|(_, &s)| s)
        .map(|(i, _)| i)
        .collect();
    (serviced_ids.len(), serviced_ids)
}

// ═══════════════════════════════════════════════════════════════════════════════
// Verification-aware rescue
// ═══════════════════════════════════════════════════════════════════════════════

/// Post-optimization rescue pass: re-evaluates all buildings using exact
/// (adaptive binary-search) coverage, identifies borderline buildings that
/// fail exact verification, and attempts targeted antenna adjustments to
/// push them over the threshold.
///
/// This closes the gap between the sample-based coverage used during
/// optimization and the exact coverage the competition judges will compute.
pub fn verification_rescue(
    solution: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
) -> Solution {
    use crate::visibility::{compute_coverage_from_set, compute_coverage_from_set_exact};

    let n = buildings.len();
    let k = solution.antennas.len();
    if k == 0 || n == 0 { return solution; }

    // Step 1: Exact coverage of all buildings (parallelized).
    // Use the high-precision exact method (0.01 unit resolution) for the
    // initial verification. This matches what competition judges compute.
    let exact_cov: Vec<f64> = buildings.par_iter()
        .map(|b| compute_coverage_from_set_exact(&solution.antennas, b, buildings, rtree))
        .collect();

    let verified_count = exact_cov.iter().filter(|&&c| c >= tau).count();

    // Find borderline buildings: close to τ but below in exact evaluation
    let margin = (tau * 0.15).max(0.03).min(0.10);
    let mut borderline: Vec<(usize, f64)> = (0..n)
        .filter(|&i| exact_cov[i] >= tau - margin && exact_cov[i] < tau)
        .map(|i| (i, exact_cov[i]))
        .collect();
    // Sort by coverage descending — closest to threshold first (easiest to rescue)
    borderline.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    if borderline.is_empty() {
        info!("  Verification rescue: {} verified, 0 borderline — nothing to fix", verified_count);
        return rebuild_solution_exact(&solution.antennas, tau, &exact_cov);
    }

    info!(
        "  Verification rescue: {} verified (sample claimed {}), {} borderline within {:.0}% of τ",
        verified_count, solution.service_score, borderline.len(), margin * 100.0
    );

    let mut antennas = solution.antennas.clone();
    let mut current_cov = exact_cov;
    let mut rescued = 0;

    // Build index: for each building, which candidates are on its perimeter?
    let mut candidates_by_building: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, c) in candidates.iter().enumerate() {
        if c.building_id < n {
            candidates_by_building[c.building_id].push(ci);
        }
    }

    // Step 2: Generate witness-targeted candidates for borderline buildings.
    // For each borderline building, find its uncovered perimeter points and
    // generate new candidate positions on nearby building edges that could
    // see those points. This expands the search space beyond the original
    // 5m-spaced candidates.
    let mut witness_positions: Vec<Point> = Vec::new();
    for &(bid, _) in &borderline {
        let bld = &buildings[bid];
        let perimeter = bld.perimeter();
        if perimeter < EPS { continue; }

        // Sample perimeter and find uncovered points
        for edge in bld.edges() {
            let edge_len = edge.length();
            if edge_len < EPS { continue; }
            let edge_samples = ((edge_len / 1.0).ceil() as usize).max(2);
            for si in 0..edge_samples {
                let t = (si as f64 + 0.5) / edge_samples as f64;
                let pt = edge.at(t.min(1.0 - 1e-12));
                // Check if this point is visible from any antenna
                let visible = antennas.iter().any(|&ant|
                    is_visible(ant, pt, bid, buildings, rtree)
                );
                if !visible {
                    witness_positions.push(pt);
                }
            }
        }
    }

    // For each witness point, find nearby building edges and generate
    // candidate positions that could see the witness.
    let mut extra_candidates: Vec<Point> = Vec::new();
    let witness_search_radius = 50.0; // look for candidates within 50m
    let wr2 = witness_search_radius * witness_search_radius;

    for &witness in &witness_positions {
        let w_aabb = rstar::AABB::from_corners(
            [witness.x - witness_search_radius, witness.y - witness_search_radius],
            [witness.x + witness_search_radius, witness.y + witness_search_radius],
        );
        for env in rtree.locate_in_envelope_intersecting(&w_aabb) {
            let bld = &buildings[env.polygon_id];
            for edge in bld.edges() {
                let closest = edge.closest_point(witness);
                let dx = closest.x - witness.x;
                let dy = closest.y - witness.y;
                if dx * dx + dy * dy < wr2 {
                    // Generate candidates at fine spacing along this part of the edge
                    let edge_len = edge.length();
                    if edge_len < EPS { continue; }
                    // Find the parameter range near the closest point
                    let t_closest = {
                        let edx = edge.b.x - edge.a.x;
                        let edy = edge.b.y - edge.a.y;
                        let len2 = edx * edx + edy * edy;
                        if len2 < EPS { 0.5 } else {
                            ((closest.x - edge.a.x) * edx + (closest.y - edge.a.y) * edy) / len2
                        }
                    };
                    // Sample ±2m around the closest point at 0.5m intervals
                    let dt = 0.5 / edge_len;
                    let t_lo = (t_closest - 4.0 * dt).max(0.0);
                    let t_hi = (t_closest + 4.0 * dt).min(1.0);
                    let n_fine = ((t_hi - t_lo) / dt).ceil() as usize;
                    for fi in 0..=n_fine {
                        let t = t_lo + fi as f64 * dt;
                        if t > t_hi { break; }
                        extra_candidates.push(edge.at(t.min(1.0 - 1e-12)));
                    }
                }
            }
        }
    }

    // Deduplicate and cap extra candidates to avoid blowing up search time
    extra_candidates.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap().then(a.y.partial_cmp(&b.y).unwrap()));
    let mut deduped_extra: Vec<Point> = Vec::new();
    for &pt in &extra_candidates {
        if deduped_extra.last().map(|&last: &Point| last.dist(pt) > 0.5).unwrap_or(true) {
            deduped_extra.push(pt);
        }
    }
    // Cap at 2000 extra candidates to keep swap search fast
    if deduped_extra.len() > 2000 {
        // Keep every Nth to stay under cap
        let stride = (deduped_extra.len() + 1999) / 2000;
        deduped_extra = deduped_extra.into_iter().step_by(stride).collect();
    }

    if !deduped_extra.is_empty() {
        info!("    Witness refinement: {} uncovered witness points → {} new candidate positions",
            witness_positions.len(), deduped_extra.len());
    }

    // Combine original + witness candidates for the swap search
    let all_candidate_positions: Vec<Point> = candidates.iter().map(|c| c.position)
        .chain(deduped_extra.iter().copied())
        .collect();

    // Step 3: Try to rescue each borderline building using expanded candidates.
    for &(bid, _cov) in &borderline {
        if Instant::now() >= deadline { break; }

        let bld = &buildings[bid];
        let bcx = bld.vertices.iter().map(|v| v.x).sum::<f64>() / bld.vertices.len() as f64;
        let bcy = bld.vertices.iter().map(|v| v.y).sum::<f64>() / bld.vertices.len() as f64;

        let bld_diag = bld.perimeter() / 2.0;
        let search_radius = bld_diag * 3.0;
        let r2 = search_radius * search_radius;

        // Use ALL candidate positions (original + witness-generated)
        let nearby_positions: Vec<Point> = all_candidate_positions.iter()
            .filter(|c| {
                let dx = c.x - bcx;
                let dy = c.y - bcy;
                dx * dx + dy * dy < r2
            })
            .copied()
            .collect();

        if nearby_positions.is_empty() { continue; }

        // Build swap pairs: (antenna_idx, candidate_position)
        let swap_pairs: Vec<(usize, Point)> = (0..k)
            .flat_map(|ai| nearby_positions.iter().map(move |&pos| (ai, pos)))
            .filter(|&(ai, pos)| antennas[ai].dist(pos) > 1e-6)
            .collect();

        let antennas_ref = &antennas;
        let best_rescue: Option<(usize, Point, f64)> = swap_pairs.par_iter()
            .filter_map(|&(ai, cand_pos)| {
                let tmp_antennas: Vec<Point> = antennas_ref.iter().enumerate()
                    .map(|(idx, &a)| if idx == ai { cand_pos } else { a })
                    .collect();
                // Uses the cheaper _adaptive variant intentionally. Empirically,
                // tightening this to _exact rejected some swaps that, while not
                // strictly verifying the borderline building, moved the antenna
                // into a position that helped other buildings via secondary
                // gains. The submission is exact-verified later before write,
                // so any "false positive" rescues here get cleaned up there.
                let new_cov = compute_coverage_from_set(
                    &tmp_antennas, &buildings[bid], buildings, rtree,
                );
                if new_cov >= tau {
                    Some((ai, cand_pos, new_cov))
                } else {
                    None
                }
            })
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap());

        if let Some((ant_idx, new_pos, _new_cov)) = best_rescue {
            let old_pos = antennas[ant_idx];
            antennas[ant_idx] = new_pos;

            // Use _exact for the regression check. _adaptive (~0.1m) is too
            // permissive and was letting through swaps that caused other
            // buildings to drop below tau under _exact (~0.01m), producing
            // a net score loss when the judge re-verified. Note: candidate
            // filter above still uses _adaptive (cheap exploration), only
            // the safety check is strict.
            let check_r2 = r2;
            let lost: usize = buildings.par_iter().enumerate()
                .filter(|&(i, _)| current_cov[i] >= tau)
                .filter(|&(_, b)| b.vertices.iter().any(|v| {
                    let dx = v.x - old_pos.x;
                    let dy = v.y - old_pos.y;
                    dx * dx + dy * dy < check_r2
                }))
                .filter(|&(_, b)| compute_coverage_from_set_exact(&antennas, b, buildings, rtree) < tau)
                .count();

            if lost == 0 {
                current_cov[bid] = compute_coverage_from_set(
                    &antennas, &buildings[bid], buildings, rtree,
                );
                rescued += 1;
                info!("    Rescued building {} (cov {:.3} → {:.3})", bid, _cov, current_cov[bid]);
            } else {
                antennas[ant_idx] = old_pos;
            }
        }
    }

    let final_verified = current_cov.iter().filter(|&&c| c >= tau).count();
    info!(
        "  Verification rescue complete: {} → {} verified ({} rescued)",
        verified_count, final_verified, rescued
    );

    rebuild_solution_exact(&antennas, tau, &current_cov)
}

/// Build a Solution from antennas + pre-computed exact coverage.
fn rebuild_solution_exact(antennas: &[Point], tau: f64, exact_cov: &[f64]) -> Solution {
    let serviced: Vec<usize> = exact_cov.iter().enumerate()
        .filter(|(_, &c)| c >= tau)
        .map(|(i, _)| i)
        .collect();
    let score = serviced.len();
    Solution {
        antennas: antennas.to_vec(),
        serviced_buildings: serviced,
        service_score: score,
    }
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
        let solutions = greedy_placement_with_snapshots_spu(
            2, 0.20, &buildings, &candidates, &rtree, &[1], 2.0, None, None,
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

    #[test]
    fn test_sa_warmstart_does_not_regress() {
        // 10 well-separated buildings in a row.  Greedy with k=5 should service ~5.
        // SA from that warm start should service >= greedy score.
        let buildings: Vec<Polygon> = (0..10)
            .map(|i| make_square(i, i as f64 * 20.0, 0.0, 6.0))
            .collect();
        let rtree = RTree::bulk_load(
            buildings.iter().map(PolygonEnvelope::from_polygon).collect(),
        );
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        let mut greedy_solutions =
            greedy_placement_with_snapshots_spu(5, 0.3, &buildings, &candidates, &rtree, &[], 2.0, None, None);
        let greedy = greedy_solutions.pop().unwrap();
        let greedy_score = greedy.service_score;
        let greedy_k = greedy.antennas.len(); // may be < 5 if greedy stops early

        let refined = simulated_annealing(
            greedy,
            0.3,
            &buildings,
            &candidates,
            &rtree,
            500,   // small iteration count for a fast test
            10.0,
            0.99,
            None,  // no precomputed table in test
            2.0,   // samples_per_unit (default for tests)
            None,  // no live viz
            0.1,   // levy_scale_frac
            &mut thread_rng(),
        );

        assert!(
            refined.service_score >= greedy_score,
            "SA should not reduce the greedy score (got {} < {})",
            refined.service_score, greedy_score
        );
        assert_eq!(
            refined.antennas.len(),
            greedy_k,
            "SA should preserve the antenna count from the initial solution"
        );
    }
}
