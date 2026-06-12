//! Continuous antenna refinement.
//!
//! Post-SA pass that slides each placed antenna along its building edge
//! looking for a continuous-position improvement over the discrete
//! 5m-spaced candidate grid.
//!
//! For each antenna i:
//! 1. Snap to the nearest building edge (in the same building it's already
//!    on, ideally — and at minimum a perimeter edge of *some* building).
//! 2. Try a small set of trial positions at fixed offsets along that edge
//!    (e.g. −0.5m, current, +0.5m).
//! 3. For each trial, compute the new serviced count by toggling antenna
//!    i's contribution in a per-antenna `sees[a][b][s]` table backed by
//!    `vis_count[b][s]` (number of antennas seeing each sample).
//! 4. Pick the trial that maximizes serviced count.
//!
//! Per-cell wallclock cost is dominated by `is_visible` calls. With
//! per-antenna max-range filtering we touch ~30 buildings × ~16 samples
//! per trial. Three trials × 1000 antennas = ~1.5M is_visible calls per
//! cell, ~15s on a 16-core box.

use crate::coverage::SampledBuilding;
use crate::geometry::{Point, Polygon, PolygonEnvelope, Segment};
use crate::visibility::is_visible;
use log::info;
use rayon::prelude::*;
use rstar::RTree;
use std::time::Instant;

/// Trial offsets along the antenna's edge, in metres. The midpoint of
/// this list is the no-op (current position) trial; symmetric around 0.
const TRIAL_OFFSETS: [f64; 3] = [-0.5, 0.0, 0.5];

/// Slide each antenna along its building edge looking for a small
/// continuous-position improvement.
///
/// Returns the refined antenna list and the resulting serviced count
/// (sampled, matching the input scale). Caller is responsible for any
/// downstream exact-verification.
///
/// `max_range` bounds the per-antenna effective visibility radius and
/// must match what the rest of the pipeline uses (typically
/// `min(bbox_diag/4, 1800m)`).
pub fn slide_antennas_continuous(
    antennas: &[Point],
    tau: f64,
    buildings: &[Polygon],
    rtree: &RTree<PolygonEnvelope>,
    samples_per_unit: f64,
    max_range: f64,
    deadline: Instant,
) -> (Vec<Point>, usize) {
    let n = buildings.len();
    let k = antennas.len();
    if k == 0 || n == 0 {
        return (antennas.to_vec(), 0);
    }

    // For slide, use a tighter range than rescue. Most genuine antenna-sample
    // visibility relations are within 300-500m; beyond that, obstructions
    // dominate. Tighter range keeps the per-antenna precompute under budget.
    let slide_range = max_range.min(500.0);
    let max_range_sq = slide_range * slide_range;

    // ── Sample buildings (matches what rescue_with_borderline_exact uses) ──
    let sampled: Vec<SampledBuilding> = buildings.iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    // ── Pre-compute per-antenna sees[a] = Vec<(b, s)> using R-tree query ──
    //    R-tree filtering is much faster than scanning all buildings.
    let sees: Vec<Vec<(usize, usize)>> = (0..k).into_par_iter().map(|a| {
        let mut out = Vec::new();
        let ant = antennas[a];
        let probe = rstar::AABB::from_corners(
            [ant.x - slide_range, ant.y - slide_range],
            [ant.x + slide_range, ant.y + slide_range],
        );
        for env in rtree.locate_in_envelope_intersecting(&probe) {
            let bid = env.polygon_id;
            let sb = &sampled[bid];
            // Tighter centroid filter
            let cx = buildings[bid].vertices.iter().map(|v| v.x).sum::<f64>()
                / buildings[bid].vertices.len() as f64;
            let cy = buildings[bid].vertices.iter().map(|v| v.y).sum::<f64>()
                / buildings[bid].vertices.len() as f64;
            let dx = ant.x - cx;
            let dy = ant.y - cy;
            if dx * dx + dy * dy > max_range_sq {
                continue;
            }
            for (si, &(pt, _)) in sb.samples.iter().enumerate() {
                if is_visible(ant, pt, sb.id, buildings, rtree) {
                    out.push((bid, si));
                }
            }
        }
        out
    }).collect();

    // vis_count[b][s] = number of antennas seeing sample s of building b
    let mut vis_count: Vec<Vec<u32>> = sampled.iter()
        .map(|sb| vec![0u32; sb.samples.len()])
        .collect();
    for a in 0..k {
        for &(b, s) in &sees[a] {
            vis_count[b][s] += 1;
        }
    }

    // Initial serviced count
    let count_serviced = |vis_count: &Vec<Vec<u32>>| -> usize {
        sampled.par_iter().enumerate().filter(|(b, sb)| {
            if sb.perimeter < f64::EPSILON { return false; }
            let mut visible_len = 0.0;
            for (s, &(_, w)) in sb.samples.iter().enumerate() {
                if vis_count[*b][s] > 0 { visible_len += w; }
            }
            visible_len / sb.perimeter >= tau
        }).count()
    };

    let initial_serviced = count_serviced(&vis_count);
    info!("  Slide: initial serviced = {}/{}, k = {}", initial_serviced, n, k);

    // Pre-build per-antenna candidate edge: snap to nearest perimeter edge
    // of any building. Returns (building_id, edge_index, t) at closest point.
    let find_edge = |ant: Point| -> Option<(usize, Segment, f64)> {
        // R-tree query for nearby buildings
        let probe = rstar::AABB::from_corners(
            [ant.x - 1.0, ant.y - 1.0],
            [ant.x + 1.0, ant.y + 1.0],
        );
        let mut best: Option<(f64, usize, Segment, f64)> = None;
        for env in rtree.locate_in_envelope_intersecting(&probe) {
            let bld = &buildings[env.polygon_id];
            for (_ei, edge) in bld.edges().enumerate() {
                let cp = edge.closest_point(ant);
                let dx = cp.x - ant.x;
                let dy = cp.y - ant.y;
                let d2 = dx * dx + dy * dy;
                if best.as_ref().map(|b| d2 < b.0).unwrap_or(true) {
                    let edge_dx = edge.b.x - edge.a.x;
                    let edge_dy = edge.b.y - edge.a.y;
                    let len2 = edge_dx * edge_dx + edge_dy * edge_dy;
                    let t = if len2 < f64::EPSILON {
                        0.5
                    } else {
                        ((ant.x - edge.a.x) * edge_dx + (ant.y - edge.a.y) * edge_dy) / len2
                    };
                    best = Some((d2, env.polygon_id, edge, t.clamp(0.0, 1.0)));
                }
            }
        }
        best.map(|(_, bid, e, t)| (bid, e, t))
    };

    // ── Slide loop ────────────────────────────────────────────────────────
    let mut antennas = antennas.to_vec();
    let mut improvements = 0usize;
    let mut current_serviced = initial_serviced;

    for ai in 0..k {
        if Instant::now() >= deadline {
            info!("  Slide: deadline reached after {}/{} antennas, {} improvements",
                ai, k, improvements);
            break;
        }

        let (bid, edge, t_cur) = match find_edge(antennas[ai]) {
            Some(x) => x,
            None => continue,
        };
        let edge_len = edge.length();
        if edge_len < f64::EPSILON {
            continue;
        }

        // Compute trial t values: current ± 0.5m along edge, clamped to [0, 1]
        let dt = 0.5 / edge_len;
        let trials: Vec<(f64, Point)> = TRIAL_OFFSETS.iter().map(|&off| {
            let t = (t_cur + off * dt / 0.5).clamp(0.0, 1.0);
            (t, edge.at(t.min(1.0 - 1e-12).max(1e-12)))
        }).collect();

        // Remove antenna ai's contribution from vis_count
        for &(b, s) in &sees[ai] {
            vis_count[b][s] -= 1;
        }

        // Evaluate each trial
        let mut best_trial: (usize, Vec<(usize, usize)>, Point) = (
            current_serviced,
            sees[ai].clone(),
            antennas[ai],
        );

        for &(_, trial_pos) in &trials {
            // Compute trial's sees-list
            let trial_sees: Vec<(usize, usize)> = {
                // Iterate buildings in range of trial_pos
                let probe = rstar::AABB::from_corners(
                    [trial_pos.x - slide_range, trial_pos.y - slide_range],
                    [trial_pos.x + slide_range, trial_pos.y + slide_range],
                );
                let mut out = Vec::new();
                for env in rtree.locate_in_envelope_intersecting(&probe) {
                    let target_bid = env.polygon_id;
                    let sb = &sampled[target_bid];
                    let cx = buildings[target_bid].vertices.iter().map(|v| v.x).sum::<f64>()
                        / buildings[target_bid].vertices.len() as f64;
                    let cy = buildings[target_bid].vertices.iter().map(|v| v.y).sum::<f64>()
                        / buildings[target_bid].vertices.len() as f64;
                    let dx = trial_pos.x - cx;
                    let dy = trial_pos.y - cy;
                    if dx * dx + dy * dy > max_range_sq {
                        continue;
                    }
                    for (si, &(pt, _)) in sb.samples.iter().enumerate() {
                        if is_visible(trial_pos, pt, sb.id, buildings, rtree) {
                            out.push((target_bid, si));
                        }
                    }
                }
                out
            };

            // Apply trial's contribution
            for &(b, s) in &trial_sees {
                vis_count[b][s] += 1;
            }

            let trial_serviced = count_serviced(&vis_count);

            // Remove trial's contribution
            for &(b, s) in &trial_sees {
                vis_count[b][s] -= 1;
            }

            if trial_serviced > best_trial.0 {
                best_trial = (trial_serviced, trial_sees, trial_pos);
            }
        }

        // Apply the winning trial (or restore the original antenna)
        let (best_serviced, best_sees, best_pos) = best_trial;
        for &(b, s) in &best_sees {
            vis_count[b][s] += 1;
        }
        if best_pos != antennas[ai] {
            antennas[ai] = best_pos;
            improvements += 1;
        }
        // Update sees[ai] in-place via re-binding
        // (we own sees Vec; replace one row)
        // We can't borrow `sees` here as mut since it was moved; use unsafe pattern
        // by leveraging Vec::insert/remove. Simpler: rebuild on demand. But we don't
        // need sees[ai] going forward (only the cumulative vis_count matters).
        // Subsequent iterations process antenna a' != ai which uses sees[a'], untouched.
        // For pos[ai] we also need sees[ai] to remain consistent if we revisit ai —
        // but we don't (single pass). So drop the update.
        let _ = best_serviced; // already absorbed into vis_count above
        let _ = bid; // bid is informational only (not used downstream here)

        current_serviced = count_serviced(&vis_count);
    }

    info!(
        "  Slide complete: {}/{} antennas moved, serviced {} → {} (Δ {:+})",
        improvements, k, initial_serviced, current_serviced,
        current_serviced as i64 - initial_serviced as i64,
    );

    (antennas, current_serviced)
}
