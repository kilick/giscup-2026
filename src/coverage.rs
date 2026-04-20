//! Proper union coverage tracking.
//!
//! The key insight: a building is "serviced" when the *union* of the portions
//! visible from each antenna meets the τ threshold — not just the maximum
//! from any single antenna.
//!
//! We precompute a fixed set of sample points on every building's perimeter.
//! Each sample carries a perimeter weight (the length of boundary it represents).
//! A sample is "visible" as soon as ANY placed antenna can see it.
//!
//! This lets us:
//! - Track coverage incrementally: when antenna i is placed, mark newly-visible
//!   samples without recomputing anything from scratch.
//! - Evaluate a candidate antenna in O(unserviced_samples) time by checking
//!   how many currently-dark samples it would illuminate.

use crate::geometry::{Point, Polygon, PolygonEnvelope, EPS};
use crate::precompute::VisibilityTable;
use crate::visibility::is_visible;
use log::info;
use ordered_float::OrderedFloat;
use rstar::RTree;

// ---------------------------------------------------------------------------
// SampledBuilding
// ---------------------------------------------------------------------------

/// A building with its perimeter pre-sampled into a flat list of points.
///
/// Each sample represents a small arc of the perimeter; `weight` is the
/// length of that arc in the same units as the coordinate system.
pub struct SampledBuilding {
    pub id: usize,
    /// (sample_point, perimeter_weight)
    pub samples: Vec<(Point, f64)>,
    pub perimeter: f64,
}

impl SampledBuilding {
    /// Build from a polygon, sampling each edge at a density controlled by
    /// `samples_per_unit` (samples per unit length, minimum 2 per edge).
    pub fn from_polygon(poly: &Polygon, samples_per_unit: f64) -> Self {
        let mut samples = Vec::new();
        let perimeter = poly.perimeter();

        for edge in poly.edges() {
            let len = edge.length();
            if len < EPS {
                continue;
            }
            let n = ((len * samples_per_unit).ceil() as usize).max(2);
            let weight = len / n as f64;
            for i in 0..n {
                let t = (i as f64 + 0.5) / n as f64;
                samples.push((edge.at(t), weight));
            }
        }

        Self { id: poly.id, samples, perimeter }
    }

    /// Fraction of perimeter covered by the given visible mask.
    pub fn coverage(&self, visible: &[bool]) -> f64 {
        if self.perimeter < EPS {
            return 0.0;
        }
        let visible_len: f64 = self.samples.iter().zip(visible.iter())
            .filter(|(_, &v)| v)
            .map(|((_, w), _)| w)
            .sum();
        (visible_len / self.perimeter).min(1.0)
    }

    /// Coverage from vis_count directly — avoids allocating a bool mask.
    /// A sample is visible if its count > 0.
    #[inline]
    pub fn coverage_from_counts(&self, vis_count: &[u8]) -> f64 {
        if self.perimeter < EPS {
            return 0.0;
        }
        let visible_len: f64 = self.samples.iter().enumerate()
            .filter(|&(s, _)| s < vis_count.len() && vis_count[s] > 0)
            .map(|(_, &(_, w))| w)
            .sum();
        (visible_len / self.perimeter).min(1.0)
    }
}

// ---------------------------------------------------------------------------
// CoverageState
// ---------------------------------------------------------------------------

/// Mutable coverage state for all buildings, updated incrementally as
/// antennas are placed.
pub struct CoverageState<'a> {
    pub sampled: Vec<SampledBuilding>,
    /// `visible[b][s]` = true once sample s of building b is visible from any antenna.
    pub visible: Vec<Vec<bool>>,
    /// Cached coverage fraction per building (updated when an antenna is placed).
    pub coverage: Vec<f64>,
    /// Whether each building is already serviced (coverage ≥ τ).
    pub serviced: Vec<bool>,
    /// Precomputed centroid per building for range-limited evaluation.
    centroids: Vec<Point>,
    buildings: &'a [Polygon],
    rtree: &'a RTree<PolygonEnvelope>,
}

impl<'a> CoverageState<'a> {
    pub fn new(
        buildings: &'a [Polygon],
        rtree: &'a RTree<PolygonEnvelope>,
        samples_per_unit: f64,
    ) -> Self {
        let sampled: Vec<SampledBuilding> = buildings
            .iter()
            .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
            .collect();

        let visible: Vec<Vec<bool>> = sampled
            .iter()
            .map(|sb| vec![false; sb.samples.len()])
            .collect();

        let coverage = vec![0.0; buildings.len()];
        let serviced = vec![false; buildings.len()];

        let centroids: Vec<Point> = buildings.iter().map(|b| b.centroid()).collect();

        Self { sampled, visible, coverage, serviced, centroids, buildings, rtree }
    }

    /// Hybrid marginal gain: `(binary_gain, weighted_fractional_gain)`.
    ///
    /// - `binary_gain`: number of unserviced buildings that would newly cross τ.
    /// - `weighted_fractional_gain`: total coverage improvement across all unserviced
    ///   buildings, weighted by proximity to τ. Buildings closer to the threshold
    ///   get up to 4× higher weight, focusing the greedy on pushing near-threshold
    ///   buildings over the line rather than spreading coverage thinly.
    ///
    /// The greedy heap orders by `(binary, fractional)` lexicographically. When no
    /// single antenna can push a building over τ (common for τ ≥ 0.7), the binary
    /// component is 0 but the fractional component keeps the greedy progressing,
    /// allowing union coverage from multiple antennas to eventually cross τ.
    ///
    /// Tau-aware early termination is preserved for the binary check. The fractional
    /// contribution uses whatever `new_vis_len` was computed up to the early-exit
    /// point — a consistent lower bound that preserves candidate ranking.
    #[cfg(test)]
    pub fn marginal_gain(&self, antenna: Point, tau: f64) -> (usize, OrderedFloat<f64>) {
        self.marginal_gain_ranged(antenna, tau, None)
    }

    /// Like `marginal_gain` but skip buildings whose centroid is farther than
    /// `max_range` from the antenna. Pass `None` to evaluate all buildings.
    pub fn marginal_gain_ranged(
        &self,
        antenna: Point,
        tau: f64,
        max_range: Option<f64>,
    ) -> (usize, OrderedFloat<f64>) {
        let max_range_sq = max_range.map(|r| r * r);
        let mut binary_gain = 0usize;
        let mut fractional_gain = 0.0_f64;

        for (bid, sb) in self.sampled.iter().enumerate() {
            if self.serviced[bid] {
                continue;
            }
            if sb.perimeter < EPS {
                continue;
            }
            // Range check: skip buildings whose centroid is too far away.
            if let Some(r2) = max_range_sq {
                let c = self.centroids[bid];
                let dx = antenna.x - c.x;
                let dy = antenna.y - c.y;
                if dx * dx + dy * dy > r2 {
                    continue;
                }
            }
            let threshold = tau * sb.perimeter;

            // Precompute existing visible weight and remaining (unseen) weight
            let mut existing_vis_len = 0.0_f64;
            let mut remaining_weight = 0.0_f64;
            for (si, &(_, weight)) in sb.samples.iter().enumerate() {
                if self.visible[bid][si] {
                    existing_vis_len += weight;
                } else {
                    remaining_weight += weight;
                }
            }

            let mut new_vis_len = existing_vis_len;

            // If no unseen samples exist, skip this building entirely
            if remaining_weight < EPS {
                continue;
            }

            // Binary early skip: even adding ALL unseen samples can't reach threshold.
            // Still need to compute fractional gain below.
            let can_cross = new_vis_len + remaining_weight >= threshold;

            let mut crossed = false;
            for (si, &(pt, weight)) in sb.samples.iter().enumerate() {
                if self.visible[bid][si] {
                    continue; // already counted in existing_vis_len
                }

                remaining_weight -= weight;

                if is_visible(antenna, pt, sb.id, self.buildings, self.rtree) {
                    new_vis_len += weight;

                    // Early success: already crossed τ
                    if can_cross && new_vis_len >= threshold {
                        crossed = true;
                        break;
                    }
                }

                // Early failure for binary check: can't reach τ even with all remaining.
                // Continue to accumulate fractional gain? No — the remaining samples
                // would require expensive is_visible calls. The partial new_vis_len
                // accumulated so far is a consistent lower bound across all candidates.
                if can_cross && new_vis_len + remaining_weight < threshold {
                    break;
                }
            }
            if crossed {
                binary_gain += 1;
            }

            // Weighted fractional gain: coverage improvement weighted by proximity
            // to τ. Buildings closer to the threshold get higher weight, focusing
            // the greedy on pushing near-threshold buildings over the line.
            // Weight ramps from 1.0 (at 0% coverage) to 4.0 (at τ).
            let raw_frac = (new_vis_len - existing_vis_len) / sb.perimeter;
            let progress = if threshold > EPS { existing_vis_len / threshold } else { 0.0 };
            let weight = 1.0 + 3.0 * progress.min(1.0);
            fractional_gain += raw_frac * weight;
        }

        (binary_gain, OrderedFloat(fractional_gain))
    }

    /// Place an antenna: mark newly-visible samples, update coverage + serviced.
    pub fn place_antenna(&mut self, antenna: Point, tau: f64) {
        self.place_antenna_ranged(antenna, tau, None);
    }

    /// Like `place_antenna` but only update buildings within `max_range`.
    pub fn place_antenna_ranged(&mut self, antenna: Point, tau: f64, max_range: Option<f64>) {
        let max_range_sq = max_range.map(|r| r * r);
        for (bid, sb) in self.sampled.iter().enumerate() {
            if self.serviced[bid] {
                continue;
            }
            if let Some(r2) = max_range_sq {
                let c = self.centroids[bid];
                let dx = antenna.x - c.x;
                let dy = antenna.y - c.y;
                if dx * dx + dy * dy > r2 {
                    continue;
                }
            }
            let mut newly_visible = false;
            for (si, &(pt, _)) in sb.samples.iter().enumerate() {
                if !self.visible[bid][si]
                    && is_visible(antenna, pt, sb.id, self.buildings, self.rtree)
                {
                    self.visible[bid][si] = true;
                    newly_visible = true;
                }
            }
            if newly_visible {
                self.coverage[bid] = sb.coverage(&self.visible[bid]);
                if self.coverage[bid] >= tau {
                    self.serviced[bid] = true;
                    info!(
                        "    Building {} now serviced (coverage = {:.2}%)",
                        bid,
                        self.coverage[bid] * 100.0
                    );
                }
            }
        }
    }

    /// Like `marginal_gain_ranged` but reads visibility from the precomputed table
    /// instead of calling `is_visible`. Much faster for GRASP multi-start.
    pub fn marginal_gain_from_table(
        &self,
        candidate_idx: usize,
        tau: f64,
        vis_table: &VisibilityTable,
    ) -> (usize, OrderedFloat<f64>) {
        let mut binary_gain = 0usize;
        let mut fractional_gain = 0.0_f64;

        for bv in vis_table.reachable(candidate_idx) {
            let bid = bv.building_idx;
            if self.serviced[bid] {
                continue;
            }
            let sb = &self.sampled[bid];
            if sb.perimeter < EPS {
                continue;
            }
            let threshold = tau * sb.perimeter;

            let mut existing_vis_len = 0.0_f64;
            let mut new_vis_len = 0.0_f64;
            for (si, &(_, weight)) in sb.samples.iter().enumerate() {
                if self.visible[bid][si] {
                    existing_vis_len += weight;
                    new_vis_len += weight;
                } else if bv.sees(si) {
                    new_vis_len += weight;
                }
            }

            if new_vis_len >= threshold && existing_vis_len < threshold {
                binary_gain += 1;
            }

            let raw_frac = (new_vis_len - existing_vis_len) / sb.perimeter;
            let progress = if threshold > EPS { existing_vis_len / threshold } else { 0.0 };
            let weight = 1.0 + 3.0 * progress.min(1.0);
            fractional_gain += raw_frac * weight;
        }

        (binary_gain, OrderedFloat(fractional_gain))
    }

    /// Like `place_antenna_ranged` but reads visibility from the precomputed table.
    pub fn place_antenna_from_table(
        &mut self,
        candidate_idx: usize,
        tau: f64,
        vis_table: &VisibilityTable,
    ) {
        for bv in vis_table.reachable(candidate_idx) {
            let bid = bv.building_idx;
            if self.serviced[bid] {
                continue;
            }
            let mut newly_visible = false;
            for (si, &(_, _)) in self.sampled[bid].samples.iter().enumerate() {
                if !self.visible[bid][si] && bv.sees(si) {
                    self.visible[bid][si] = true;
                    newly_visible = true;
                }
            }
            if newly_visible {
                self.coverage[bid] = self.sampled[bid].coverage(&self.visible[bid]);
                if self.coverage[bid] >= tau {
                    self.serviced[bid] = true;
                }
            }
        }
    }

    pub fn service_score(&self) -> usize {
        self.serviced.iter().filter(|&&s| s).count()
    }

    pub fn serviced_ids(&self) -> Vec<usize> {
        self.serviced
            .iter()
            .enumerate()
            .filter(|(_, &s)| s)
            .map(|(i, _)| i)
            .collect()
    }

}
