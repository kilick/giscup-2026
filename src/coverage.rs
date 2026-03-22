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
use crate::visibility::is_visible;
use log::info;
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

        Self { sampled, visible, coverage, serviced, buildings, rtree }
    }

    /// How many new buildings would cross τ if `antenna` were added?
    ///
    /// Uses tau-aware early termination: once enough visible weight is accumulated
    /// to guarantee crossing τ, stop scanning samples (early success). If the
    /// remaining unchecked weight can't possibly reach τ, also stop (early failure).
    pub fn marginal_gain(&self, antenna: Point, tau: f64) -> usize {
        let mut gain = 0;
        for (bid, sb) in self.sampled.iter().enumerate() {
            if self.serviced[bid] {
                continue;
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

            // If even adding ALL unseen samples can't reach threshold, skip this building
            if new_vis_len + remaining_weight < threshold {
                continue;
            }

            let mut crossed = false;
            for (si, &(pt, weight)) in sb.samples.iter().enumerate() {
                if self.visible[bid][si] {
                    continue; // already counted in existing_vis_len
                }

                remaining_weight -= weight;

                if is_visible(antenna, pt, sb.id, self.buildings, self.rtree) {
                    new_vis_len += weight;

                    // Early success: already crossed τ
                    if new_vis_len >= threshold {
                        crossed = true;
                        break;
                    }
                }

                // Early failure: even if all remaining unseen samples are visible, can't reach τ
                if new_vis_len + remaining_weight < threshold {
                    break;
                }
            }
            if crossed {
                gain += 1;
            }
        }
        gain
    }

    /// Place an antenna: mark newly-visible samples, update coverage + serviced.
    pub fn place_antenna(&mut self, antenna: Point, tau: f64) {
        for (bid, sb) in self.sampled.iter().enumerate() {
            if self.serviced[bid] {
                continue;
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
