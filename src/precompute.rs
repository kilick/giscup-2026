//! Precomputed visibility table for fast SA iterations.
//!
//! The key insight: SA only moves antennas to positions from the fixed candidate
//! set. If we precompute `is_visible(candidate, sample)` for all candidate–sample
//! pairs, SA iterations become array lookups instead of geometric computations.
//!
//! The table is **range-limited**: for each candidate, only stores visibility for
//! buildings whose centroid is within `max_range`. Distant buildings are assumed
//! not visible.
//!
//! Storage uses packed u64 bitsets (1 bit per sample) for memory efficiency.

use crate::coverage::SampledBuilding;
use crate::geometry::{Point, Polygon, PolygonEnvelope};
use crate::shadowmap::ShadowMap;
use crate::visibility::is_visible;
use log::info;
use rayon::prelude::*;
use rstar::RTree;

// ---------------------------------------------------------------------------
// Per-building visibility from a single candidate
// ---------------------------------------------------------------------------

/// Visibility of a single building's samples from a single candidate position.
pub struct BuildingVis {
    pub building_idx: usize,
    /// Packed bits: bit `s` is 1 iff the candidate can see sample `s`.
    pub bits: Vec<u64>,
    /// Pre-summed total weight of visible samples.
    pub visible_weight: f64,
}

impl BuildingVis {
    /// Test whether sample `s` is visible.
    #[inline]
    pub fn sees(&self, s: usize) -> bool {
        let word = s / 64;
        let bit = s % 64;
        word < self.bits.len() && (self.bits[word] >> bit) & 1 == 1
    }
}

// ---------------------------------------------------------------------------
// VisibilityTable
// ---------------------------------------------------------------------------

/// Sparse precomputed visibility table mapping (candidate, building) → sample bitset.
pub struct VisibilityTable {
    /// `entries[candidate_idx]` = sorted vec of BuildingVis for nearby buildings.
    entries: Vec<Vec<BuildingVis>>,
    /// Number of samples per building (for bounds checking).
    pub sample_counts: Vec<usize>,
    /// Centroids used for range filtering.
    centroids: Vec<Point>,
}

impl VisibilityTable {
    /// Build the visibility table in parallel.
    ///
    /// For each candidate, only buildings whose centroid is within `max_range`
    /// are evaluated. Pass `None` to evaluate all buildings (small datasets).
    pub fn build(
        candidates: &[crate::optimizer::Candidate],
        buildings: &[Polygon],
        sampled: &[SampledBuilding],
        rtree: &RTree<PolygonEnvelope>,
        max_range: Option<f64>,
    ) -> Self {
        let n_buildings = buildings.len();

        let centroids: Vec<Point> = buildings.iter().map(|b| {
            let n = b.vertices.len() as f64;
            let sx: f64 = b.vertices.iter().map(|v| v.x).sum();
            let sy: f64 = b.vertices.iter().map(|v| v.y).sum();
            Point::new(sx / n, sy / n)
        }).collect();

        let sample_counts: Vec<usize> = sampled.iter().map(|sb| sb.samples.len()).collect();

        let max_range_sq = max_range.map(|r| r * r);

        info!(
            "Precomputing visibility table: {} candidates × {} buildings (range={:?})",
            candidates.len(), n_buildings, max_range
        );

        let entries: Vec<Vec<BuildingVis>> = candidates
            .par_iter()
            .map(|cand| {
                // Build shadow map for this candidate — O(E) construction
                let sm = ShadowMap::build(cand.position, buildings, cand.building_id);

                let mut bvs = Vec::new();
                for bid in 0..n_buildings {
                    // Range check
                    if let Some(r2) = max_range_sq {
                        let dx = cand.position.x - centroids[bid].x;
                        let dy = cand.position.y - centroids[bid].y;
                        if dx * dx + dy * dy > r2 {
                            continue;
                        }
                    }

                    let sb = &sampled[bid];
                    let n_samples = sb.samples.len();
                    let n_words = (n_samples + 63) / 64;
                    let mut bits = vec![0u64; n_words];
                    let mut vis_weight = 0.0_f64;
                    let mut any_visible = false;

                    for (si, &(pt, weight)) in sb.samples.iter().enumerate() {
                        // Shadow map pre-filter: if blocked, skip the expensive exact check.
                        // If the shadow map says visible, verify with exact geometry
                        // (shadow map can have false positives from discretization).
                        if !sm.is_visible_safe(pt) {
                            continue; // definitely blocked
                        }
                        if is_visible(cand.position, pt, sb.id, buildings, rtree) {
                            bits[si / 64] |= 1u64 << (si % 64);
                            vis_weight += weight;
                            any_visible = true;
                        }
                    }

                    if any_visible {
                        bvs.push(BuildingVis {
                            building_idx: bid,
                            bits,
                            visible_weight: vis_weight,
                        });
                    }
                }
                bvs
            })
            .collect();

        let total_entries: usize = entries.iter().map(|v| v.len()).sum();
        let mem_mb = entries.iter()
            .flat_map(|v| v.iter())
            .map(|bv| std::mem::size_of::<BuildingVis>() + bv.bits.len() * 8)
            .sum::<usize>() as f64 / (1024.0 * 1024.0);

        info!(
            "Visibility table built: {} entries ({:.1} MB), avg {:.1} buildings/candidate",
            total_entries,
            mem_mb,
            total_entries as f64 / candidates.len().max(1) as f64,
        );

        Self { entries, sample_counts, centroids }
    }

    /// Get the visibility bitset for a candidate–building pair.
    /// Returns `None` if the building is out of range.
    pub fn get(&self, cand_idx: usize, building_idx: usize) -> Option<&BuildingVis> {
        self.entries[cand_idx]
            .iter()
            .find(|bv| bv.building_idx == building_idx)
    }

    /// Get the list of buildings this candidate can see at least one sample of.
    pub fn reachable(&self, cand_idx: usize) -> &[BuildingVis] {
        &self.entries[cand_idx]
    }

    /// Expand visibility for a candidate into a full `Vec<Vec<bool>>` matching
    /// the layout expected by SA (`[building][sample]`).
    pub fn expand(&self, cand_idx: usize, n_buildings: usize) -> Vec<Vec<bool>> {
        let mut result: Vec<Vec<bool>> = (0..n_buildings)
            .map(|b| vec![false; self.sample_counts[b]])
            .collect();

        for bv in &self.entries[cand_idx] {
            let b = bv.building_idx;
            for s in 0..self.sample_counts[b] {
                result[b][s] = bv.sees(s);
            }
        }

        result
    }

    /// Get building centroids (for range computations).
    pub fn centroids(&self) -> &[Point] {
        &self.centroids
    }
}
