//! Precomputed visibility table for fast SA iterations.
//!
//! The key insight: SA only moves antennas to positions from the fixed candidate
//! set. If we precompute `is_visible(candidate, sample)` for all candidate–sample
//! pairs, SA iterations become array lookups instead of geometric computations.
//!
//! The table is **range-limited**: for each candidate, only stores visibility for
//! buildings whose AABB is within `max_range`. Distant buildings are assumed
//! not visible.
//!
//! Storage uses packed u64 bitsets (1 bit per sample) for memory efficiency.

use crate::coverage::SampledBuilding;
use crate::geometry::{Point, Polygon, PolygonEnvelope};
use crate::visibility::is_visible_fast;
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
// Per-building AABB for fast distance checks
// ---------------------------------------------------------------------------

/// Pre-computed axis-aligned bounding box for distance checks.
struct BuildingAABB {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl BuildingAABB {
    fn from_polygon(poly: &Polygon) -> Self {
        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        for v in &poly.vertices {
            min_x = min_x.min(v.x);
            min_y = min_y.min(v.y);
            max_x = max_x.max(v.x);
            max_y = max_y.max(v.y);
        }
        Self { min_x, min_y, max_x, max_y }
    }

    /// Minimum squared distance from a point to this AABB.
    /// Returns 0 if the point is inside the AABB.
    #[inline]
    fn dist_sq_to(&self, p: Point) -> f64 {
        let dx = if p.x < self.min_x { self.min_x - p.x }
            else if p.x > self.max_x { p.x - self.max_x }
            else { 0.0 };
        let dy = if p.y < self.min_y { self.min_y - p.y }
            else if p.y > self.max_y { p.y - self.max_y }
            else { 0.0 };
        dx * dx + dy * dy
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
    /// Samples-per-unit used to build this table. CoverageState must use the same SPU.
    pub spu: f64,
}

impl VisibilityTable {
    /// Construct from pre-built entries (used by GPU precompute path).
    #[allow(dead_code)]
    pub fn from_entries(
        entries: Vec<Vec<BuildingVis>>,
        sample_counts: Vec<usize>,
        spu: f64,
    ) -> Self {
        Self { entries, sample_counts, spu }
    }

    /// Build the visibility table in parallel.
    ///
    /// For each candidate, only buildings whose AABB is within `max_range`
    /// are evaluated. Pass `None` to evaluate all buildings (small datasets).
    pub fn build(
        candidates: &[crate::optimizer::Candidate],
        buildings: &[Polygon],
        sampled: &[SampledBuilding],
        rtree: &RTree<PolygonEnvelope>,
        max_range: Option<f64>,
        spu: f64,
    ) -> Self {
        let n_buildings = buildings.len();

        // Pre-compute AABBs for fast distance-to-building checks.
        // AABB distance is tighter than centroid distance: it never over-estimates
        // the minimum distance, so we skip fewer reachable buildings.
        let aabbs: Vec<BuildingAABB> = buildings.iter().map(BuildingAABB::from_polygon).collect();

        let sample_counts: Vec<usize> = sampled.iter().map(|sb| sb.samples.len()).collect();

        let max_range_sq = max_range.map(|r| r * r);

        info!(
            "Precomputing visibility table: {} candidates x {} buildings (range={:?})",
            candidates.len(), n_buildings, max_range
        );

        let entries: Vec<Vec<BuildingVis>> = candidates
            .par_iter()
            .map(|cand| {
                let mut bvs = Vec::new();
                for bid in 0..n_buildings {
                    // Range check using AABB distance (tighter than centroid distance).
                    if let Some(r2) = max_range_sq {
                        if aabbs[bid].dist_sq_to(cand.position) > r2 {
                            continue;
                        }
                    }

                    let sb = &sampled[bid];
                    let n_samples = sb.samples.len();
                    let n_words = (n_samples + 63) / 64;
                    let mut bits = vec![0u64; n_words];
                    let mut any_visible = false;

                    for (si, &(pt, _weight)) in sb.samples.iter().enumerate() {
                        if is_visible_fast(cand.position, pt, sb.id, buildings, rtree) {
                            bits[si / 64] |= 1u64 << (si % 64);
                            any_visible = true;
                        }
                    }

                    if any_visible {
                        bvs.push(BuildingVis {
                            building_idx: bid,
                            bits,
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

        Self { entries, sample_counts, spu }
    }

    /// Number of candidates in this table.
    #[allow(dead_code)]
    pub fn num_candidates(&self) -> usize {
        self.entries.len()
    }

    /// Get the list of buildings this candidate can see at least one sample of.
    pub fn reachable(&self, cand_idx: usize) -> &[BuildingVis] {
        &self.entries[cand_idx]
    }

    /// Access the raw entries for a candidate (for sparse SA delta evaluation).
    #[inline]
    pub fn entries_for(&self, cand_idx: usize) -> &Vec<BuildingVis> {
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
}
