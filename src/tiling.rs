//! Spatial tile partitioning for large datasets.
//!
//! For datasets with 5K+ buildings, we partition the map into spatial tiles.
//! Each tile gets its own candidates, precompute table, and local optimization.
//! This turns one enormous problem into many small, tractable sub-problems.
//!
//! **Overlap buffer**: tiles overlap by a configurable fraction so buildings
//! near tile borders are handled correctly. Each building is assigned to the
//! single tile whose center is closest to the building's centroid (no duplicate
//! assignments).
//!
//! **Occluder set**: for visibility correctness, each tile uses all buildings
//! within the tile bounds + buffer as potential occluders (via the global R-tree).

use crate::geometry::{Point, Polygon};
use log::info;

/// A spatial tile covering a rectangular region of the map.
#[derive(Clone, Debug)]
pub struct Tile {
    pub id: usize,
    /// Indices into the global buildings array — buildings assigned to this tile.
    pub building_indices: Vec<usize>,
    /// Tight bounds of the tile (without overlap).
    pub bounds: (f64, f64, f64, f64), // min_x, min_y, max_x, max_y
    /// Extended bounds including the overlap buffer (for occluder queries).
    #[allow(dead_code)]
    pub extended_bounds: (f64, f64, f64, f64),
}

/// Configuration for tile construction.
pub struct TileConfig {
    /// Target number of buildings per tile.
    pub target_per_tile: usize,
    /// Overlap buffer as a fraction of tile_size (e.g. 0.3 = 30%).
    pub overlap_fraction: f64,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            target_per_tile: 300,
            overlap_fraction: 0.3,
        }
    }
}

/// Build spatial tiles covering all buildings.
///
/// Algorithm:
/// 1. Compute the global bounding box.
/// 2. Compute tile_size from the target buildings-per-tile.
/// 3. Create a grid of tiles.
/// 4. Assign each building to the tile whose center is closest to the
///    building's centroid (unique assignment — no duplicates).
/// 5. Remove empty tiles.
pub fn build_tiles(
    buildings: &[Polygon],
    config: &TileConfig,
) -> Vec<Tile> {
    let n = buildings.len();
    if n == 0 {
        return Vec::new();
    }

    // Compute global bounding box
    let (mut gmin_x, mut gmin_y) = (f64::MAX, f64::MAX);
    let (mut gmax_x, mut gmax_y) = (f64::MIN, f64::MIN);
    for b in buildings {
        let (bx0, by0, bx1, by1) = b.bbox();
        gmin_x = gmin_x.min(bx0);
        gmin_y = gmin_y.min(by0);
        gmax_x = gmax_x.max(bx1);
        gmax_y = gmax_y.max(by1);
    }

    let total_width = gmax_x - gmin_x;
    let total_height = gmax_y - gmin_y;
    let total_area = total_width * total_height;

    // Compute tile_size: sqrt(total_area * target_per_tile / n)
    let tile_size = (total_area * config.target_per_tile as f64 / n as f64).sqrt();
    let tile_size = tile_size.max(1.0); // safety floor

    let overlap = tile_size * config.overlap_fraction;

    let nx = ((total_width / tile_size).ceil() as usize).max(1);
    let ny = ((total_height / tile_size).ceil() as usize).max(1);

    info!(
        "Tiling: {}x{} grid, tile_size={:.1}, overlap={:.1}, target={}/tile",
        nx, ny, tile_size, overlap, config.target_per_tile,
    );

    // Precompute building centroids
    let centroids: Vec<Point> = buildings.iter().map(|b| b.centroid()).collect();

    // Create tile grid
    let mut tiles: Vec<Tile> = Vec::with_capacity(nx * ny);
    for ty in 0..ny {
        for tx in 0..nx {
            let min_x = gmin_x + tx as f64 * tile_size;
            let min_y = gmin_y + ty as f64 * tile_size;
            let max_x = (min_x + tile_size).min(gmax_x + 1e-6);
            let max_y = (min_y + tile_size).min(gmax_y + 1e-6);

            let ext_min_x = min_x - overlap;
            let ext_min_y = min_y - overlap;
            let ext_max_x = max_x + overlap;
            let ext_max_y = max_y + overlap;

            tiles.push(Tile {
                id: tiles.len(),
                building_indices: Vec::new(),
                bounds: (min_x, min_y, max_x, max_y),
                extended_bounds: (ext_min_x, ext_min_y, ext_max_x, ext_max_y),
            });
        }
    }

    // Assign each building to the nearest tile center (unique assignment)
    for (bid, centroid) in centroids.iter().enumerate() {
        let mut best_tile = 0;
        let mut best_dist_sq = f64::MAX;

        for (tid, tile) in tiles.iter().enumerate() {
            let (t_min_x, t_min_y, t_max_x, t_max_y) = tile.bounds;
            let cx = (t_min_x + t_max_x) * 0.5;
            let cy = (t_min_y + t_max_y) * 0.5;
            let dx = centroid.x - cx;
            let dy = centroid.y - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_tile = tid;
            }
        }

        tiles[best_tile].building_indices.push(bid);
    }

    // Remove empty tiles
    tiles.retain(|t| !t.building_indices.is_empty());

    // Re-number tile IDs
    for (i, tile) in tiles.iter_mut().enumerate() {
        tile.id = i;
    }

    // Log statistics
    let counts: Vec<usize> = tiles.iter().map(|t| t.building_indices.len()).collect();
    let min_c = counts.iter().copied().min().unwrap_or(0);
    let max_c = counts.iter().copied().max().unwrap_or(0);
    let avg_c = n as f64 / tiles.len().max(1) as f64;

    info!(
        "Tiling: {} non-empty tiles, buildings/tile: min={}, max={}, avg={:.0}",
        tiles.len(), min_c, max_c, avg_c,
    );

    tiles
}

/// Compute proportional antenna budget for each tile.
///
/// `k_tile = max(1, round(k * n_buildings_in_tile / n_total))`
///
/// If the sum exceeds k (due to rounding up), the largest tiles are decremented.
/// If the sum is less than k, the largest tiles get the extras.
#[allow(dead_code)]
pub fn allocate_k(tiles: &[Tile], k: usize, n_total: usize) -> Vec<usize> {
    if tiles.is_empty() {
        return Vec::new();
    }

    let mut budgets: Vec<usize> = tiles
        .iter()
        .map(|t| {
            let frac = t.building_indices.len() as f64 / n_total as f64;
            (frac * k as f64).round().max(1.0) as usize
        })
        .collect();

    let mut total: usize = budgets.iter().sum();

    // Sort tile indices by size (descending) for adjustments
    let mut indices_by_size: Vec<usize> = (0..tiles.len()).collect();
    indices_by_size.sort_by(|&a, &b| {
        tiles[b].building_indices.len().cmp(&tiles[a].building_indices.len())
    });

    // Adjust to match exactly k
    while total > k {
        // Decrement the largest tiles that have budget > 1
        for &idx in &indices_by_size {
            if budgets[idx] > 1 && total > k {
                budgets[idx] -= 1;
                total -= 1;
            }
        }
        if total > k {
            // All tiles are at 1 and we still exceed k — shouldn't happen
            // unless there are more tiles than k. Drop budget for smallest tiles.
            for &idx in indices_by_size.iter().rev() {
                if budgets[idx] > 0 && total > k {
                    budgets[idx] = 0;
                    total -= 1;
                }
            }
        }
    }

    while total < k {
        // Add extras to the largest tiles
        for &idx in &indices_by_size {
            if total < k {
                budgets[idx] += 1;
                total += 1;
            }
        }
    }

    budgets
}

/// Deduplicate antennas that are within `min_dist` of each other.
///
/// Since tiles overlap, nearby antennas from adjacent tiles may cover similar
/// areas. We keep the first occurrence and drop near-duplicates.
#[allow(dead_code)]
pub fn deduplicate_antennas(antennas: &[Point], min_dist: f64) -> Vec<Point> {
    let min_dist_sq = min_dist * min_dist;
    let mut result: Vec<Point> = Vec::with_capacity(antennas.len());

    for &ant in antennas {
        let is_dup = result.iter().any(|&existing| {
            let dx = ant.x - existing.x;
            let dy = ant.y - existing.y;
            dx * dx + dy * dy < min_dist_sq
        });
        if !is_dup {
            result.push(ant);
        }
    }

    result
}

/// Like `deduplicate_antennas` but returns a boolean mask instead of filtered points.
///
/// `mask[i]` is true if `antennas[i]` should be kept (not a near-duplicate of
/// an earlier antenna). This preserves the original indexing so callers can
/// correlate kept antennas with metadata (tile index, placement round, etc.).
#[allow(dead_code)]
pub fn deduplicate_mask(antennas: &[Point], min_dist: f64) -> Vec<bool> {
    let min_dist_sq = min_dist * min_dist;
    let mut kept: Vec<Point> = Vec::with_capacity(antennas.len());
    let mut mask = vec![false; antennas.len()];

    for (i, &ant) in antennas.iter().enumerate() {
        let is_dup = kept.iter().any(|&existing| {
            let dx = ant.x - existing.x;
            let dy = ant.y - existing.y;
            dx * dx + dy * dy < min_dist_sq
        });
        if !is_dup {
            kept.push(ant);
            mask[i] = true;
        }
    }

    mask
}

/// Get building indices within the extended bounds of a tile (for occluder set).
///
/// These are ALL buildings (not just the tile's assigned buildings) that could
/// potentially occlude sight lines within the tile.
#[allow(dead_code)]
pub fn occluder_building_indices(
    tile: &Tile,
    buildings: &[Polygon],
) -> Vec<usize> {
    let (ext_min_x, ext_min_y, ext_max_x, ext_max_y) = tile.extended_bounds;
    let mut indices = Vec::new();

    for (i, b) in buildings.iter().enumerate() {
        let (bx0, by0, bx1, by1) = b.bbox();
        // Check if building's AABB overlaps with extended tile bounds
        if bx1 >= ext_min_x && bx0 <= ext_max_x && by1 >= ext_min_y && by0 <= ext_max_y {
            indices.push(i);
        }
    }

    indices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Polygon;

    fn make_square(id: usize, cx: f64, cy: f64, half: f64) -> Polygon {
        Polygon::new(id, vec![
            Point::new(cx - half, cy - half),
            Point::new(cx + half, cy - half),
            Point::new(cx + half, cy + half),
            Point::new(cx - half, cy + half),
        ])
    }

    #[test]
    fn test_build_tiles_basic() {
        // 9 buildings in a 3x3 grid, each 10x10, spacing 20
        let mut buildings = Vec::new();
        for row in 0..3 {
            for col in 0..3 {
                let id = row * 3 + col;
                buildings.push(make_square(id, col as f64 * 20.0, row as f64 * 20.0, 5.0));
            }
        }

        let config = TileConfig {
            target_per_tile: 3,
            overlap_fraction: 0.3,
        };
        let tiles = build_tiles(&buildings, &config);

        // Should have created some tiles
        assert!(!tiles.is_empty());

        // All buildings must be assigned exactly once
        let mut assigned: Vec<bool> = vec![false; 9];
        for tile in &tiles {
            for &bid in &tile.building_indices {
                assert!(!assigned[bid], "building {} assigned twice", bid);
                assigned[bid] = true;
            }
        }
        assert!(assigned.iter().all(|&a| a), "some buildings unassigned");
    }

    #[test]
    fn test_allocate_k() {
        let tiles = vec![
            Tile { id: 0, building_indices: vec![0, 1, 2], bounds: (0.0, 0.0, 1.0, 1.0), extended_bounds: (0.0, 0.0, 1.0, 1.0) },
            Tile { id: 1, building_indices: vec![3, 4, 5, 6, 7], bounds: (1.0, 0.0, 2.0, 1.0), extended_bounds: (1.0, 0.0, 2.0, 1.0) },
            Tile { id: 2, building_indices: vec![8, 9], bounds: (0.0, 1.0, 1.0, 2.0), extended_bounds: (0.0, 1.0, 1.0, 2.0) },
        ];
        let budgets = allocate_k(&tiles, 10, 10);
        assert_eq!(budgets.iter().sum::<usize>(), 10);
        // Tile 1 has 5/10 buildings → should get ~5 antennas
        assert!(budgets[1] >= 4);
    }

    #[test]
    fn test_deduplicate_antennas() {
        let antennas = vec![
            Point::new(0.0, 0.0),
            Point::new(0.5, 0.0),  // within 1.0 of first
            Point::new(10.0, 10.0),
        ];
        let deduped = deduplicate_antennas(&antennas, 1.0);
        assert_eq!(deduped.len(), 2);
    }

    #[test]
    fn test_empty_input() {
        let tiles = build_tiles(&[], &TileConfig::default());
        assert!(tiles.is_empty());
    }
}
