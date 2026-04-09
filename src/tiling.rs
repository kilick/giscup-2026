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

/// Build spatial tiles via quadtree subdivision: recursively split the
/// bounding box into 4 quadrants until each leaf has ≤ `target` buildings,
/// or the leaf side length is below half the regular-grid tile size.
///
/// This adapts naturally to non-uniform building density: dense regions get
/// many small tiles, sparse regions get a few large ones.  On uniform-density
/// data the result is similar to the regular grid but with fewer
/// underpopulated edge tiles.
///
/// The split-size floor (`regular_tile_size * 0.5`) prevents pathological
/// recursion in dense pockets where 4-way splits would produce many
/// near-empty children.
pub fn build_tiles_adaptive(
    buildings: &[Polygon],
    config: &TileConfig,
) -> Vec<Tile> {
    let n = buildings.len();
    if n == 0 {
        return Vec::new();
    }

    // Compute global bbox.
    let (mut gmin_x, mut gmin_y) = (f64::MAX, f64::MAX);
    let (mut gmax_x, mut gmax_y) = (f64::MIN, f64::MIN);
    for b in buildings {
        let (bx0, by0, bx1, by1) = b.bbox();
        gmin_x = gmin_x.min(bx0);
        gmin_y = gmin_y.min(by0);
        gmax_x = gmax_x.max(bx1);
        gmax_y = gmax_y.max(by1);
    }

    // Pre-compute centroids for all buildings (so we don't recompute on every split).
    let centroids: Vec<Point> = buildings.iter().map(|b| b.centroid()).collect();

    // Estimate min tile size from the regular-grid algorithm so the quadtree
    // doesn't subdivide forever in dense pockets.  Same overlap fraction as
    // the regular path.
    let total_area = (gmax_x - gmin_x) * (gmax_y - gmin_y);
    let regular_tile_size = (total_area * config.target_per_tile as f64 / n as f64).sqrt();
    let min_split_size = regular_tile_size * 0.5;
    let overlap = regular_tile_size * config.overlap_fraction;

    // BFS quadtree split.
    let mut leaves: Vec<Tile> = Vec::new();
    let mut stack: Vec<(f64, f64, f64, f64, Vec<usize>)> = vec![(
        gmin_x, gmin_y, gmax_x, gmax_y, (0..n).collect(),
    )];

    while let Some((min_x, min_y, max_x, max_y, bids)) = stack.pop() {
        let width = max_x - min_x;
        let height = max_y - min_y;
        let too_small = width < min_split_size || height < min_split_size;

        if bids.len() <= config.target_per_tile || too_small {
            // Leaf — emit as a tile.
            if !bids.is_empty() {
                let ext_min_x = min_x - overlap;
                let ext_min_y = min_y - overlap;
                let ext_max_x = max_x + overlap;
                let ext_max_y = max_y + overlap;
                leaves.push(Tile {
                    id: leaves.len(),
                    building_indices: bids,
                    bounds: (min_x, min_y, max_x, max_y),
                    extended_bounds: (ext_min_x, ext_min_y, ext_max_x, ext_max_y),
                });
            }
            continue;
        }

        // Split into 4 quadrants based on centroid position.
        let mid_x = (min_x + max_x) * 0.5;
        let mid_y = (min_y + max_y) * 0.5;
        let mut q: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for bid in bids {
            let c = centroids[bid];
            let qi = (if c.x > mid_x { 1 } else { 0 })
                | (if c.y > mid_y { 2 } else { 0 });
            q[qi].push(bid);
        }
        // Tile IDs are reassigned at the end via leaves.iter_mut().enumerate(),
        // so the order in which we push children doesn't affect downstream
        // consumers — only the order in which the BFS visits them.
        let [q0, q1, q2, q3] = q;
        stack.push((mid_x, mid_y, max_x, max_y, q3));
        stack.push((min_x, mid_y, mid_x, max_y, q2));
        stack.push((mid_x, min_y, max_x, mid_y, q1));
        stack.push((min_x, min_y, mid_x, mid_y, q0));
    }

    // Re-number tile IDs so they're contiguous after the BFS.
    for (i, tile) in leaves.iter_mut().enumerate() {
        tile.id = i;
    }

    let counts: Vec<usize> = leaves.iter().map(|t| t.building_indices.len()).collect();
    let min_c = counts.iter().copied().min().unwrap_or(0);
    let max_c = counts.iter().copied().max().unwrap_or(0);
    let avg_c = n as f64 / leaves.len().max(1) as f64;
    info!(
        "Adaptive tiling: {} non-empty tiles (quadtree), buildings/tile: min={}, max={}, avg={:.0}",
        leaves.len(), min_c, max_c, avg_c,
    );

    leaves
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

/// A boundary region between two adjacent tiles.
///
/// Contains the global building indices and antenna positions from both tiles
/// that are within a buffer zone of the shared edge. This enables cross-tile
/// optimization: an antenna from tile A may cover buildings assigned to tile B.
#[derive(Debug)]
pub struct BoundaryRegion {
    /// The two tile indices (into the tiles array) that share this boundary.
    #[allow(dead_code)]
    pub tile_a: usize,
    #[allow(dead_code)]
    pub tile_b: usize,
    /// Global building indices within the buffer zone (from both tiles).
    pub building_indices: Vec<usize>,
    /// Indices into the global antenna list for antennas near this boundary.
    pub antenna_indices: Vec<usize>,
}

/// Identify boundary regions between pairs of adjacent tiles.
///
/// Two tiles are "adjacent" if their tight bounds share an edge (i.e., one
/// tile's max_x ≈ the other's min_x, or similarly for y). For each such pair,
/// we collect buildings whose centroid is within `buffer_dist` of the shared
/// edge, and antennas within the same buffer.
///
/// `antennas` is the global list of placed antennas. `antenna_tile` maps each
/// antenna index to the tile it was placed from. `buildings` is the global
/// building array.
pub fn find_boundary_regions(
    tiles: &[Tile],
    buildings: &[Polygon],
    antennas: &[Point],
    antenna_tile: &[usize],
    buffer_dist: f64,
) -> Vec<BoundaryRegion> {
    let edge_tol = buffer_dist * 0.1; // tolerance for detecting shared edges
    let mut regions = Vec::new();

    for i in 0..tiles.len() {
        let (ax0, ay0, ax1, ay1) = tiles[i].bounds;
        for j in (i + 1)..tiles.len() {
            let (bx0, by0, bx1, by1) = tiles[j].bounds;

            // Check if tiles share an edge.
            // Shared vertical edge: tile_i.max_x ≈ tile_j.min_x (or vice versa)
            // and their y-ranges overlap.
            // Shared horizontal edge: tile_i.max_y ≈ tile_j.min_y (or vice versa)
            // and their x-ranges overlap.

            let y_overlap = ay0 < by1 + edge_tol && by0 < ay1 + edge_tol;
            let x_overlap = ax0 < bx1 + edge_tol && bx0 < ax1 + edge_tol;

            let shared_edge: Option<(f64, bool)> = if y_overlap {
                // Check vertical shared edge
                if (ax1 - bx0).abs() < edge_tol {
                    Some((ax1, true)) // vertical edge at x = ax1
                } else if (bx1 - ax0).abs() < edge_tol {
                    Some((ax0, true)) // vertical edge at x = ax0
                } else {
                    None
                }
            } else {
                None
            }
            .or_else(|| {
                if x_overlap {
                    // Check horizontal shared edge
                    if (ay1 - by0).abs() < edge_tol {
                        Some((ay1, false)) // horizontal edge at y = ay1
                    } else if (by1 - ay0).abs() < edge_tol {
                        Some((ay0, false)) // horizontal edge at y = ay0
                    } else {
                        None
                    }
                } else {
                    None
                }
            });

            let (edge_coord, is_vertical) = match shared_edge {
                Some(e) => e,
                None => continue,
            };

            // Collect buildings near the shared edge from both tiles.
            let mut bldg_indices = Vec::new();
            let mut seen = std::collections::HashSet::new();

            for &ti in &[i, j] {
                for &gid in &tiles[ti].building_indices {
                    if seen.contains(&gid) {
                        continue;
                    }
                    let c = buildings[gid].centroid();
                    let dist = if is_vertical {
                        (c.x - edge_coord).abs()
                    } else {
                        (c.y - edge_coord).abs()
                    };
                    if dist <= buffer_dist {
                        bldg_indices.push(gid);
                        seen.insert(gid);
                    }
                }
            }

            // Collect antennas near the shared edge from both tiles.
            let mut ant_indices = Vec::new();
            for (ai, &ant) in antennas.iter().enumerate() {
                if antenna_tile[ai] != i && antenna_tile[ai] != j {
                    continue;
                }
                let dist = if is_vertical {
                    (ant.x - edge_coord).abs()
                } else {
                    (ant.y - edge_coord).abs()
                };
                if dist <= buffer_dist {
                    ant_indices.push(ai);
                }
            }

            // Only create a region if there are both buildings and antennas to optimize
            if bldg_indices.len() >= 2 && !ant_indices.is_empty() {
                regions.push(BoundaryRegion {
                    tile_a: i,
                    tile_b: j,
                    building_indices: bldg_indices,
                    antenna_indices: ant_indices,
                });
            }
        }
    }

    regions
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

    #[test]
    fn test_find_boundary_regions_adjacent() {
        // Two adjacent tiles sharing a vertical edge at x=10.0
        let tiles = vec![
            Tile {
                id: 0,
                building_indices: vec![0, 1],
                bounds: (0.0, 0.0, 10.0, 10.0),
                extended_bounds: (-3.0, -3.0, 13.0, 13.0),
            },
            Tile {
                id: 1,
                building_indices: vec![2, 3],
                bounds: (10.0, 0.0, 20.0, 10.0),
                extended_bounds: (7.0, -3.0, 23.0, 13.0),
            },
        ];

        // Buildings near the shared edge at x=10
        let buildings = vec![
            make_square(0, 2.0, 5.0, 1.0),   // far from edge
            make_square(1, 8.0, 5.0, 1.0),   // near edge (dist=2)
            make_square(2, 12.0, 5.0, 1.0),  // near edge (dist=2)
            make_square(3, 18.0, 5.0, 1.0),  // far from edge
        ];

        // Antennas: one near edge from each tile
        let antennas = vec![
            Point::new(9.0, 5.0),   // tile 0, near edge
            Point::new(11.0, 5.0),  // tile 1, near edge
            Point::new(2.0, 5.0),   // tile 0, far from edge
        ];
        let antenna_tile = vec![0, 1, 0];

        let regions = find_boundary_regions(&tiles, &buildings, &antennas, &antenna_tile, 5.0);

        assert_eq!(regions.len(), 1, "should find exactly one boundary region");
        let r = &regions[0];
        // Buildings 1 (x=8, dist=2) and 2 (x=12, dist=2) are within buffer 5.0
        assert!(r.building_indices.contains(&1), "building 1 should be in boundary region");
        assert!(r.building_indices.contains(&2), "building 2 should be in boundary region");
        // Antennas 0 (x=9) and 1 (x=11) are within buffer, antenna 2 (x=2) is not
        assert!(r.antenna_indices.contains(&0), "antenna 0 should be in boundary region");
        assert!(r.antenna_indices.contains(&1), "antenna 1 should be in boundary region");
        assert!(!r.antenna_indices.contains(&2), "antenna 2 should NOT be in boundary region");
    }

    #[test]
    fn test_find_boundary_regions_no_shared_edge() {
        // Two tiles that don't touch
        let tiles = vec![
            Tile {
                id: 0,
                building_indices: vec![0],
                bounds: (0.0, 0.0, 10.0, 10.0),
                extended_bounds: (0.0, 0.0, 10.0, 10.0),
            },
            Tile {
                id: 1,
                building_indices: vec![1],
                bounds: (20.0, 0.0, 30.0, 10.0),
                extended_bounds: (20.0, 0.0, 30.0, 10.0),
            },
        ];

        let buildings = vec![
            make_square(0, 5.0, 5.0, 1.0),
            make_square(1, 25.0, 5.0, 1.0),
        ];
        let antennas = vec![Point::new(5.0, 5.0), Point::new(25.0, 5.0)];
        let antenna_tile = vec![0, 1];

        let regions = find_boundary_regions(&tiles, &buildings, &antennas, &antenna_tile, 5.0);
        assert!(regions.is_empty(), "non-adjacent tiles should have no boundary region");
    }

    #[test]
    fn test_find_boundary_regions_horizontal() {
        // Two tiles sharing a horizontal edge at y=10.0
        let tiles = vec![
            Tile {
                id: 0,
                building_indices: vec![0],
                bounds: (0.0, 0.0, 10.0, 10.0),
                extended_bounds: (0.0, 0.0, 10.0, 10.0),
            },
            Tile {
                id: 1,
                building_indices: vec![1],
                bounds: (0.0, 10.0, 10.0, 20.0),
                extended_bounds: (0.0, 10.0, 10.0, 20.0),
            },
        ];

        let buildings = vec![
            make_square(0, 5.0, 8.0, 1.0),   // near edge (dist=2)
            make_square(1, 5.0, 12.0, 1.0),  // near edge (dist=2)
        ];
        let antennas = vec![Point::new(5.0, 9.0), Point::new(5.0, 11.0)];
        let antenna_tile = vec![0, 1];

        let regions = find_boundary_regions(&tiles, &buildings, &antennas, &antenna_tile, 5.0);
        assert_eq!(regions.len(), 1, "should find horizontal boundary region");
        assert_eq!(regions[0].building_indices.len(), 2);
        assert_eq!(regions[0].antenna_indices.len(), 2);
    }
}
