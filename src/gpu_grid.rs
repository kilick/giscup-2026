//! Flat spatial grid for GPU-friendly edge lookup.
//!
//! The R-tree used for CPU visibility queries doesn't map to GPU memory.
//! This module builds a flat uniform grid in CSR (Compressed Sparse Row)
//! format that can be uploaded directly to GPU constant memory.
//!
//! Each grid cell stores indices of building edges whose AABB overlaps
//! that cell.  The kernel iterates over cells overlapping a sight-line
//! AABB and tests only those edges.

use crate::geometry::Polygon;

/// Flat spatial grid in CSR format, ready for GPU upload.
pub struct FlatSpatialGrid {
    pub nx: u32,
    pub ny: u32,
    pub origin_x: f64,
    pub origin_y: f64,
    pub cell_size: f64,
    /// `cell_offsets[cell_idx]` = start index into `edge_indices`.
    /// `cell_offsets[nx*ny]` = total count (sentinel).
    pub cell_offsets: Vec<u32>,
    /// Flat array of edge indices, grouped by cell.
    pub edge_indices: Vec<u32>,
}

/// All building edges flattened into parallel arrays for GPU upload.
pub struct FlatEdges {
    /// Interleaved [x0, y0, x1, y1] per edge.
    pub coords: Vec<f64>,
    /// Which building each edge belongs to.
    pub building_ids: Vec<u32>,
    /// `edge_offsets[bid]` = index of first edge of building `bid`.
    /// `edge_offsets[n_buildings]` = total edges (sentinel).
    pub building_edge_offsets: Vec<u32>,
    pub n_edges: usize,
}

/// All building vertices flattened in CSR layout for Phase 2 (point-in-polygon).
pub struct FlatVertices {
    /// Interleaved [x, y] per vertex.
    pub coords: Vec<f64>,
    /// `offsets[bid]` = index of first vertex of building `bid`.
    /// `offsets[n_buildings]` = total vertices (sentinel).
    pub offsets: Vec<u32>,
}

/// All sample points flattened for GPU upload.
pub struct FlatSamples {
    /// Interleaved [x, y] per sample.
    pub coords: Vec<f64>,
    /// Which building each sample belongs to.
    pub building_ids: Vec<u32>,
    /// Weight of each sample (perimeter fraction).
    pub weights: Vec<f64>,
    pub n_samples: usize,
}

/// Building AABBs for range filtering on GPU.
pub struct FlatAABBs {
    /// Interleaved [min_x, min_y, max_x, max_y] per building.
    pub data: Vec<f64>,
}

impl FlatEdges {
    /// Extract all edges from all buildings into flat arrays.
    pub fn from_buildings(buildings: &[Polygon]) -> Self {
        let mut coords = Vec::new();
        let mut building_ids = Vec::new();
        let mut building_edge_offsets = Vec::with_capacity(buildings.len() + 1);

        for (bid, poly) in buildings.iter().enumerate() {
            building_edge_offsets.push(coords.len() as u32 / 4);
            let n = poly.vertices.len();
            for i in 0..n {
                let a = &poly.vertices[i];
                let b = &poly.vertices[(i + 1) % n];
                coords.push(a.x);
                coords.push(a.y);
                coords.push(b.x);
                coords.push(b.y);
                building_ids.push(bid as u32);
            }
        }
        building_edge_offsets.push(coords.len() as u32 / 4);

        let n_edges = building_ids.len();
        Self { coords, building_ids, building_edge_offsets, n_edges }
    }
}

impl FlatVertices {
    /// Extract all vertices in CSR layout.
    pub fn from_buildings(buildings: &[Polygon]) -> Self {
        let mut coords = Vec::new();
        let mut offsets = Vec::with_capacity(buildings.len() + 1);

        for poly in buildings {
            offsets.push(coords.len() as u32 / 2);
            for v in &poly.vertices {
                coords.push(v.x);
                coords.push(v.y);
            }
        }
        offsets.push(coords.len() as u32 / 2);

        Self { coords, offsets }
    }
}

impl FlatSamples {
    /// Extract all sample points from sampled buildings.
    pub fn from_sampled(sampled: &[crate::coverage::SampledBuilding]) -> Self {
        let mut coords = Vec::new();
        let mut building_ids = Vec::new();
        let mut weights = Vec::new();

        for sb in sampled {
            for &(pt, w) in &sb.samples {
                coords.push(pt.x);
                coords.push(pt.y);
                building_ids.push(sb.id as u32);
                weights.push(w);
            }
        }

        let n_samples = building_ids.len();
        Self { coords, building_ids, weights, n_samples }
    }
}

impl FlatAABBs {
    /// Compute AABB per building.
    pub fn from_buildings(buildings: &[Polygon]) -> Self {
        let mut data = Vec::with_capacity(buildings.len() * 4);
        for poly in buildings {
            let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
            let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
            for v in &poly.vertices {
                min_x = min_x.min(v.x);
                min_y = min_y.min(v.y);
                max_x = max_x.max(v.x);
                max_y = max_y.max(v.y);
            }
            data.push(min_x);
            data.push(min_y);
            data.push(max_x);
            data.push(max_y);
        }
        Self { data }
    }
}

impl FlatSpatialGrid {
    /// Build the grid from flattened edges.
    ///
    /// `cell_size` controls resolution.  A good default is `bbox_diag / 256`.
    pub fn build(
        edge_coords: &[f64],  // [x0,y0,x1,y1] per edge
        n_edges: usize,
        origin_x: f64,
        origin_y: f64,
        width: f64,
        height: f64,
        cell_size: f64,
    ) -> Self {
        let nx = ((width / cell_size).ceil() as u32).max(1);
        let ny = ((height / cell_size).ceil() as u32).max(1);
        let n_cells = (nx * ny) as usize;

        // Count edges per cell
        let mut counts = vec![0u32; n_cells];
        let mut cell_edges: Vec<Vec<u32>> = vec![Vec::new(); n_cells];

        let eps = cell_size * 0.01; // small padding

        for ei in 0..n_edges {
            let x0 = edge_coords[4 * ei];
            let y0 = edge_coords[4 * ei + 1];
            let x1 = edge_coords[4 * ei + 2];
            let y1 = edge_coords[4 * ei + 3];

            // Edge AABB
            let emin_x = x0.min(x1) - eps;
            let emin_y = y0.min(y1) - eps;
            let emax_x = x0.max(x1) + eps;
            let emax_y = y0.max(y1) + eps;

            // Grid cells overlapping the edge AABB
            let gx0 = ((emin_x - origin_x) / cell_size).floor().max(0.0) as u32;
            let gy0 = ((emin_y - origin_y) / cell_size).floor().max(0.0) as u32;
            let gx1 = ((emax_x - origin_x) / cell_size).floor().min((nx - 1) as f64) as u32;
            let gy1 = ((emax_y - origin_y) / cell_size).floor().min((ny - 1) as f64) as u32;

            for gy in gy0..=gy1 {
                for gx in gx0..=gx1 {
                    let cell = (gy * nx + gx) as usize;
                    if cell < n_cells {
                        cell_edges[cell].push(ei as u32);
                        counts[cell] += 1;
                    }
                }
            }
        }

        // Convert to CSR
        let mut cell_offsets = Vec::with_capacity(n_cells + 1);
        let mut flat_indices = Vec::new();
        let mut offset = 0u32;
        for cell in 0..n_cells {
            cell_offsets.push(offset);
            flat_indices.extend_from_slice(&cell_edges[cell]);
            offset += counts[cell];
        }
        cell_offsets.push(offset);

        Self {
            nx,
            ny,
            origin_x,
            origin_y,
            cell_size,
            cell_offsets,
            edge_indices: flat_indices,
        }
    }

    /// Build from buildings with automatic cell size.
    pub fn from_buildings(buildings: &[Polygon], edge_coords: &[f64], n_edges: usize) -> Self {
        let (mut min_x, mut min_y) = (f64::MAX, f64::MAX);
        let (mut max_x, mut max_y) = (f64::MIN, f64::MIN);
        for poly in buildings {
            for v in &poly.vertices {
                min_x = min_x.min(v.x);
                min_y = min_y.min(v.y);
                max_x = max_x.max(v.x);
                max_y = max_y.max(v.y);
            }
        }
        let w = (max_x - min_x).max(1.0);
        let h = (max_y - min_y).max(1.0);
        let diag = (w * w + h * h).sqrt();
        // Target ~256x256 grid, capped at 512x512
        let cell_size = (diag / 256.0).max(1.0);

        Self::build(edge_coords, n_edges, min_x, min_y, w, h, cell_size)
    }

    /// Total number of edge references stored.
    pub fn total_entries(&self) -> usize {
        self.edge_indices.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Point, Polygon};

    fn square(x: f64, y: f64, size: f64, id: usize) -> Polygon {
        Polygon {
            id,
            vertices: vec![
                Point { x, y },
                Point { x: x + size, y },
                Point { x: x + size, y: y + size },
                Point { x, y: y + size },
            ],
        }
    }

    #[test]
    fn flat_edges_basic() {
        let buildings = vec![square(0.0, 0.0, 10.0, 0), square(20.0, 0.0, 5.0, 1)];
        let fe = FlatEdges::from_buildings(&buildings);
        assert_eq!(fe.n_edges, 8); // 4 + 4
        assert_eq!(fe.building_edge_offsets, vec![0, 4, 8]);
    }

    #[test]
    fn spatial_grid_contains_edges() {
        let buildings = vec![square(0.0, 0.0, 10.0, 0)];
        let fe = FlatEdges::from_buildings(&buildings);
        let grid = FlatSpatialGrid::from_buildings(&buildings, &fe.coords, fe.n_edges);

        // The grid should have at least one cell with edges
        let total = grid.total_entries();
        assert!(total >= 4, "Grid should contain all 4 edges, got {}", total);
    }

    #[test]
    fn flat_aabbs() {
        let buildings = vec![square(5.0, 10.0, 3.0, 0)];
        let aabbs = FlatAABBs::from_buildings(&buildings);
        assert_eq!(aabbs.data.len(), 4);
        assert!((aabbs.data[0] - 5.0).abs() < 1e-9); // min_x
        assert!((aabbs.data[1] - 10.0).abs() < 1e-9); // min_y
        assert!((aabbs.data[2] - 8.0).abs() < 1e-9);  // max_x
        assert!((aabbs.data[3] - 13.0).abs() < 1e-9); // max_y
    }
}
