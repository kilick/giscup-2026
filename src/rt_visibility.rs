//! On-the-fly GPU visibility evaluation using spatial grid.
//!
//! Instead of precomputing a vis_table for fixed candidate positions,
//! this engine evaluates visibility from arbitrary antenna positions
//! in real-time. Enables SA with continuous positions (not limited
//! to discrete candidates).
//!
//! Feature-gated: `--features cuda`

#[cfg(feature = "cuda")]
use crate::coverage::SampledBuilding;
#[cfg(feature = "cuda")]
use crate::geometry::{Point, Polygon};
#[cfg(feature = "cuda")]
use crate::gpu_grid::{FlatEdges, FlatSpatialGrid, FlatSamples, FlatAABBs};
#[cfg(feature = "cuda")]
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
#[cfg(feature = "cuda")]
use cudarc::driver::sys::{CUfunction, CUmodule};
#[cfg(feature = "cuda")]
use log::info;
#[cfg(feature = "cuda")]
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
const RT_PTX_SRC: &str = include_str!("../kernels/rt_visibility.ptx");

/// GPU engine for on-the-fly visibility queries.
/// Holds the spatial grid and building geometry on GPU.
#[cfg(feature = "cuda")]
pub struct RtVisibilityEngine {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    cu_module: CUmodule,
    fn_rt_vis: CUfunction,

    // Spatial grid (read-only on GPU)
    d_edge_coords: CudaSlice<f64>,
    d_edge_building_ids: CudaSlice<i32>,
    d_grid_offsets: CudaSlice<i32>,
    d_grid_edge_indices: CudaSlice<i32>,
    grid_nx: i32,
    grid_ny: i32,
    grid_origin_x: f64,
    grid_origin_y: f64,
    grid_cell_size: f64,

    // Building geometry for Phase 2
    d_bld_vertices: CudaSlice<f64>,
    d_bld_vertex_offsets: CudaSlice<i32>,
    d_bld_aabbs: CudaSlice<f64>,
    d_bld_edge_offsets: CudaSlice<i32>,
    n_buildings: i32,

    // Sample data (uploaded once)
    d_sample_coords: CudaSlice<f64>,
    d_sample_building_ids: CudaSlice<i32>,
    total_samples: usize,

    // Output buffer (reused)
    d_output: CudaSlice<u32>,
    words_per_query: usize,
}

#[cfg(feature = "cuda")]
unsafe impl Send for RtVisibilityEngine {}

#[cfg(feature = "cuda")]
impl RtVisibilityEngine {
    /// Create the engine by uploading all building geometry to GPU.
    pub fn new(
        buildings: &[Polygon],
        sampled: &[SampledBuilding],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let start = Instant::now();
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();

        // Load PTX
        let cu_module = unsafe {
            let ptx = std::ffi::CString::new(RT_PTX_SRC)?;
            cudarc::driver::result::module::load_data(ptx.as_ptr() as *const _)?
        };
        let fn_rt_vis = {
            let name = std::ffi::CString::new("rt_visibility_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };

        // Build flat data structures
        let edges = FlatEdges::from_buildings(buildings);
        let grid = FlatSpatialGrid::from_buildings(buildings, &edges.coords, edges.n_edges);
        let aabbs = FlatAABBs::from_buildings(buildings);

        // Build flat vertices
        let mut vert_coords: Vec<f64> = Vec::new();
        let mut vert_offsets: Vec<i32> = vec![0];
        for b in buildings {
            for v in &b.vertices {
                vert_coords.push(v.x);
                vert_coords.push(v.y);
            }
            vert_offsets.push(vert_coords.len() as i32 / 2);
        }

        // Build edge offsets per building
        let mut edge_offsets: Vec<i32> = vec![0];
        let mut cumulative = 0i32;
        for b in buildings {
            cumulative += b.vertices.len() as i32;
            edge_offsets.push(cumulative);
        }

        // Build flat samples
        let mut sample_coords: Vec<f64> = Vec::new();
        let mut sample_bids: Vec<i32> = Vec::new();
        for sb in sampled {
            for &(pt, _) in &sb.samples {
                sample_coords.push(pt.x);
                sample_coords.push(pt.y);
                sample_bids.push(sb.id as i32);
            }
        }
        let total_samples = sample_bids.len();
        let words_per_query = (total_samples + 31) / 32;

        // Upload to GPU
        let d_edge_coords = stream.clone_htod(&edges.coords)?;
        let d_edge_building_ids: CudaSlice<i32> = stream.clone_htod(
            &edges.building_ids.iter().map(|&x| x as i32).collect::<Vec<_>>()
        )?;
        let d_grid_offsets: CudaSlice<i32> = stream.clone_htod(
            &grid.cell_offsets.iter().map(|&x| x as i32).collect::<Vec<_>>()
        )?;
        let d_grid_edge_indices: CudaSlice<i32> = stream.clone_htod(
            &grid.edge_indices.iter().map(|&x| x as i32).collect::<Vec<_>>()
        )?;
        let d_bld_vertices = stream.clone_htod(&vert_coords)?;
        let d_bld_vertex_offsets = stream.clone_htod(&vert_offsets)?;
        let d_bld_aabbs = stream.clone_htod(&aabbs.data)?;
        let d_bld_edge_offsets: CudaSlice<i32> = stream.clone_htod(
            &edge_offsets
        )?;
        let d_sample_coords = stream.clone_htod(&sample_coords)?;
        let d_sample_building_ids = stream.clone_htod(&sample_bids)?;
        let d_output: CudaSlice<u32> = stream.alloc_zeros(words_per_query)?;

        let elapsed = start.elapsed();
        info!("RT visibility engine initialized in {:.3}s ({} buildings, {} samples, {} edges)",
            elapsed.as_secs_f64(), buildings.len(), total_samples, edges.n_edges);

        Ok(Self {
            ctx, stream, cu_module, fn_rt_vis,
            d_edge_coords, d_edge_building_ids,
            d_grid_offsets, d_grid_edge_indices,
            grid_nx: grid.nx as i32,
            grid_ny: grid.ny as i32,
            grid_origin_x: grid.origin_x,
            grid_origin_y: grid.origin_y,
            grid_cell_size: grid.cell_size,
            d_bld_vertices, d_bld_vertex_offsets,
            d_bld_aabbs, d_bld_edge_offsets,
            n_buildings: buildings.len() as i32,
            d_sample_coords, d_sample_building_ids,
            total_samples, d_output, words_per_query,
        })
    }

    /// Evaluate visibility from an arbitrary antenna position to all samples.
    /// Returns a Vec<bool> indexed by flat sample index (same layout as SampledBuilding).
    pub fn evaluate(
        &mut self,
        antenna: Point,
        antenna_building_id: i32,
        max_range: Option<f64>,
    ) -> Result<Vec<bool>, Box<dyn std::error::Error>> {
        let stream = &self.stream;

        // Clear output buffer
        let zeros = vec![0u32; self.words_per_query];
        stream.memcpy_htod(&zeros, &mut self.d_output)?;

        // Launch kernel
        let block_size = 256u32;
        let grid_dim = ((self.total_samples as u32) + block_size - 1) / block_size;

        let max_range_sq = max_range.map_or(0.0, |r| r * r);

        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }

        let ptr_sample_coords = dev_ptr(&self.d_sample_coords, stream);
        let ptr_sample_bids = dev_ptr(&self.d_sample_building_ids, stream);
        let ptr_edge_coords = dev_ptr(&self.d_edge_coords, stream);
        let ptr_edge_bids = dev_ptr(&self.d_edge_building_ids, stream);
        let ptr_grid_offsets = dev_ptr(&self.d_grid_offsets, stream);
        let ptr_grid_edges = dev_ptr(&self.d_grid_edge_indices, stream);
        let ptr_bld_verts = dev_ptr(&self.d_bld_vertices, stream);
        let ptr_bld_voffsets = dev_ptr(&self.d_bld_vertex_offsets, stream);
        let ptr_bld_aabbs = dev_ptr(&self.d_bld_aabbs, stream);
        let ptr_bld_eoffsets = dev_ptr(&self.d_bld_edge_offsets, stream);
        let ptr_output = dev_ptr(&self.d_output, stream);

        let n_samples_i32 = self.total_samples as i32;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &antenna.x as *const _ as *mut _,
                &antenna.y as *const _ as *mut _,
                &antenna_building_id as *const _ as *mut _,
                &ptr_sample_coords as *const _ as *mut _,
                &ptr_sample_bids as *const _ as *mut _,
                &n_samples_i32 as *const _ as *mut _,
                &ptr_edge_coords as *const _ as *mut _,
                &ptr_edge_bids as *const _ as *mut _,
                &ptr_grid_offsets as *const _ as *mut _,
                &ptr_grid_edges as *const _ as *mut _,
                &self.grid_nx as *const _ as *mut _,
                &self.grid_ny as *const _ as *mut _,
                &self.grid_origin_x as *const _ as *mut _,
                &self.grid_origin_y as *const _ as *mut _,
                &self.grid_cell_size as *const _ as *mut _,
                &ptr_bld_verts as *const _ as *mut _,
                &ptr_bld_voffsets as *const _ as *mut _,
                &ptr_bld_aabbs as *const _ as *mut _,
                &ptr_bld_eoffsets as *const _ as *mut _,
                &self.n_buildings as *const _ as *mut _,
                &ptr_output as *const _ as *mut _,
                &max_range_sq as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                self.fn_rt_vis,
                (grid_dim, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;
        }

        stream.synchronize()?;

        // Download and unpack results
        let output_words = stream.clone_dtoh(&self.d_output)?;
        let mut visible = vec![false; self.total_samples];
        for si in 0..self.total_samples {
            let word = si / 32;
            let bit = si % 32;
            if word < output_words.len() && (output_words[word] >> bit) & 1 != 0 {
                visible[si] = true;
            }
        }

        Ok(visible)
    }
}
