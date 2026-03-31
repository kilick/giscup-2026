//! GPU-accelerated visibility precompute using CUDA driver API.
//!
//! Uses cudarc's low-level driver bindings to load pre-compiled PTX
//! and launch the visibility kernel.  Does NOT require nvrtc DLL.
//!
//! **`GpuVisibilityEngine`** holds a CUDA context and loaded PTX module,
//! allowing multiple `build_vis_table` calls without re-initializing CUDA.
//! This is critical for the tiled solver where ~169 tiles each need a
//! vis_table — initializing CUDA once saves ~0.5s per tile.

use crate::coverage::SampledBuilding;
use crate::geometry::Polygon;
use crate::gpu_grid::{FlatAABBs, FlatEdges, FlatSamples, FlatSpatialGrid, FlatVertices};
use crate::precompute::{BuildingVis, VisibilityTable};
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use cudarc::driver::sys::{CUfunction, CUmodule};
use log::info;
use std::sync::Arc;
use std::time::Instant;

const PTX_SRC: &str = include_str!("../kernels/visibility.ptx");

/// Reusable GPU engine for visibility precompute.
///
/// Initializes CUDA context and loads the visibility kernel PTX once.
/// Call `build_vis_table()` repeatedly for different tile data without
/// paying the CUDA init cost each time.
pub struct GpuVisibilityEngine {
    #[allow(dead_code)]
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    cu_module: CUmodule,
    cu_function: CUfunction,
}

// CUmodule and CUfunction are raw pointers, but we only use them from
// a single thread at a time (tiles are processed sequentially through the GPU).
unsafe impl Send for GpuVisibilityEngine {}

impl GpuVisibilityEngine {
    /// Initialize CUDA context and load the visibility kernel PTX.
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let init_start = Instant::now();
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();

        let cu_module = {
            use std::ffi::CString;
            ctx.bind_to_thread()?;
            let ptx_cstr = CString::new(PTX_SRC)?;
            unsafe { cudarc::driver::result::module::load_data(ptx_cstr.as_ptr() as *const _) }?
        };
        let cu_function = {
            use std::ffi::CString;
            let name = CString::new("visibility_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };

        info!("GpuVisibilityEngine initialized in {:.3}s", init_start.elapsed().as_secs_f64());

        Ok(Self { ctx, stream, cu_module, cu_function })
    }

    /// Build a visibility table for the given candidates/buildings on the GPU.
    ///
    /// This uploads tile-specific data, launches the kernel, downloads results,
    /// and constructs a `VisibilityTable`. The CUDA context and module are reused
    /// across calls.
    pub fn build_vis_table(
        &self,
        candidates: &[crate::optimizer::Candidate],
        buildings: &[Polygon],
        sampled: &[SampledBuilding],
        max_range: Option<f64>,
        spu: f64,
    ) -> Result<VisibilityTable, Box<dyn std::error::Error>> {
        let total_start = Instant::now();
        let n_buildings = buildings.len();
        let n_candidates = candidates.len();

        let flat_edges = FlatEdges::from_buildings(buildings);
        let flat_verts = FlatVertices::from_buildings(buildings);
        let flat_samples = FlatSamples::from_sampled(sampled);
        let flat_aabbs = FlatAABBs::from_buildings(buildings);
        let grid = FlatSpatialGrid::from_buildings(buildings, &flat_edges.coords, flat_edges.n_edges);

        let n_samples = flat_samples.n_samples;
        let words_per_cand = (n_samples + 31) / 32;
        let max_range_sq: f64 = max_range.map_or(-1.0, |r| r * r);

        // Bind context to current thread (required when engine is used from
        // a different thread than the one that created it)
        self.ctx.bind_to_thread()?;

        let stream = &self.stream;

        // Upload data
        let cand_flat: Vec<f64> = candidates.iter()
            .flat_map(|c| [c.position.x, c.position.y]).collect();
        let d_candidates = stream.clone_htod(&cand_flat)?;

        let d_samples = stream.clone_htod(&flat_samples.coords)?;
        let d_sample_bids = stream.clone_htod(
            &flat_samples.building_ids.iter().map(|&b| b as i32).collect::<Vec<_>>()
        )?;

        let d_edges = stream.clone_htod(&flat_edges.coords)?;

        let d_cell_offsets = stream.clone_htod(
            &grid.cell_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
        )?;
        let d_grid_edges = stream.clone_htod(
            &grid.edge_indices.iter().map(|&e| e as i32).collect::<Vec<_>>()
        )?;

        let d_bld_verts = stream.clone_htod(&flat_verts.coords)?;
        let d_bld_voff = stream.clone_htod(
            &flat_verts.offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
        )?;
        let d_bld_eoff = stream.clone_htod(
            &flat_edges.building_edge_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
        )?;
        let d_bld_aabbs = stream.clone_htod(&flat_aabbs.data)?;

        // Helper to get raw device pointer from CudaSlice
        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            use cudarc::driver::DevicePtr;
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }

        // Get all device pointers
        let ptr_candidates = dev_ptr(&d_candidates, stream);
        let ptr_samples = dev_ptr(&d_samples, stream);
        let ptr_sample_bids = dev_ptr(&d_sample_bids, stream);
        let ptr_edges = dev_ptr(&d_edges, stream);
        let ptr_cell_offsets = dev_ptr(&d_cell_offsets, stream);
        let ptr_grid_edges = dev_ptr(&d_grid_edges, stream);
        let ptr_bld_verts = dev_ptr(&d_bld_verts, stream);
        let ptr_bld_voff = dev_ptr(&d_bld_voff, stream);
        let ptr_bld_eoff = dev_ptr(&d_bld_eoff, stream);
        let ptr_bld_aabbs = dev_ptr(&d_bld_aabbs, stream);

        // Adaptive batch size based on output buffer memory.
        let max_output_bytes = 512 * 1024 * 1024usize;
        let bytes_per_cand = words_per_cand * 4;
        let batch_size = if bytes_per_cand > 0 {
            (max_output_bytes / bytes_per_cand).max(1).min(2000)
        } else {
            2000
        };
        let mut all_entries: Vec<Vec<BuildingVis>> = Vec::with_capacity(n_candidates);

        let n_cand_total_i = n_candidates as i32;
        let n_samples_i = n_samples as i32;
        let n_edges_i = flat_edges.n_edges as i32;
        let grid_nx_i = grid.nx as i32;
        let grid_ny_i = grid.ny as i32;
        let origin_x = grid.origin_x;
        let origin_y = grid.origin_y;
        let cell_size_v = grid.cell_size;
        let words_per_cand_i = words_per_cand as i32;

        for batch_start in (0..n_candidates).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(n_candidates);
            let batch_n = batch_end - batch_start;

            let output_size = batch_n * words_per_cand;
            let d_output: CudaSlice<u32> = stream.alloc_zeros(output_size)?;
            let ptr_output = dev_ptr(&d_output, stream);

            let total_threads_u64 = batch_n as u64 * n_samples as u64;
            if total_threads_u64 > u32::MAX as u64 {
                return Err(format!(
                    "GPU precompute: batch too large ({} × {} = {} threads, max {})",
                    batch_n, n_samples, total_threads_u64, u32::MAX
                ).into());
            }
            let total_threads = total_threads_u64 as u32;
            let block_size = 256u32;
            let grid_dim = (total_threads + block_size - 1) / block_size;

            let batch_start_i = batch_start as i32;
            let batch_n_i = batch_n as i32;

            unsafe {
                let params: &mut [*mut std::ffi::c_void] = &mut [
                    &ptr_candidates as *const _ as *mut _,
                    &n_cand_total_i as *const _ as *mut _,
                    &batch_start_i as *const _ as *mut _,
                    &batch_n_i as *const _ as *mut _,
                    &ptr_samples as *const _ as *mut _,
                    &n_samples_i as *const _ as *mut _,
                    &ptr_sample_bids as *const _ as *mut _,
                    &ptr_edges as *const _ as *mut _,
                    &n_edges_i as *const _ as *mut _,
                    &ptr_cell_offsets as *const _ as *mut _,
                    &ptr_grid_edges as *const _ as *mut _,
                    &grid_nx_i as *const _ as *mut _,
                    &grid_ny_i as *const _ as *mut _,
                    &origin_x as *const _ as *mut _,
                    &origin_y as *const _ as *mut _,
                    &cell_size_v as *const _ as *mut _,
                    &ptr_bld_verts as *const _ as *mut _,
                    &ptr_bld_voff as *const _ as *mut _,
                    &ptr_bld_eoff as *const _ as *mut _,
                    &ptr_bld_aabbs as *const _ as *mut _,
                    &max_range_sq as *const _ as *mut _,
                    &ptr_output as *const _ as *mut _,
                    &words_per_cand_i as *const _ as *mut _,
                ];

                cudarc::driver::result::launch_kernel(
                    self.cu_function,
                    (grid_dim, 1, 1),
                    (block_size, 1, 1),
                    0,
                    stream.cu_stream(),
                    params,
                )?;
                cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
            }

            let output_host = stream.clone_dtoh(&d_output)?;

            for local_ci in 0..batch_n {
                let offset = local_ci * words_per_cand;
                let bits_u32 = &output_host[offset..offset + words_per_cand];
                let entries = convert_to_building_vis(bits_u32, sampled);
                all_entries.push(entries);
            }
        }

        let total_secs = total_start.elapsed().as_secs_f64();
        let total_entries: usize = all_entries.iter().map(|e| e.len()).sum();
        info!(
            "  GPU tile precompute: {:.3}s ({} cands, {} bldgs, {} entries, avg {:.1}/cand)",
            total_secs, n_candidates, n_buildings, total_entries,
            total_entries as f64 / n_candidates.max(1) as f64,
        );

        let sample_counts: Vec<usize> = sampled.iter().map(|sb| sb.samples.len()).collect();
        Ok(VisibilityTable::from_entries(all_entries, sample_counts, spu))
    }
}

impl Drop for GpuVisibilityEngine {
    fn drop(&mut self) {
        unsafe { cudarc::driver::result::module::unload(self.cu_module).ok(); }
    }
}

/// One-shot GPU visibility precompute (initializes CUDA, builds table, cleans up).
///
/// For single-use scenarios (non-tiled path). For the tiled solver, use
/// `GpuVisibilityEngine` to amortize CUDA init across many tiles.
pub fn gpu_build_visibility_table(
    candidates: &[crate::optimizer::Candidate],
    buildings: &[Polygon],
    sampled: &[SampledBuilding],
    max_range: Option<f64>,
    spu: f64,
) -> Result<VisibilityTable, Box<dyn std::error::Error>> {
    let total_start = Instant::now();
    let n_buildings = buildings.len();
    let n_candidates = candidates.len();

    let flat_edges = FlatEdges::from_buildings(buildings);
    let flat_verts = FlatVertices::from_buildings(buildings);
    let flat_samples = FlatSamples::from_sampled(sampled);
    let flat_aabbs = FlatAABBs::from_buildings(buildings);
    let grid = FlatSpatialGrid::from_buildings(buildings, &flat_edges.coords, flat_edges.n_edges);

    let n_samples = flat_samples.n_samples;
    let words_per_cand = (n_samples + 31) / 32;
    let max_range_sq: f64 = max_range.map_or(-1.0, |r| r * r);

    info!(
        "GPU precompute: {} candidates × {} samples ({} buildings, {} edges, grid {}×{})",
        n_candidates, n_samples, n_buildings, flat_edges.n_edges, grid.nx, grid.ny
    );

    // Initialize CUDA context
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    // Load PTX via raw driver API (avoids nvrtc DLL dependency)
    let cu_module = {
        use std::ffi::CString;
        ctx.bind_to_thread()?;
        let ptx_cstr = CString::new(PTX_SRC)?;
        unsafe { cudarc::driver::result::module::load_data(ptx_cstr.as_ptr() as *const _) }?
    };
    let cu_function = {
        use std::ffi::CString;
        let name = CString::new("visibility_kernel")?;
        unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
    };

    // Upload data
    let upload_start = Instant::now();

    let cand_flat: Vec<f64> = candidates.iter()
        .flat_map(|c| [c.position.x, c.position.y]).collect();
    let d_candidates = stream.clone_htod(&cand_flat)?;

    let d_samples = stream.clone_htod(&flat_samples.coords)?;
    let d_sample_bids = stream.clone_htod(
        &flat_samples.building_ids.iter().map(|&b| b as i32).collect::<Vec<_>>()
    )?;

    let d_edges = stream.clone_htod(&flat_edges.coords)?;

    let d_cell_offsets = stream.clone_htod(
        &grid.cell_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;
    let d_grid_edges = stream.clone_htod(
        &grid.edge_indices.iter().map(|&e| e as i32).collect::<Vec<_>>()
    )?;

    let d_bld_verts = stream.clone_htod(&flat_verts.coords)?;
    let d_bld_voff = stream.clone_htod(
        &flat_verts.offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;
    let d_bld_eoff = stream.clone_htod(
        &flat_edges.building_edge_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;
    let d_bld_aabbs = stream.clone_htod(&flat_aabbs.data)?;

    info!("  GPU upload: {:.3}s", upload_start.elapsed().as_secs_f64());

    // Helper to get raw device pointer from CudaSlice
    fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
        use cudarc::driver::DevicePtr;
        let (ptr, _guard) = slice.device_ptr(stream);
        ptr
    }
    #[allow(unused)]
    fn dev_ptr_mut<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
        use cudarc::driver::DevicePtr;
        let (ptr, _guard) = slice.device_ptr(stream);
        ptr
    }

    // Get all device pointers
    let ptr_candidates = dev_ptr(&d_candidates, &stream);
    let ptr_samples = dev_ptr(&d_samples, &stream);
    let ptr_sample_bids = dev_ptr(&d_sample_bids, &stream);
    let ptr_edges = dev_ptr(&d_edges, &stream);
    let ptr_cell_offsets = dev_ptr(&d_cell_offsets, &stream);
    let ptr_grid_edges = dev_ptr(&d_grid_edges, &stream);
    let ptr_bld_verts = dev_ptr(&d_bld_verts, &stream);
    let ptr_bld_voff = dev_ptr(&d_bld_voff, &stream);
    let ptr_bld_eoff = dev_ptr(&d_bld_eoff, &stream);
    let ptr_bld_aabbs = dev_ptr(&d_bld_aabbs, &stream);

    // Adaptive batch size based on output buffer memory.
    // Each candidate needs words_per_cand * 4 bytes of output.
    // Target max ~512 MB per batch output buffer.
    let max_output_bytes = 512 * 1024 * 1024usize;
    let bytes_per_cand = words_per_cand * 4;
    let batch_size = if bytes_per_cand > 0 {
        (max_output_bytes / bytes_per_cand).max(1).min(2000)
    } else {
        2000
    };
    info!("  Batch size: {} (output {:.0} MB/batch, {} words/cand)",
        batch_size, batch_size as f64 * bytes_per_cand as f64 / 1e6, words_per_cand);
    let mut all_entries: Vec<Vec<BuildingVis>> = Vec::with_capacity(n_candidates);
    let kernel_start = Instant::now();

    let n_cand_total_i = n_candidates as i32;
    let n_samples_i = n_samples as i32;
    let n_edges_i = flat_edges.n_edges as i32;
    let grid_nx_i = grid.nx as i32;
    let grid_ny_i = grid.ny as i32;
    let origin_x = grid.origin_x;
    let origin_y = grid.origin_y;
    let cell_size_v = grid.cell_size;
    let words_per_cand_i = words_per_cand as i32;

    for batch_start in (0..n_candidates).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(n_candidates);
        let batch_n = batch_end - batch_start;

        let output_size = batch_n * words_per_cand;
        let d_output: CudaSlice<u32> = stream.alloc_zeros(output_size)?;
        let ptr_output = dev_ptr_mut(&d_output, &stream);

        let total_threads_u64 = batch_n as u64 * n_samples as u64;
        if total_threads_u64 > u32::MAX as u64 {
            // Too many threads for a single launch — skip this dataset
            return Err(format!(
                "GPU precompute: batch too large ({} × {} = {} threads, max {})",
                batch_n, n_samples, total_threads_u64, u32::MAX
            ).into());
        }
        let total_threads = total_threads_u64 as u32;
        let block_size = 256u32;
        let grid_dim = (total_threads + block_size - 1) / block_size;

        let batch_start_i = batch_start as i32;
        let batch_n_i = batch_n as i32;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &ptr_candidates as *const _ as *mut _,
                &n_cand_total_i as *const _ as *mut _,
                &batch_start_i as *const _ as *mut _,
                &batch_n_i as *const _ as *mut _,
                &ptr_samples as *const _ as *mut _,
                &n_samples_i as *const _ as *mut _,
                &ptr_sample_bids as *const _ as *mut _,
                &ptr_edges as *const _ as *mut _,
                &n_edges_i as *const _ as *mut _,
                &ptr_cell_offsets as *const _ as *mut _,
                &ptr_grid_edges as *const _ as *mut _,
                &grid_nx_i as *const _ as *mut _,
                &grid_ny_i as *const _ as *mut _,
                &origin_x as *const _ as *mut _,
                &origin_y as *const _ as *mut _,
                &cell_size_v as *const _ as *mut _,
                &ptr_bld_verts as *const _ as *mut _,
                &ptr_bld_voff as *const _ as *mut _,
                &ptr_bld_eoff as *const _ as *mut _,
                &ptr_bld_aabbs as *const _ as *mut _,
                &max_range_sq as *const _ as *mut _,
                &ptr_output as *const _ as *mut _,
                &words_per_cand_i as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                cu_function,
                (grid_dim, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;
            cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
        }

        let output_host = stream.clone_dtoh(&d_output)?;

        for local_ci in 0..batch_n {
            let offset = local_ci * words_per_cand;
            let bits_u32 = &output_host[offset..offset + words_per_cand];
            let entries = convert_to_building_vis(bits_u32, sampled);
            all_entries.push(entries);
        }
    }

    // Clean up module
    unsafe { cudarc::driver::result::module::unload(cu_module).ok(); }

    let kernel_secs = kernel_start.elapsed().as_secs_f64();
    let total_secs = total_start.elapsed().as_secs_f64();
    let total_entries: usize = all_entries.iter().map(|e| e.len()).sum();
    info!(
        "  GPU kernel: {:.3}s, total: {:.3}s ({} entries, avg {:.1}/cand)",
        kernel_secs, total_secs, total_entries,
        total_entries as f64 / n_candidates.max(1) as f64,
    );

    let sample_counts: Vec<usize> = sampled.iter().map(|sb| sb.samples.len()).collect();
    Ok(VisibilityTable::from_entries(all_entries, sample_counts, spu))
}

fn convert_to_building_vis(bits_u32: &[u32], sampled: &[SampledBuilding]) -> Vec<BuildingVis> {
    let mut result = Vec::new();
    let mut sample_offset = 0;
    for sb in sampled {
        let n = sb.samples.len();
        let n_words_64 = (n + 63) / 64;
        let mut bits64 = vec![0u64; n_words_64];
        let mut any = false;
        for s in 0..n {
            let gs = sample_offset + s;
            let w32 = gs / 32;
            let b32 = gs % 32;
            if w32 < bits_u32.len() && (bits_u32[w32] >> b32) & 1 == 1 {
                bits64[s / 64] |= 1u64 << (s % 64);
                any = true;
            }
        }
        if any {
            result.push(BuildingVis { building_idx: sb.id, bits: bits64 });
        }
        sample_offset += n;
    }
    result
}
