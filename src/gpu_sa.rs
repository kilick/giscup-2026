//! GPU-accelerated SA delta evaluation.
//!
//! Uploads the precomputed visibility table and SA mutable state to GPU memory,
//! then evaluates proposed SA moves (delta computation) and applies accepted
//! moves entirely on the GPU.  This avoids the CPU bottleneck of iterating
//! O(buildings × samples) per SA iteration.
//!
//! The key data structures on GPU:
//! - **Vis table** (CSR format): packed u64 bitsets per (candidate, building) pair
//! - **vis_count**: flat u8 array tracking how many antennas see each sample
//! - **coverage / serviced**: per-building state updated after accepted moves
//!
//! The host only sends (old_cand_idx, new_cand_idx) per iteration and receives
//! a scalar (binary_delta, frac_delta) pair back.

use crate::coverage::SampledBuilding;
use crate::precompute::VisibilityTable;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use cudarc::driver::sys::{CUfunction, CUmodule};
use log::info;
use std::sync::Arc;
use std::time::Instant;

const SA_PTX_SRC: &str = include_str!("../kernels/sa_delta.ptx");

/// GPU-resident SA state for fast delta evaluation.
///
/// Created once at the start of an SA run, used for all iterations.
/// The host drives the SA loop; the GPU evaluates moves and applies updates.
pub struct GpuSaState {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    cu_module: CUmodule,
    fn_delta: CUfunction,
    fn_apply: CUfunction,
    fn_reduce: CUfunction,
    fn_batch_delta: CUfunction,

    // Vis table on GPU (read-only after upload)
    d_vt_offsets: CudaSlice<i32>,
    d_vt_building_ids: CudaSlice<i32>,
    d_vt_bits: CudaSlice<u64>,
    max_words_per_building: i32,

    // SA mutable state on GPU
    d_vis_count: CudaSlice<u8>,
    d_sample_offsets: CudaSlice<i32>,
    d_sample_weights: CudaSlice<f64>,
    d_perimeters: CudaSlice<f64>,
    d_serviced: CudaSlice<i32>,
    d_coverage: CudaSlice<f64>,

    // Scratch buffers for delta computation
    d_binary_delta: CudaSlice<i32>,
    d_frac_delta: CudaSlice<f64>,
    d_reduce_binary: CudaSlice<i32>,
    d_reduce_frac: CudaSlice<f64>,
    // Scratch for apply kernel
    d_score_delta: CudaSlice<i32>,

    // Scratch for batch delta evaluation (up to 256 moves)
    d_batch_old_cands: CudaSlice<i32>,
    d_batch_new_cands: CudaSlice<i32>,
    d_batch_binary_deltas: CudaSlice<i32>,
    d_batch_frac_deltas: CudaSlice<f64>,

    n_buildings: i32,
    #[allow(dead_code)]
    total_samples: usize,
}

unsafe impl Send for GpuSaState {}

// SaDevicePtrs is defined in rt_visibility.rs

/// Result of a GPU SA delta evaluation.
#[derive(Debug, Clone, Copy)]
pub struct SaDeltaResult {
    pub binary_delta: i32,
    pub frac_delta: f64,
}

impl GpuSaState {
    /// Create a new GPU SA state by uploading the vis table and initial SA state.
    ///
    /// `vis_table`: the precomputed visibility table
    /// `sampled`: sampled buildings (for sample weights, counts)
    /// `vis_count`: initial vis_count[building][sample] as nested vecs
    /// `coverage`: initial per-building coverage fractions
    /// `serviced`: initial per-building serviced flags
    /// `tau`: coverage threshold
    pub fn new(
        vis_table: &VisibilityTable,
        sampled: &[SampledBuilding],
        vis_count: &[Vec<u8>],
        coverage: &[f64],
        serviced: &[bool],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let upload_start = Instant::now();

        let n_buildings = sampled.len();
        let n_candidates = vis_table.num_candidates();

        // Initialize CUDA
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();

        // Load PTX module with all three kernel functions
        let cu_module = {
            use std::ffi::CString;
            ctx.bind_to_thread()?;
            let ptx_cstr = CString::new(SA_PTX_SRC)?;
            unsafe { cudarc::driver::result::module::load_data(ptx_cstr.as_ptr() as *const _) }?
        };
        let fn_delta = {
            use std::ffi::CString;
            let name = CString::new("sa_delta_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };
        let fn_apply = {
            use std::ffi::CString;
            let name = CString::new("sa_apply_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };
        let fn_reduce = {
            use std::ffi::CString;
            let name = CString::new("sa_reduce_delta_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };
        let fn_batch_delta = {
            use std::ffi::CString;
            let name = CString::new("sa_batch_delta_kernel")?;
            unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
        };

        // --- Flatten vis_table into CSR format ---
        // Determine max_words_per_building across all entries
        let mut max_words: usize = 0;
        for ci in 0..n_candidates {
            for bv in vis_table.reachable(ci) {
                max_words = max_words.max(bv.bits.len());
            }
        }
        if max_words == 0 {
            max_words = 1; // avoid zero-size allocations
        }

        // Build CSR arrays
        let mut vt_offsets: Vec<i32> = Vec::with_capacity(n_candidates + 1);
        let mut vt_building_ids: Vec<i32> = Vec::new();
        let mut vt_bits: Vec<u64> = Vec::new();
        let mut offset = 0i32;

        for ci in 0..n_candidates {
            vt_offsets.push(offset);
            for bv in vis_table.reachable(ci) {
                vt_building_ids.push(bv.building_idx as i32);
                // Pad bits to max_words
                for w in 0..max_words {
                    if w < bv.bits.len() {
                        vt_bits.push(bv.bits[w]);
                    } else {
                        vt_bits.push(0);
                    }
                }
                offset += 1;
            }
        }
        vt_offsets.push(offset);

        let total_entries = offset as usize;
        let vt_bits_size = total_entries * max_words;

        info!(
            "GPU SA: flattened vis_table: {} candidates, {} entries, max_words={}, bits={:.1} MB",
            n_candidates, total_entries, max_words,
            vt_bits_size as f64 * 8.0 / (1024.0 * 1024.0)
        );

        // --- Flatten SA state ---
        // Build sample_offsets CSR and flat vis_count, sample_weights
        let mut sample_offsets: Vec<i32> = Vec::with_capacity(n_buildings + 1);
        let mut flat_vis_count: Vec<u8> = Vec::new();
        let mut flat_weights: Vec<f64> = Vec::new();
        let mut perimeters: Vec<f64> = Vec::with_capacity(n_buildings);
        let mut serviced_i32: Vec<i32> = Vec::with_capacity(n_buildings);
        let mut s_offset = 0i32;

        for (bid, sb) in sampled.iter().enumerate() {
            sample_offsets.push(s_offset);
            for (si, &(_, weight)) in sb.samples.iter().enumerate() {
                flat_vis_count.push(vis_count[bid][si]);
                flat_weights.push(weight);
            }
            s_offset += sb.samples.len() as i32;
            perimeters.push(sb.perimeter);
            serviced_i32.push(if serviced[bid] { 1 } else { 0 });
        }
        sample_offsets.push(s_offset);
        let total_samples = s_offset as usize;

        // --- Upload everything to GPU ---
        let d_vt_offsets = stream.clone_htod(&vt_offsets)?;
        let d_vt_building_ids = stream.clone_htod(&vt_building_ids)?;
        let d_vt_bits = stream.clone_htod(&vt_bits)?;

        let d_vis_count = stream.clone_htod(&flat_vis_count)?;
        let d_sample_offsets = stream.clone_htod(&sample_offsets)?;
        let d_sample_weights = stream.clone_htod(&flat_weights)?;
        let d_perimeters = stream.clone_htod(&perimeters)?;
        let d_serviced = stream.clone_htod(&serviced_i32)?;
        let d_coverage = stream.clone_htod(coverage)?;

        // Scratch buffers
        let d_binary_delta: CudaSlice<i32> = stream.alloc_zeros(n_buildings)?;
        let d_frac_delta: CudaSlice<f64> = stream.alloc_zeros(n_buildings)?;
        let d_reduce_binary: CudaSlice<i32> = stream.alloc_zeros(1)?;
        let d_reduce_frac: CudaSlice<f64> = stream.alloc_zeros(1)?;
        let d_score_delta: CudaSlice<i32> = stream.alloc_zeros(1)?;

        // Batch delta evaluation buffers (up to 256 moves)
        let max_batch = 256usize;
        let d_batch_old_cands: CudaSlice<i32> = stream.alloc_zeros(max_batch)?;
        let d_batch_new_cands: CudaSlice<i32> = stream.alloc_zeros(max_batch)?;
        let d_batch_binary_deltas: CudaSlice<i32> = stream.alloc_zeros(max_batch)?;
        let d_batch_frac_deltas: CudaSlice<f64> = stream.alloc_zeros(max_batch)?;

        let upload_secs = upload_start.elapsed().as_secs_f64();
        info!(
            "GPU SA state uploaded in {:.3}s ({} buildings, {} samples, {:.1} MB vis_table)",
            upload_secs, n_buildings, total_samples,
            (vt_bits_size * 8 + total_entries * 4 + (n_candidates + 1) * 4) as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            ctx,
            stream,
            cu_module,
            fn_delta,
            fn_apply,
            fn_reduce,
            fn_batch_delta,
            d_vt_offsets,
            d_vt_building_ids,
            d_vt_bits,
            max_words_per_building: max_words as i32,
            d_vis_count,
            d_sample_offsets,
            d_sample_weights,
            d_perimeters,
            d_serviced,
            d_coverage,
            d_binary_delta,
            d_frac_delta,
            d_reduce_binary,
            d_reduce_frac,
            d_score_delta,
            d_batch_old_cands,
            d_batch_new_cands,
            d_batch_binary_deltas,
            d_batch_frac_deltas,
            n_buildings: n_buildings as i32,
            total_samples,
        })
    }

    /// Evaluate the SA delta for swapping old_cand_idx -> new_cand_idx.
    ///
    /// Returns (binary_delta, frac_delta) without modifying GPU state.
    /// This is the hot path — called once per SA iteration.
    pub fn eval_delta(
        &mut self,
        old_cand_idx: usize,
        new_cand_idx: usize,
        tau: f64,
    ) -> Result<SaDeltaResult, Box<dyn std::error::Error>> {
        self.ctx.bind_to_thread()?;
        let stream = &self.stream;
        let n_buildings = self.n_buildings;

        // Get device pointers
        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }

        let ptr_vt_offsets = dev_ptr(&self.d_vt_offsets, stream);
        let ptr_vt_bids = dev_ptr(&self.d_vt_building_ids, stream);
        let ptr_vt_bits = dev_ptr(&self.d_vt_bits, stream);
        let ptr_vis_count = dev_ptr(&self.d_vis_count, stream);
        let ptr_sample_offsets = dev_ptr(&self.d_sample_offsets, stream);
        let ptr_sample_weights = dev_ptr(&self.d_sample_weights, stream);
        let ptr_perimeters = dev_ptr(&self.d_perimeters, stream);
        let ptr_serviced = dev_ptr(&self.d_serviced, stream);
        let ptr_coverage = dev_ptr(&self.d_coverage, stream);
        let ptr_binary_delta = dev_ptr(&self.d_binary_delta, stream);
        let ptr_frac_delta = dev_ptr(&self.d_frac_delta, stream);
        let ptr_reduce_binary = dev_ptr(&self.d_reduce_binary, stream);
        let ptr_reduce_frac = dev_ptr(&self.d_reduce_frac, stream);

        let old_cand_i = old_cand_idx as i32;
        let new_cand_i = new_cand_idx as i32;
        let max_wpb = self.max_words_per_building;

        // Launch delta kernel: one thread per building
        let block_size = 256u32;
        let grid_dim = ((n_buildings as u32) + block_size - 1) / block_size;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &ptr_vt_offsets as *const _ as *mut _,
                &ptr_vt_bids as *const _ as *mut _,
                &ptr_vt_bits as *const _ as *mut _,
                &max_wpb as *const _ as *mut _,
                &ptr_vis_count as *const _ as *mut _,
                &ptr_sample_offsets as *const _ as *mut _,
                &ptr_sample_weights as *const _ as *mut _,
                &ptr_perimeters as *const _ as *mut _,
                &ptr_serviced as *const _ as *mut _,
                &ptr_coverage as *const _ as *mut _,
                &old_cand_i as *const _ as *mut _,
                &new_cand_i as *const _ as *mut _,
                &n_buildings as *const _ as *mut _,
                &tau as *const _ as *mut _,
                &ptr_binary_delta as *const _ as *mut _,
                &ptr_frac_delta as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                self.fn_delta,
                (grid_dim, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;
        }

        // Zero reduction outputs
        stream.memcpy_htod(&[0i32], &mut self.d_reduce_binary)?;
        stream.memcpy_htod(&[0.0f64], &mut self.d_reduce_frac)?;

        // Launch reduction kernel
        let reduce_block = 256u32;
        let reduce_grid = ((n_buildings as u32) + reduce_block - 1) / reduce_block;
        let smem_bytes = (reduce_block as usize) * (std::mem::size_of::<i32>() + std::mem::size_of::<f64>());

        let n_bld_i = n_buildings;
        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &ptr_binary_delta as *const _ as *mut _,
                &ptr_frac_delta as *const _ as *mut _,
                &n_bld_i as *const _ as *mut _,
                &ptr_reduce_binary as *const _ as *mut _,
                &ptr_reduce_frac as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                self.fn_reduce,
                (reduce_grid, 1, 1),
                (reduce_block, 1, 1),
                smem_bytes as u32,
                stream.cu_stream(),
                params,
            )?;

            cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
        }

        // Download scalar results
        let binary_sum = stream.clone_dtoh(&self.d_reduce_binary)?;
        let frac_sum = stream.clone_dtoh(&self.d_reduce_frac)?;

        Ok(SaDeltaResult {
            binary_delta: binary_sum[0],
            frac_delta: frac_sum[0],
        })
    }

    /// Evaluate a batch of candidate moves in parallel on GPU.
    ///
    /// Returns a vec of (binary_delta, frac_delta) for each move.
    /// The caller picks the best move and calls apply_move() for it.
    /// This effectively turns SA into "best of N" per step.
    pub fn eval_delta_batch(
        &mut self,
        moves: &[(usize, usize)], // (old_cand_idx, new_cand_idx) pairs
        tau: f64,
    ) -> Result<Vec<SaDeltaResult>, Box<dyn std::error::Error>> {
        let n_moves = moves.len().min(256);
        if n_moves == 0 {
            return Ok(Vec::new());
        }

        let stream = &self.stream;

        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }

        // Upload move indices
        let old_cands: Vec<i32> = moves[..n_moves].iter().map(|&(o, _)| o as i32).collect();
        let new_cands: Vec<i32> = moves[..n_moves].iter().map(|&(_, n)| n as i32).collect();
        stream.memcpy_htod(&old_cands, &mut self.d_batch_old_cands)?;
        stream.memcpy_htod(&new_cands, &mut self.d_batch_new_cands)?;

        // Launch batch delta kernel: one block per move, 256 threads per block
        let block_size = 256u32;
        let grid_size = n_moves as u32;
        let smem_bytes = (block_size as usize) * (std::mem::size_of::<i32>() + std::mem::size_of::<f64>());

        let ptr_vt_offsets = dev_ptr(&self.d_vt_offsets, stream);
        let ptr_vt_bids = dev_ptr(&self.d_vt_building_ids, stream);
        let ptr_vt_bits = dev_ptr(&self.d_vt_bits, stream);
        let ptr_vis_count = dev_ptr(&self.d_vis_count, stream);
        let ptr_sample_offsets = dev_ptr(&self.d_sample_offsets, stream);
        let ptr_sample_weights = dev_ptr(&self.d_sample_weights, stream);
        let ptr_perimeters = dev_ptr(&self.d_perimeters, stream);
        let ptr_serviced = dev_ptr(&self.d_serviced, stream);
        let ptr_coverage = dev_ptr(&self.d_coverage, stream);
        let ptr_old_cands = dev_ptr(&self.d_batch_old_cands, stream);
        let ptr_new_cands = dev_ptr(&self.d_batch_new_cands, stream);
        let ptr_binary_out = dev_ptr(&self.d_batch_binary_deltas, stream);
        let ptr_frac_out = dev_ptr(&self.d_batch_frac_deltas, stream);

        let n_moves_i32 = n_moves as i32;
        let max_words = self.max_words_per_building;
        let n_bld = self.n_buildings;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &ptr_vt_offsets as *const _ as *mut _,
                &ptr_vt_bids as *const _ as *mut _,
                &ptr_vt_bits as *const _ as *mut _,
                &max_words as *const _ as *mut _,
                &ptr_vis_count as *const _ as *mut _,
                &ptr_sample_offsets as *const _ as *mut _,
                &ptr_sample_weights as *const _ as *mut _,
                &ptr_perimeters as *const _ as *mut _,
                &ptr_serviced as *const _ as *mut _,
                &ptr_coverage as *const _ as *mut _,
                &ptr_old_cands as *const _ as *mut _,
                &ptr_new_cands as *const _ as *mut _,
                &n_moves_i32 as *const _ as *mut _,
                &n_bld as *const _ as *mut _,
                &tau as *const _ as *mut _,
                &ptr_binary_out as *const _ as *mut _,
                &ptr_frac_out as *const _ as *mut _,
            ];
            cudarc::driver::result::launch_kernel(
                self.fn_batch_delta,
                (grid_size, 1, 1),
                (block_size, 1, 1),
                smem_bytes as u32,
                stream.cu_stream(),
                params,
            )?;
        }

        stream.synchronize()?;

        // Download results (full buffer, only first n_moves are valid)
        let binary_results = stream.clone_dtoh(&self.d_batch_binary_deltas)?;
        let frac_results = stream.clone_dtoh(&self.d_batch_frac_deltas)?;

        Ok((0..n_moves)
            .map(|i| SaDeltaResult {
                binary_delta: binary_results[i],
                frac_delta: frac_results[i],
            })
            .collect())
    }

    /// Apply an accepted move: update vis_count, coverage, serviced on GPU.
    ///
    /// Returns the score delta (sum of serviced changes).
    pub fn apply_move(
        &mut self,
        old_cand_idx: usize,
        new_cand_idx: usize,
        tau: f64,
    ) -> Result<i32, Box<dyn std::error::Error>> {
        self.ctx.bind_to_thread()?;
        let stream = &self.stream;
        let n_buildings = self.n_buildings;

        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }

        let ptr_vt_offsets = dev_ptr(&self.d_vt_offsets, stream);
        let ptr_vt_bids = dev_ptr(&self.d_vt_building_ids, stream);
        let ptr_vt_bits = dev_ptr(&self.d_vt_bits, stream);
        let ptr_vis_count = dev_ptr(&self.d_vis_count, stream);
        let ptr_sample_offsets = dev_ptr(&self.d_sample_offsets, stream);
        let ptr_sample_weights = dev_ptr(&self.d_sample_weights, stream);
        let ptr_perimeters = dev_ptr(&self.d_perimeters, stream);
        let ptr_serviced = dev_ptr(&self.d_serviced, stream);
        let ptr_coverage = dev_ptr(&self.d_coverage, stream);
        let ptr_score_delta = dev_ptr(&self.d_score_delta, stream);

        let old_cand_i = old_cand_idx as i32;
        let new_cand_i = new_cand_idx as i32;
        let max_wpb = self.max_words_per_building;

        // Zero score_delta
        stream.memcpy_htod(&[0i32], &mut self.d_score_delta)?;

        let block_size = 256u32;
        let grid_dim = ((n_buildings as u32) + block_size - 1) / block_size;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                &ptr_vt_offsets as *const _ as *mut _,
                &ptr_vt_bids as *const _ as *mut _,
                &ptr_vt_bits as *const _ as *mut _,
                &max_wpb as *const _ as *mut _,
                &ptr_vis_count as *const _ as *mut _,
                &ptr_sample_offsets as *const _ as *mut _,
                &ptr_sample_weights as *const _ as *mut _,
                &ptr_perimeters as *const _ as *mut _,
                &ptr_serviced as *const _ as *mut _,
                &ptr_coverage as *const _ as *mut _,
                &old_cand_i as *const _ as *mut _,
                &new_cand_i as *const _ as *mut _,
                &n_buildings as *const _ as *mut _,
                &tau as *const _ as *mut _,
                &ptr_score_delta as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                self.fn_apply,
                (grid_dim, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;

            cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
        }

        let score_delta = stream.clone_dtoh(&self.d_score_delta)?;
        Ok(score_delta[0])
    }

    /// Download current GPU state back to host (for best-solution snapshots, LNS, etc.)
    #[allow(dead_code)]
    ///
    /// Returns (vis_count, coverage, serviced) matching the CPU layout.
    pub fn download_state(
        &self,
        sampled: &[SampledBuilding],
    ) -> Result<(Vec<Vec<u8>>, Vec<f64>, Vec<bool>), Box<dyn std::error::Error>> {
        self.ctx.bind_to_thread()?;
        let stream = &self.stream;

        let flat_vis_count = stream.clone_dtoh(&self.d_vis_count)?;
        let coverage = stream.clone_dtoh(&self.d_coverage)?;
        let serviced_i32 = stream.clone_dtoh(&self.d_serviced)?;

        // Unflatten vis_count
        let mut vis_count: Vec<Vec<u8>> = Vec::with_capacity(sampled.len());
        let mut offset = 0;
        for sb in sampled {
            let n = sb.samples.len();
            vis_count.push(flat_vis_count[offset..offset + n].to_vec());
            offset += n;
        }

        let serviced: Vec<bool> = serviced_i32.iter().map(|&s| s != 0).collect();

        Ok((vis_count, coverage, serviced))
    }

    /// Upload state from host to GPU (for restoring after LNS revert, etc.)
    #[allow(dead_code)]
    pub fn upload_state(
        &mut self,
        vis_count: &[Vec<u8>],
        coverage: &[f64],
        serviced: &[bool],
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.ctx.bind_to_thread()?;
        let stream = &self.stream;

        // Flatten vis_count
        let flat_vis_count: Vec<u8> = vis_count.iter().flat_map(|v| v.iter().copied()).collect();
        let serviced_i32: Vec<i32> = serviced.iter().map(|&s| if s { 1 } else { 0 }).collect();

        stream.memcpy_htod(&flat_vis_count, &mut self.d_vis_count)?;
        stream.memcpy_htod(coverage, &mut self.d_coverage)?;
        stream.memcpy_htod(&serviced_i32, &mut self.d_serviced)?;

        Ok(())
    }

    /// Get a reference to the CUDA stream.
    pub fn stream_ref(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Get GPU device pointers for cross-engine access (e.g., RT fused kernel).
    pub fn get_device_ptrs(&self, stream: &Arc<CudaStream>) -> crate::rt_visibility::SaDevicePtrs {
        fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
            let (ptr, _guard) = slice.device_ptr(stream);
            ptr
        }
        crate::rt_visibility::SaDevicePtrs {
            vt_offsets: dev_ptr(&self.d_vt_offsets, stream),
            vt_building_ids: dev_ptr(&self.d_vt_building_ids, stream),
            vt_bits: dev_ptr(&self.d_vt_bits, stream),
            max_words: self.max_words_per_building,
            vis_count: dev_ptr(&self.d_vis_count, stream),
            sample_offsets: dev_ptr(&self.d_sample_offsets, stream),
            sample_weights: dev_ptr(&self.d_sample_weights, stream),
            perimeters: dev_ptr(&self.d_perimeters, stream),
            serviced: dev_ptr(&self.d_serviced, stream),
            coverage: dev_ptr(&self.d_coverage, stream),
        }
    }
}

impl Drop for GpuSaState {
    fn drop(&mut self) {
        unsafe { cudarc::driver::result::module::unload(self.cu_module).ok(); }
    }
}

// ---------------------------------------------------------------------------
// GPU-accelerated simulated annealing
// ---------------------------------------------------------------------------

use crate::geometry::{Point, Polygon, PolygonEnvelope, EPS};
use crate::optimizer::{Candidate, CandidateGrid, Solution, sa_pick_move};
use rand::prelude::*;
use rstar::RTree;

/// GPU-accelerated simulated annealing with time budget.
///
/// Uses the GPU for the SA delta evaluation (the hot path), keeping CPU state
/// in sync for move selection and best-solution tracking.  Falls back to CPU
/// for infrequent operations (LNS, chain relocation, swap).
///
/// The GPU advantage comes from:
/// 1. **Rejected moves skip `vt.expand()`**: ~70-90% of iterations only need
///    the GPU delta (no CPU expansion of visibility bitsets).
/// 2. **Delta evaluation is parallelized**: O(buildings) threads instead of
///    sequential O(buildings × samples) on CPU.
///
/// For datasets with 1K+ buildings, this can provide 2-5x more iterations/sec.
pub fn simulated_annealing_timed_gpu(
    initial: Solution,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    rtree: &RTree<PolygonEnvelope>,
    deadline: Instant,
    initial_temp: f64,
    vis_table: &VisibilityTable,
    samples_per_unit: f64,
) -> Solution {
    if initial.antennas.is_empty() || candidates.is_empty() {
        return initial;
    }

    let mut rng = rand::thread_rng();
    let n_buildings = buildings.len();

    let sampled: Vec<SampledBuilding> = buildings
        .iter()
        .map(|b| SampledBuilding::from_polygon(b, samples_per_unit))
        .collect();

    let k = initial.antennas.len();

    let find_cand_idx = |pos: &Point| -> usize {
        candidates.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a.position.x - pos.x).powi(2) + (a.position.y - pos.y).powi(2);
                let db = (b.position.x - pos.x).powi(2) + (b.position.y - pos.y).powi(2);
                da.partial_cmp(&db).unwrap()
            })
            .map_or(0, |(i, _)| i)
    };

    let mut antenna_cand_idx: Vec<usize> = initial.antennas.iter()
        .map(|ant| find_cand_idx(ant))
        .collect();

    // Build per-antenna visibility for CPU state (needed for move selection)
    let mut antenna_sees: Vec<Vec<Vec<bool>>> = antenna_cand_idx.iter()
        .map(|&ci| vis_table.expand(ci, n_buildings))
        .collect();

    // Build vis_count from antenna_sees
    let mut vis_count: Vec<Vec<u8>> = sampled
        .iter()
        .map(|sb| vec![0u8; sb.samples.len()])
        .collect();
    for sees in &antenna_sees {
        for (b, b_sees) in sees.iter().enumerate() {
            for (s, &v) in b_sees.iter().enumerate() {
                if v {
                    vis_count[b][s] = vis_count[b][s].saturating_add(1);
                }
            }
        }
    }

    let mut coverage: Vec<f64> = (0..n_buildings)
        .map(|b| {
            let mask: Vec<bool> = vis_count[b].iter().map(|&c| c > 0).collect();
            sampled[b].coverage(&mask)
        })
        .collect();
    let mut serviced: Vec<bool> = coverage.iter().map(|&c| c >= tau).collect();
    let mut score: usize = serviced.iter().filter(|&&s| s).count();

    // Initialize GPU SA state
    let mut gpu_state = match GpuSaState::new(vis_table, &sampled, &vis_count, &coverage, &serviced) {
        Ok(state) => state,
        Err(e) => {
            info!("GPU SA init failed ({}), falling back to CPU SA", e);
            return crate::optimizer::simulated_annealing_timed(
                initial, tau, buildings, candidates, rtree, deadline, initial_temp,
                Some(vis_table), samples_per_unit, None, 0.15, 0,
            );
        }
    };

    let mut current_antennas = initial.antennas.clone();
    let mut best_antennas = current_antennas.clone();
    let mut best_score = score;
    let mut temp = initial_temp;

    let mut antenna_building: Vec<usize> = antenna_cand_idx.iter()
        .map(|&ci| candidates[ci].building_id)
        .collect();

    let mut cands_by_building: Vec<Vec<usize>> = vec![Vec::new(); buildings.len()];
    for (ci, cand) in candidates.iter().enumerate() {
        cands_by_building[cand.building_id].push(ci);
    }

    let levy_scale = {
        let (mut mn_x, mut mn_y) = (f64::MAX, f64::MAX);
        let (mut mx_x, mut mx_y) = (f64::MIN, f64::MIN);
        for c in candidates {
            mn_x = mn_x.min(c.position.x); mn_y = mn_y.min(c.position.y);
            mx_x = mx_x.max(c.position.x); mx_y = mx_y.max(c.position.y);
        }
        ((mx_x - mn_x).powi(2) + (mx_y - mn_y).powi(2)).sqrt() * 0.15
    };

    let mut near_threshold: Vec<usize> = Vec::new();
    let mut gap_building: Option<usize> = None;
    let refresh_interval = 500;
    let cand_grid = CandidateGrid::build(candidates, levy_scale.max(50.0));

    info!("GPU SA starting: score = {}, n_buildings = {}", score, n_buildings);

    let sa_start = Instant::now();
    let mut moves_total: u64 = 0;
    let mut moves_accepted: u64 = 0;
    let mut moves_by_type: [u64; 4] = [0, 0, 0, 0];
    let mut accepted_by_type: [u64; 4] = [0, 0, 0, 0];

    // Redundancy tracking for move selection
    let mut redundancy: Vec<f64> = vec![1.0; k];
    let mut redundancy_cumsum: Vec<f64> = Vec::with_capacity(k);
    let redundancy_interval = 5000usize;

    // Cooling calibration
    let t_min = 0.001;
    let mut cooling_rate = 0.9999_f64;
    let mut calibrated = false;
    let calibration_start = Instant::now();
    let mut iter: u64 = 0;
    let mut gpu_errors: u32 = 0;

    // Tabu list: prevent cycling by excluding recently accepted (antenna, candidate) pairs.
    // Ring buffer of last 200 accepted moves.
    let tabu_size = 200usize;
    let mut tabu_list: Vec<(usize, usize)> = Vec::with_capacity(tabu_size);
    let mut tabu_idx = 0usize;

    loop {
        if iter % 100 == 0 && iter > 0 {
            if Instant::now() >= deadline { break; }
        }

        // Calibrate cooling rate
        if iter == 1000 && !calibrated {
            calibrated = true;
            let elapsed = calibration_start.elapsed().as_secs_f64();
            let remaining = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            if elapsed > 0.0 && remaining > 0.0 {
                let iters_per_sec = 1000.0 / elapsed;
                let estimated_remaining_iters = iters_per_sec * remaining;
                if estimated_remaining_iters > 1.0 {
                    cooling_rate = (t_min / temp).powf(1.0 / estimated_remaining_iters);
                    info!("  GPU SA calibrated: {:.0} iters/sec, ~{:.0} remaining iters, cooling={:.8}",
                        iters_per_sec, estimated_remaining_iters, cooling_rate);
                }
            }
        }

        // Refresh near-threshold and gap building
        if iter % refresh_interval as u64 == 0 {
            near_threshold.clear();
            let mut worst_gap = 0.0f64;
            gap_building = None;
            for b in 0..n_buildings {
                if !serviced[b] && coverage[b] >= (tau - 0.2).max(0.0) {
                    near_threshold.push(b);
                }
                if !serviced[b] {
                    let gap = tau - coverage[b];
                    if gap > worst_gap {
                        worst_gap = gap;
                        gap_building = Some(b);
                    }
                }
            }
        }

        // Refresh redundancy
        if iter % redundancy_interval as u64 == 0 {
            for a in 0..k {
                let mut redundant = 0u32;
                let mut total = 0u32;
                for b in 0..n_buildings {
                    for (s, &sees) in antenna_sees[a][b].iter().enumerate() {
                        if sees {
                            total += 1;
                            if vis_count[b][s] > 1 { redundant += 1; }
                        }
                    }
                }
                redundancy[a] = if total > 0 { (redundant as f64 / total as f64).max(0.01) } else { 1.0 };
            }
            redundancy_cumsum.clear();
            let mut cum = 0.0;
            for &r in &redundancy {
                cum += r;
                redundancy_cumsum.push(cum);
            }
        }

        // ── GPU batch move evaluation: generate N moves, evaluate all on GPU,
        // pick the best. This gives "best of N" quality per step.
        let batch_size = 64usize; // moves per GPU batch (tested 32/64/128/256, 64 optimal)

        // Generate batch_size candidate moves with DIVERSITY enforcement:
        // cycle through different antennas to avoid evaluating the same
        // (antenna, direction) repeatedly. First k moves use each antenna once,
        // remaining moves use redundancy-weighted selection.
        let mut batch_moves: Vec<(usize, usize, usize)> = Vec::with_capacity(batch_size);
        let mut used_pairs: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
        // Shuffle antenna order for the round-robin portion
        let mut ant_order: Vec<usize> = (0..k).collect();
        for i in (1..k).rev() {
            let j = rng.gen_range(0..=i);
            ant_order.swap(i, j);
        }
        for move_i in 0..batch_size {
            let ant = if move_i < k {
                // Round-robin: try each antenna once
                ant_order[move_i]
            } else {
                // Redundancy-weighted for remaining
                let total = *redundancy_cumsum.last().unwrap_or(&1.0);
                let r = rng.gen::<f64>() * total;
                redundancy_cumsum.partition_point(|&c| c < r).min(k - 1)
            };
            let cur = current_antennas[ant];
            let (new_ci, _mt, _sp) = sa_pick_move(
                cur, ant, k, temp, initial_temp,
                candidates, &cands_by_building, &antenna_building,
                &antenna_cand_idx,
                &near_threshold, gap_building, &coverage, &vis_count, &antenna_sees,
                &sampled, tau, levy_scale, &cand_grid, &mut rng,
            );
            let old_ci = antenna_cand_idx[ant];
            let new_pos = candidates[new_ci].position;
            let old_pos = current_antennas[ant];
            // Skip no-op moves, duplicate pairs, and tabu moves
            if (new_pos.x - old_pos.x).abs() > EPS || (new_pos.y - old_pos.y).abs() > EPS {
                let pair = (ant, new_ci);
                if used_pairs.insert(pair) && !tabu_list.contains(&pair) {
                    batch_moves.push((ant, old_ci, new_ci));
                }
            }
        }
        moves_total += batch_size as u64;

        if batch_moves.is_empty() {
            temp *= cooling_rate;
            iter += 1;
            continue;
        }

        // Evaluate all moves on GPU in parallel
        let gpu_pairs: Vec<(usize, usize)> = batch_moves.iter()
            .map(|&(_, old_ci, new_ci)| (old_ci, new_ci))
            .collect();

        let results = match gpu_state.eval_delta_batch(&gpu_pairs, tau) {
            Ok(r) => r,
            Err(e) => {
                gpu_errors += 1;
                if gpu_errors <= 3 {
                    info!("GPU batch delta error ({}), skipping this batch", e);
                }
                temp *= cooling_rate;
                iter += 1;
                continue;
            }
        };

        // Find the best move (highest effective_delta)
        let mut best_idx = 0usize;
        let mut best_eff = f64::NEG_INFINITY;
        for (i, result) in results.iter().enumerate() {
            let eff = result.binary_delta as f64 + result.frac_delta * 0.5;
            if eff > best_eff {
                best_eff = eff;
                best_idx = i;
            }
        }

        let (ant_idx, _old_cand_idx_unused, new_cand_idx) = batch_moves[best_idx];
        let old_cand_idx = antenna_cand_idx[ant_idx];
        let delta = results[best_idx].binary_delta as i64;
        let frac_delta = results[best_idx].frac_delta;
        let new_pos = candidates[new_cand_idx].position;
        let _old_pos = current_antennas[ant_idx];

        // Accept / reject with standard SA criterion on the best move
        let effective_delta = delta as f64 + frac_delta * 0.5;
        let accept = if effective_delta > 0.0 {
            true
        } else {
            let prob = (effective_delta / temp).exp();
            rng.gen::<f64>() < prob
        };

        if accept {
            moves_accepted += 1;

            // Apply on GPU
            if let Err(e) = gpu_state.apply_move(old_cand_idx, new_cand_idx, tau) {
                info!("GPU SA apply error: {}", e);
            }

            // Update CPU state: expand new_sees and update vis_count etc.
            let new_sees = vis_table.expand(new_cand_idx, n_buildings);
            for b in 0..n_buildings {
                if sampled[b].perimeter < EPS { continue; }
                let mut changed = false;
                for s in 0..sampled[b].samples.len() {
                    let o = antenna_sees[ant_idx][b][s];
                    let n = new_sees[b][s];
                    if o != n {
                        if o { vis_count[b][s] -= 1; } else { vis_count[b][s] += 1; }
                        changed = true;
                    }
                }
                if changed {
                    let new_cov = sampled[b].coverage_from_counts(&vis_count[b]);
                    let was = serviced[b];
                    let now = new_cov >= tau;
                    coverage[b] = new_cov;
                    serviced[b] = now;
                    if now && !was { score += 1; }
                    if !now && was { score -= 1; }
                }
            }
            antenna_sees[ant_idx] = new_sees;
            current_antennas[ant_idx] = new_pos;
            antenna_cand_idx[ant_idx] = new_cand_idx;
            antenna_building[ant_idx] = candidates[new_cand_idx].building_id;

            // Record accepted move in tabu list (prevent cycling)
            if tabu_list.len() < tabu_size {
                tabu_list.push((ant_idx, new_cand_idx));
            } else {
                tabu_list[tabu_idx % tabu_size] = (ant_idx, new_cand_idx);
            }
            tabu_idx += 1;

            // No swap in batch mode — the batch picks the single best move

            if score > best_score {
                best_score = score;
                best_antennas = current_antennas.clone();
                info!("  GPU SA iter {}: new best score = {}", iter, best_score);
            }
        }

        temp *= cooling_rate;
        iter += 1;

        if iter % 10000 == 0 {
            let remaining = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            info!(
                "  GPU SA iter {}: current = {}, best = {}, temp = {:.4}, remaining = {:.1}s, accepted = {:.1}%",
                iter, score, best_score, temp, remaining,
                if moves_total > 0 { moves_accepted as f64 * 100.0 / moves_total as f64 } else { 0.0 },
            );
        }
    }

    let elapsed = sa_start.elapsed().as_secs_f64();
    let iters_per_sec = iter as f64 / elapsed.max(0.001);
    info!(
        "GPU SA complete: {} iters in {:.1}s ({:.0} iters/sec), best score = {}, gpu_errors = {}",
        iter, elapsed, iters_per_sec, best_score, gpu_errors
    );
    info!(
        "  Moves: slide={}/{}, targeted={}/{}, global={}/{}, swap={}/{}",
        accepted_by_type[0], moves_by_type[0],
        accepted_by_type[1], moves_by_type[1],
        accepted_by_type[2], moves_by_type[2],
        accepted_by_type[3], moves_by_type[3],
    );

    let serviced_ids: Vec<usize> = (0..n_buildings)
        .filter(|&b| serviced[b])
        .collect();

    Solution {
        antennas: best_antennas,
        serviced_buildings: serviced_ids,
        service_score: best_score,
    }
}
