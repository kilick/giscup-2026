//! GPU-accelerated greedy placement using CUDA driver API.
//!
//! Launches `greedy_eval_kernel` to evaluate all candidates in parallel on the
//! GPU, then picks the best on CPU, then launches `coverage_update_kernel` to
//! update visible_count on the GPU.  Repeats for k rounds.
//!
//! This avoids the expensive O(candidates * buildings * samples) per-round CPU
//! work and lets us scale to 100K+ candidate datasets without stalling.

use crate::coverage::SampledBuilding;
use crate::geometry::Polygon;
use crate::gpu_grid::{FlatAABBs, FlatEdges, FlatSpatialGrid, FlatVertices, FlatSamples};
use crate::optimizer::{Candidate, Solution};
use cudarc::driver::{CudaContext, CudaSlice};
use log::info;
use std::sync::Arc;
use std::time::Instant;

const PTX_SRC: &str = include_str!("../kernels/greedy_eval.ptx");

/// GPU-accelerated greedy placement.
///
/// Mirrors `greedy_placement_with_snapshots_spu` but evaluates all candidates
/// on the GPU each round instead of using a lazy-eval heap on CPU.
pub fn gpu_greedy_placement(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    sampled: &[SampledBuilding],
    snapshot_ks: &[usize],
    max_range: Option<f64>,
    deadline: Option<Instant>,
) -> Vec<Solution> {
    match gpu_greedy_inner(k, tau, buildings, candidates, sampled, snapshot_ks, max_range, deadline) {
        Ok(solutions) => solutions,
        Err(e) => {
            log::error!("GPU greedy failed: {}. Returning empty solutions.", e);
            // Return empty solutions for each snapshot_k + final k
            let mut solutions = Vec::new();
            for _ in snapshot_ks.iter().chain(std::iter::once(&k)) {
                solutions.push(Solution {
                    antennas: Vec::new(),
                    serviced_buildings: Vec::new(),
                    service_score: 0,
                });
            }
            solutions
        }
    }
}

fn gpu_greedy_inner(
    k: usize,
    tau: f64,
    buildings: &[Polygon],
    candidates: &[Candidate],
    sampled: &[SampledBuilding],
    snapshot_ks: &[usize],
    max_range: Option<f64>,
    deadline: Option<Instant>,
) -> Result<Vec<Solution>, Box<dyn std::error::Error>> {
    let total_start = Instant::now();
    let n_buildings = buildings.len();
    let n_candidates = candidates.len();

    // ── Flatten geometry for GPU ────────────────────────────────────────────
    let flat_edges = FlatEdges::from_buildings(buildings);
    let flat_verts = FlatVertices::from_buildings(buildings);
    let flat_samples = FlatSamples::from_sampled(sampled);
    let flat_aabbs = FlatAABBs::from_buildings(buildings);
    let grid = FlatSpatialGrid::from_buildings(buildings, &flat_edges.coords, flat_edges.n_edges);

    let n_samples = flat_samples.n_samples;
    let max_range_sq: f64 = max_range.map_or(-1.0, |r| r * r);

    // Build sample_offsets CSR: sample_offsets[bid] = index of first sample for building bid
    let mut sample_offsets: Vec<i32> = Vec::with_capacity(n_buildings + 1);
    let mut offset = 0i32;
    for sb in sampled {
        sample_offsets.push(offset);
        offset += sb.samples.len() as i32;
    }
    sample_offsets.push(offset);

    // Building perimeters
    let building_perimeters: Vec<f64> = sampled.iter().map(|sb| sb.perimeter).collect();

    info!(
        "GPU greedy: {} candidates × {} samples ({} buildings, {} edges, grid {}×{}), k={}",
        n_candidates, n_samples, n_buildings, flat_edges.n_edges, grid.nx, grid.ny, k
    );

    // ── Initialize CUDA ────────────────────────────────────────────────────
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    let cu_module = {
        use std::ffi::CString;
        ctx.bind_to_thread()?;
        let ptx_cstr = CString::new(PTX_SRC)?;
        unsafe { cudarc::driver::result::module::load_data(ptx_cstr.as_ptr() as *const _) }?
    };
    let greedy_eval_fn = {
        use std::ffi::CString;
        let name = CString::new("greedy_eval_kernel")?;
        unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
    };
    let coverage_update_fn = {
        use std::ffi::CString;
        let name = CString::new("coverage_update_kernel")?;
        unsafe { cudarc::driver::result::module::get_function(cu_module, name) }?
    };

    // ── Upload static data ─────────────────────────────────────────────────
    let upload_start = Instant::now();

    // Candidates: interleaved [x, y]
    let cand_flat: Vec<f64> = candidates.iter()
        .flat_map(|c| [c.position.x, c.position.y]).collect();
    let d_candidates = stream.clone_htod(&cand_flat)?;

    // Samples: interleaved [x, y]
    let d_samples = stream.clone_htod(&flat_samples.coords)?;

    // Sample building IDs
    let d_sample_bids = stream.clone_htod(
        &flat_samples.building_ids.iter().map(|&b| b as i32).collect::<Vec<_>>()
    )?;

    // Sample weights
    let d_sample_weights = stream.clone_htod(&flat_samples.weights)?;

    // Building perimeters
    let d_building_perimeters = stream.clone_htod(&building_perimeters)?;

    // Sample offsets CSR
    let d_sample_offsets = stream.clone_htod(&sample_offsets)?;

    // Edges
    let d_edges = stream.clone_htod(&flat_edges.coords)?;

    // Spatial grid
    let d_cell_offsets = stream.clone_htod(
        &grid.cell_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;
    let d_grid_edges = stream.clone_htod(
        &grid.edge_indices.iter().map(|&e| e as i32).collect::<Vec<_>>()
    )?;

    // Building vertices + offsets
    let d_bld_verts = stream.clone_htod(&flat_verts.coords)?;
    let d_bld_voff = stream.clone_htod(
        &flat_verts.offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;

    // Building edge offsets
    let d_bld_eoff = stream.clone_htod(
        &flat_edges.building_edge_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;

    // Building AABBs
    let d_bld_aabbs = stream.clone_htod(&flat_aabbs.data)?;

    // ── Upload mutable state ───────────────────────────────────────────────
    // visible_count: u8 per sample, initially 0
    let d_visible_count: CudaSlice<u8> = stream.alloc_zeros(n_samples)?;

    // serviced: i32 per building, initially 0
    let mut d_serviced: CudaSlice<i32> = stream.alloc_zeros(n_buildings)?;

    // building_coverage: f64 per building, initially 0
    let mut d_building_coverage: CudaSlice<f64> = stream.alloc_zeros(n_buildings)?;

    // Output buffers for greedy_eval_kernel
    let d_out_binary_gain: CudaSlice<i32> = stream.alloc_zeros(n_candidates)?;
    let d_out_frac_gain: CudaSlice<f64> = stream.alloc_zeros(n_candidates)?;

    info!("  GPU upload: {:.3}s", upload_start.elapsed().as_secs_f64());

    // ── Helper to get raw device pointer ────────────────────────────────────
    fn dev_ptr<T>(slice: &CudaSlice<T>, stream: &Arc<cudarc::driver::CudaStream>) -> cudarc::driver::sys::CUdeviceptr {
        use cudarc::driver::DevicePtr;
        let (ptr, _guard) = slice.device_ptr(stream);
        ptr
    }

    // Cache all device pointers
    let ptr_candidates = dev_ptr(&d_candidates, &stream);
    let ptr_samples = dev_ptr(&d_samples, &stream);
    let ptr_sample_bids = dev_ptr(&d_sample_bids, &stream);
    let ptr_sample_weights = dev_ptr(&d_sample_weights, &stream);
    let ptr_visible_count = dev_ptr(&d_visible_count, &stream);
    let ptr_serviced = dev_ptr(&d_serviced, &stream);
    let ptr_building_perimeters = dev_ptr(&d_building_perimeters, &stream);
    let ptr_building_coverage = dev_ptr(&d_building_coverage, &stream);
    let ptr_sample_offsets = dev_ptr(&d_sample_offsets, &stream);
    let ptr_edges = dev_ptr(&d_edges, &stream);
    let ptr_cell_offsets = dev_ptr(&d_cell_offsets, &stream);
    let ptr_grid_edges = dev_ptr(&d_grid_edges, &stream);
    let ptr_bld_verts = dev_ptr(&d_bld_verts, &stream);
    let ptr_bld_voff = dev_ptr(&d_bld_voff, &stream);
    let ptr_bld_eoff = dev_ptr(&d_bld_eoff, &stream);
    let ptr_bld_aabbs = dev_ptr(&d_bld_aabbs, &stream);
    let ptr_out_binary_gain = dev_ptr(&d_out_binary_gain, &stream);
    let ptr_out_frac_gain = dev_ptr(&d_out_frac_gain, &stream);

    // Scalar constants for kernel params
    let n_candidates_i = n_candidates as i32;
    let n_samples_i = n_samples as i32;
    let n_buildings_i = n_buildings as i32;
    let grid_nx_i = grid.nx as i32;
    let grid_ny_i = grid.ny as i32;
    let origin_x = grid.origin_x;
    let origin_y = grid.origin_y;
    let cell_size = grid.cell_size;

    // ── Greedy loop ────────────────────────────────────────────────────────
    let mut placed_antennas: Vec<crate::geometry::Point> = Vec::with_capacity(k);
    let mut solutions: Vec<Solution> = Vec::new();
    let mut snap_iter = snapshot_ks.iter().peekable();

    // CPU-side state for serviced tracking
    let mut cpu_serviced = vec![false; n_buildings];
    let mut cpu_coverage = vec![0.0f64; n_buildings];
    let mut service_score = 0usize;

    let block_size = 256u32;

    for round in 0..k {
        // Deadline check
        if let Some(dl) = deadline {
            if Instant::now() >= dl {
                info!("  GPU greedy: deadline reached at round {}/{}, returning partial", round, k);
                while snap_iter.peek().is_some() {
                    snap_iter.next();
                    solutions.push(Solution {
                        antennas: placed_antennas.clone(),
                        serviced_buildings: serviced_ids(&cpu_serviced),
                        service_score,
                    });
                }
                break;
            }
        }

        let round_start = Instant::now();

        // ── Launch greedy_eval_kernel ───────────────────────────────────────
        let eval_grid = (n_candidates as u32 + block_size - 1) / block_size;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                // candidates: f64[2*n_candidates]
                &ptr_candidates as *const _ as *mut _,
                // n_candidates: i32
                &n_candidates_i as *const _ as *mut _,
                // samples: f64[2*n_samples]
                &ptr_samples as *const _ as *mut _,
                // n_samples: i32
                &n_samples_i as *const _ as *mut _,
                // sample_building_id: i32[n_samples]
                &ptr_sample_bids as *const _ as *mut _,
                // sample_weights: f64[n_samples]
                &ptr_sample_weights as *const _ as *mut _,
                // visible_count: u8[n_samples]
                &ptr_visible_count as *const _ as *mut _,
                // serviced: i32[n_buildings]
                &ptr_serviced as *const _ as *mut _,
                // building_perimeters: f64[n_buildings]
                &ptr_building_perimeters as *const _ as *mut _,
                // building_coverage: f64[n_buildings]
                &ptr_building_coverage as *const _ as *mut _,
                // n_buildings: i32
                &n_buildings_i as *const _ as *mut _,
                // tau: f64
                &tau as *const _ as *mut _,
                // sample_offsets: i32[n_buildings+1]
                &ptr_sample_offsets as *const _ as *mut _,
                // edges: f64[4*n_edges]
                &ptr_edges as *const _ as *mut _,
                // cell_offsets: i32[nx*ny+1]
                &ptr_cell_offsets as *const _ as *mut _,
                // grid_edge_indices: i32[total_grid_entries]
                &ptr_grid_edges as *const _ as *mut _,
                // grid_nx: i32
                &grid_nx_i as *const _ as *mut _,
                // grid_ny: i32
                &grid_ny_i as *const _ as *mut _,
                // grid_origin_x: f64
                &origin_x as *const _ as *mut _,
                // grid_origin_y: f64
                &origin_y as *const _ as *mut _,
                // grid_cell_size: f64
                &cell_size as *const _ as *mut _,
                // bld_vertices: f64[2*total_verts]
                &ptr_bld_verts as *const _ as *mut _,
                // bld_vertex_offsets: i32[n_buildings+1]
                &ptr_bld_voff as *const _ as *mut _,
                // bld_edge_offsets: i32[n_buildings+1]
                &ptr_bld_eoff as *const _ as *mut _,
                // bld_aabbs: f64[4*n_buildings]
                &ptr_bld_aabbs as *const _ as *mut _,
                // max_range_sq: f64
                &max_range_sq as *const _ as *mut _,
                // out_binary_gain: i32[n_candidates]
                &ptr_out_binary_gain as *const _ as *mut _,
                // out_frac_gain: f64[n_candidates]
                &ptr_out_frac_gain as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                greedy_eval_fn,
                (eval_grid, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;
            cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
        }

        // ── Download gains to CPU ──────────────────────────────────────────
        let binary_gains: Vec<i32> = stream.clone_dtoh(&d_out_binary_gain)?;
        let frac_gains: Vec<f64> = stream.clone_dtoh(&d_out_frac_gain)?;

        // ── Pick best candidate ────────────────────────────────────────────
        let mut best_idx = 0usize;
        let mut best_bg = binary_gains[0];
        let mut best_fg = frac_gains[0];
        for ci in 1..n_candidates {
            let bg = binary_gains[ci];
            let fg = frac_gains[ci];
            if (bg, ordered_float::OrderedFloat(fg)) > (best_bg, ordered_float::OrderedFloat(best_fg)) {
                best_idx = ci;
                best_bg = bg;
                best_fg = fg;
            }
        }

        let best_candidate = candidates[best_idx];
        placed_antennas.push(best_candidate.position);

        info!(
            "  GPU greedy round {}/{}: placed at {} (bld {}), binary_gain={}, frac_gain={:.4} ({:.3}s)",
            round + 1, k,
            best_candidate.position,
            best_candidate.building_id,
            best_bg, best_fg,
            round_start.elapsed().as_secs_f64(),
        );

        // ── Launch coverage_update_kernel ──────────────────────────────────
        let cx = best_candidate.position.x;
        let cy = best_candidate.position.y;
        let update_grid = (n_samples as u32 + block_size - 1) / block_size;

        unsafe {
            let params: &mut [*mut std::ffi::c_void] = &mut [
                // cx: f64
                &cx as *const _ as *mut _,
                // cy: f64
                &cy as *const _ as *mut _,
                // samples: f64[2*n_samples]
                &ptr_samples as *const _ as *mut _,
                // n_samples: i32
                &n_samples_i as *const _ as *mut _,
                // sample_building_id: i32[n_samples]
                &ptr_sample_bids as *const _ as *mut _,
                // visible_count: u8[n_samples] (mutable)
                &ptr_visible_count as *const _ as *mut _,
                // sample_offsets: i32[n_buildings+1]
                &ptr_sample_offsets as *const _ as *mut _,
                // n_buildings: i32
                &n_buildings_i as *const _ as *mut _,
                // edges: f64[4*n_edges]
                &ptr_edges as *const _ as *mut _,
                // cell_offsets: i32[nx*ny+1]
                &ptr_cell_offsets as *const _ as *mut _,
                // grid_edge_indices: i32[total_grid_entries]
                &ptr_grid_edges as *const _ as *mut _,
                // grid_nx: i32
                &grid_nx_i as *const _ as *mut _,
                // grid_ny: i32
                &grid_ny_i as *const _ as *mut _,
                // grid_origin_x: f64
                &origin_x as *const _ as *mut _,
                // grid_origin_y: f64
                &origin_y as *const _ as *mut _,
                // grid_cell_size: f64
                &cell_size as *const _ as *mut _,
                // bld_vertices: f64[2*total_verts]
                &ptr_bld_verts as *const _ as *mut _,
                // bld_vertex_offsets: i32[n_buildings+1]
                &ptr_bld_voff as *const _ as *mut _,
                // bld_edge_offsets: i32[n_buildings+1]
                &ptr_bld_eoff as *const _ as *mut _,
                // bld_aabbs: f64[4*n_buildings]
                &ptr_bld_aabbs as *const _ as *mut _,
                // max_range_sq: f64
                &max_range_sq as *const _ as *mut _,
            ];

            cudarc::driver::result::launch_kernel(
                coverage_update_fn,
                (update_grid, 1, 1),
                (block_size, 1, 1),
                0,
                stream.cu_stream(),
                params,
            )?;
            cudarc::driver::result::stream::synchronize(stream.cu_stream())?;
        }

        // ── Update CPU-side serviced/coverage from GPU visible_count ───────
        // We need to recompute serviced after the update.  Download visible_count
        // and recompute coverage per building on CPU.
        let visible_count_host: Vec<u8> = stream.clone_dtoh(&d_visible_count)?;
        recompute_coverage(
            &visible_count_host,
            sampled,
            &sample_offsets,
            tau,
            &mut cpu_coverage,
            &mut cpu_serviced,
        );
        service_score = cpu_serviced.iter().filter(|&&s| s).count();

        // Update GPU-side serviced and building_coverage arrays for next round's eval kernel
        let serviced_i32: Vec<i32> = cpu_serviced.iter().map(|&s| if s { 1 } else { 0 }).collect();
        stream.memcpy_htod(&serviced_i32, &mut d_serviced)?;
        stream.memcpy_htod(&cpu_coverage, &mut d_building_coverage)?;

        info!(
            "  Service score after round {}: {}/{}",
            round + 1, service_score, n_buildings
        );

        // Capture snapshot if this round matches a requested k
        let antennas_placed = round + 1;
        while snap_iter.peek() == Some(&&antennas_placed) {
            snap_iter.next();
            solutions.push(Solution {
                antennas: placed_antennas.clone(),
                serviced_buildings: serviced_ids(&cpu_serviced),
                service_score,
            });
        }

        // Early stopping: no gain
        if best_bg == 0 && best_fg < 1e-9 {
            info!("  No further gain possible, stopping early at {} antennas", antennas_placed);
            while snap_iter.peek().is_some() {
                snap_iter.next();
                solutions.push(Solution {
                    antennas: placed_antennas.clone(),
                    serviced_buildings: serviced_ids(&cpu_serviced),
                    service_score,
                });
            }
            break;
        }
    }

    // Clean up CUDA module
    unsafe { cudarc::driver::result::module::unload(cu_module).ok(); }

    info!(
        "GPU greedy complete: service score = {}/{}, total time = {:.3}s",
        service_score, n_buildings,
        total_start.elapsed().as_secs_f64()
    );

    // Final solution (for k_max)
    solutions.push(Solution {
        antennas: placed_antennas,
        serviced_buildings: serviced_ids(&cpu_serviced),
        service_score,
    });

    Ok(solutions)
}

/// Recompute per-building coverage and serviced status from the visible_count array.
fn recompute_coverage(
    visible_count: &[u8],
    sampled: &[SampledBuilding],
    sample_offsets: &[i32],
    tau: f64,
    coverage: &mut [f64],
    serviced: &mut [bool],
) {
    for (bid, sb) in sampled.iter().enumerate() {
        if serviced[bid] {
            continue; // already serviced, skip
        }
        let start = sample_offsets[bid] as usize;
        let end = sample_offsets[bid + 1] as usize;
        if sb.perimeter < 1e-9 {
            coverage[bid] = 0.0;
            continue;
        }
        let mut vis_weight = 0.0f64;
        for si in start..end {
            if visible_count[si] > 0 {
                vis_weight += sb.samples[si - start].1; // weight
            }
        }
        let cov = (vis_weight / sb.perimeter).min(1.0);
        coverage[bid] = cov;
        if cov >= tau {
            serviced[bid] = true;
        }
    }
}

/// Extract IDs of serviced buildings.
fn serviced_ids(serviced: &[bool]) -> Vec<usize> {
    serviced.iter()
        .enumerate()
        .filter(|(_, &s)| s)
        .map(|(i, _)| i)
        .collect()
}
