//! GPU-accelerated visibility precompute using CUDA.
//!
//! Replaces the CPU `VisibilityTable::build()` with a GPU kernel that
//! tests all (candidate, sample) visibility pairs in parallel.
//!
//! Requires the `cuda` cargo feature and an NVIDIA GPU with driver installed.
//! The CUDA kernel is loaded from pre-compiled PTX embedded at compile time.

use crate::coverage::SampledBuilding;
use crate::geometry::Polygon;
use crate::gpu_grid::{FlatAABBs, FlatEdges, FlatSamples, FlatSpatialGrid, FlatVertices};
use crate::precompute::{BuildingVis, VisibilityTable};
use cudarc::driver::*;
use log::info;
use std::sync::Arc;
use std::time::Instant;

/// Pre-compiled PTX kernel (embedded at compile time).
/// If kernels/visibility.ptx doesn't exist, build.rs should have created it.
const PTX_SRC: &str = include_str!("../kernels/visibility.ptx");

/// Build a VisibilityTable using the GPU.
///
/// This is a drop-in replacement for `VisibilityTable::build()`.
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

    // ── Flatten data for GPU upload ──────────────────────────────────────
    let flat_edges = FlatEdges::from_buildings(buildings);
    let flat_verts = FlatVertices::from_buildings(buildings);
    let flat_samples = FlatSamples::from_sampled(sampled);
    let flat_aabbs = FlatAABBs::from_buildings(buildings);
    let grid = FlatSpatialGrid::from_buildings(buildings, &flat_edges.coords, flat_edges.n_edges);

    let n_samples = flat_samples.n_samples;
    let words_per_cand = (n_samples + 31) / 32;
    let max_range_sq = max_range.map_or(-1.0, |r| r * r);

    info!(
        "GPU precompute: {} candidates × {} samples ({} buildings, {} edges, grid {}×{})",
        n_candidates, n_samples, n_buildings, flat_edges.n_edges, grid.nx, grid.ny
    );

    // ── Initialize CUDA ──────────────────────────────────────────────────
    let device = CudaDevice::new(0)?;
    device.load_ptx(PTX_SRC.into(), "visibility", &["visibility_kernel"])?;
    let func = device.get_func("visibility", "visibility_kernel")
        .ok_or("Failed to find visibility_kernel in PTX")?;

    // ── Upload constant data ─────────────────────────────────────────────
    let upload_start = Instant::now();

    // Candidates: [x,y] interleaved
    let cand_flat: Vec<f64> = candidates.iter()
        .flat_map(|c| [c.position.x, c.position.y])
        .collect();
    let d_candidates = device.htod_copy(cand_flat)?;

    // Samples
    let d_samples = device.htod_copy(flat_samples.coords)?;
    let d_sample_bids: CudaSlice<i32> = device.htod_copy(
        flat_samples.building_ids.iter().map(|&b| b as i32).collect::<Vec<_>>()
    )?;

    // Edges
    let d_edges = device.htod_copy(flat_edges.coords)?;

    // Spatial grid
    let d_cell_offsets: CudaSlice<i32> = device.htod_copy(
        grid.cell_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;
    let d_grid_edges: CudaSlice<i32> = device.htod_copy(
        grid.edge_indices.iter().map(|&e| e as i32).collect::<Vec<_>>()
    )?;

    // Building vertices (Phase 2)
    let d_bld_verts = device.htod_copy(flat_verts.coords)?;
    let d_bld_voff: CudaSlice<i32> = device.htod_copy(
        flat_verts.offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;

    // Building edge offsets
    let d_bld_eoff: CudaSlice<i32> = device.htod_copy(
        flat_edges.building_edge_offsets.iter().map(|&o| o as i32).collect::<Vec<_>>()
    )?;

    // Building AABBs
    let d_bld_aabbs = device.htod_copy(flat_aabbs.data)?;

    let upload_secs = upload_start.elapsed().as_secs_f64();
    info!("  GPU upload: {:.3}s", upload_secs);

    // ── Process candidates in batches ────────────────────────────────────
    let batch_size = 2000usize;
    let mut all_entries: Vec<Vec<BuildingVis>> = Vec::with_capacity(n_candidates);

    let kernel_start = Instant::now();

    for batch_start in (0..n_candidates).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(n_candidates);
        let batch_n = batch_end - batch_start;

        // Allocate zeroed output buffer
        let output_size = batch_n * words_per_cand;
        let d_output: CudaSlice<u32> = device.alloc_zeros(output_size)?;

        // Launch kernel
        let total_threads = (batch_n * n_samples) as u32;
        let block_size = 256u32;
        let grid_size = (total_threads + block_size - 1) / block_size;

        let config = LaunchConfig {
            grid_dim: (grid_size, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            func.clone().launch(config, (
                &d_candidates,
                n_candidates as i32,      // n_cand_total
                batch_start as i32,        // cand_offset
                batch_n as i32,            // n_cand_batch
                &d_samples,
                n_samples as i32,
                &d_sample_bids,
                &d_edges,
                flat_edges.n_edges as i32,
                &d_cell_offsets,
                &d_grid_edges,
                grid.nx as i32,
                grid.ny as i32,
                grid.origin_x,
                grid.origin_y,
                grid.cell_size,
                &d_bld_verts,
                &d_bld_voff,
                &d_bld_eoff,
                &d_bld_aabbs,
                max_range_sq,
                &d_output,
                words_per_cand as i32,
            ))?;
        }

        // Download results
        let output_host = device.dtoh_sync_copy(&d_output)?;

        // Convert u32 bitset → Vec<BuildingVis> per candidate
        for local_ci in 0..batch_n {
            let offset = local_ci * words_per_cand;
            let bits_u32 = &output_host[offset..offset + words_per_cand];
            let entries = convert_to_building_vis(bits_u32, sampled, n_samples);
            all_entries.push(entries);
        }
    }

    let kernel_secs = kernel_start.elapsed().as_secs_f64();
    let total_secs = total_start.elapsed().as_secs_f64();

    // Count total entries
    let total_entries: usize = all_entries.iter().map(|e| e.len()).sum();
    let avg_per_cand = total_entries as f64 / n_candidates.max(1) as f64;
    info!(
        "  GPU kernel: {:.3}s, total: {:.3}s ({} entries, avg {:.1}/cand)",
        kernel_secs, total_secs, total_entries, avg_per_cand,
    );

    // ── Build VisibilityTable ────────────────────────────────────────────
    let sample_counts: Vec<usize> = sampled.iter().map(|sb| sb.samples.len()).collect();
    Ok(VisibilityTable::from_entries(all_entries, sample_counts, spu))
}

/// Convert a flat u32 bitset (one per candidate) into Vec<BuildingVis>.
fn convert_to_building_vis(
    bits_u32: &[u32],
    sampled: &[SampledBuilding],
    _n_samples: usize,
) -> Vec<BuildingVis> {
    let mut result = Vec::new();
    let mut sample_offset = 0;

    for sb in sampled {
        let n = sb.samples.len();
        let n_words_64 = (n + 63) / 64;
        let mut bits64 = vec![0u64; n_words_64];
        let mut visible_weight = 0.0f64;

        for s in 0..n {
            let global_s = sample_offset + s;
            let word32 = global_s / 32;
            let bit32 = global_s % 32;
            if word32 < bits_u32.len() && (bits_u32[word32] >> bit32) & 1 == 1 {
                bits64[s / 64] |= 1u64 << (s % 64);
                visible_weight += sb.samples[s].1; // perimeter weight
            }
        }

        if visible_weight > 0.0 {
            result.push(BuildingVis {
                building_idx: sb.id,
                bits: bits64,
                visible_weight,
            });
        }
        sample_offset += n;
    }
    result
}
