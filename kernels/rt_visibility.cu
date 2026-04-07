/**
 * On-the-fly visibility kernel for SA with continuous positions.
 *
 * Instead of precomputing a vis_table for fixed candidate positions,
 * this kernel evaluates visibility for an arbitrary antenna position
 * against a set of building samples in real-time.
 *
 * One thread per sample point. Tests whether the sight line from
 * the antenna to the sample is blocked by any building interior.
 *
 * Usage: SA generates a move to position (ax, ay), kernel evaluates
 * visibility for all samples of affected buildings in parallel.
 * Returns a packed u32 bitset (1 = visible, 0 = blocked).
 */

#define EPS 1e-9
#define COLLINEAR_EPS 1e-6

// ─── Helpers (same as visibility.cu) ──────────────────────────────────────

__device__ bool segment_crosses_interior(
    double px, double py, double qx, double qy,
    double ax, double ay, double bx, double by)
{
    double rx = qx - px, ry = qy - py;
    double sx = bx - ax, sy = by - ay;
    double denom = rx * sy - ry * sx;
    if (fabs(denom) < EPS) return false;
    double dpx = ax - px, dpy = ay - py;
    double t = (dpx * sy - dpy * sx) / denom;
    double u = (dpx * ry - dpy * rx) / denom;
    return (t > EPS && t < 1.0 - EPS && u > EPS && u < 1.0 - EPS);
}

__device__ bool point_in_polygon(
    double px, double py,
    const double* __restrict__ verts, int n_verts)
{
    bool inside = false;
    int j = n_verts - 1;
    for (int i = 0; i < n_verts; i++) {
        double xi = verts[2*i], yi = verts[2*i+1];
        double xj = verts[2*j], yj = verts[2*j+1];
        if (((yi > py) != (yj > py)) &&
            (px < (xj - xi) * (py - yi) / (yj - yi) + xi))
            inside = !inside;
        j = i;
    }
    return inside;
}

__device__ double aabb_dist_sq(
    double px, double py,
    double min_x, double min_y, double max_x, double max_y)
{
    double dx = (px < min_x) ? (min_x - px) : ((px > max_x) ? (px - max_x) : 0.0);
    double dy = (py < min_y) ? (min_y - py) : ((py > max_y) ? (py - max_y) : 0.0);
    return dx * dx + dy * dy;
}

// ─── Main kernel: evaluate visibility from one antenna to many samples ─────
//
// Grid:  (n_samples + 255) / 256 blocks
// Block: 256 threads
// Each thread tests one sample point.

extern "C" __global__ void rt_visibility_kernel(
    // Antenna position
    double ant_x, double ant_y,
    int ant_building_id,     // which building the antenna is on (-1 if unknown)

    // Sample points to test
    const double* __restrict__ sample_coords,     // [2 * n_samples] interleaved x,y
    const int* __restrict__ sample_building_ids,   // [n_samples] which building each sample is on
    int n_samples,

    // Building geometry (flat spatial grid for edge lookup)
    const double* __restrict__ edge_coords,        // [4 * n_edges] x0,y0,x1,y1
    const int* __restrict__ edge_building_ids,     // [n_edges]
    const int* __restrict__ grid_offsets,           // [nx*ny + 1] CSR
    const int* __restrict__ grid_edge_indices,      // flat edge indices per cell
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y,
    double grid_cell_size,

    // Building vertices for Phase 2 (point-in-polygon)
    const double* __restrict__ bld_vertices,       // [2 * total_verts] interleaved
    const int* __restrict__ bld_vertex_offsets,     // [n_buildings + 1] CSR
    const double* __restrict__ bld_aabbs,          // [4 * n_buildings] min_x,min_y,max_x,max_y

    // Building edge ranges for collinearity guard
    const int* __restrict__ bld_edge_offsets,       // [n_buildings + 1]
    int n_buildings,

    // Output: packed visibility bits
    // output[word] bit (si % 32) = 1 if sample si is visible
    unsigned int* __restrict__ output,  // [words_per_query] where words = (n_samples + 31) / 32

    // Optional: range limit (skip samples beyond this distance)
    double max_range_sq  // 0 = no limit
)
{
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_samples) return;

    double sx = sample_coords[2 * si];
    double sy = sample_coords[2 * si + 1];
    int sample_bid = sample_building_ids[si];

    // Range check
    if (max_range_sq > 0.0) {
        double dx = ant_x - sx, dy = ant_y - sy;
        if (dx*dx + dy*dy > max_range_sq) return;  // bit stays 0 = not visible
    }

    // Sight line AABB
    double sl_min_x = fmin(ant_x, sx);
    double sl_min_y = fmin(ant_y, sy);
    double sl_max_x = fmax(ant_x, sx);
    double sl_max_y = fmax(ant_y, sy);

    // Grid cell range for sight line AABB
    int cx0 = max(0, (int)((sl_min_x - grid_origin_x) / grid_cell_size));
    int cy0 = max(0, (int)((sl_min_y - grid_origin_y) / grid_cell_size));
    int cx1 = min(grid_nx - 1, (int)((sl_max_x - grid_origin_x) / grid_cell_size));
    int cy1 = min(grid_ny - 1, (int)((sl_max_y - grid_origin_y) / grid_cell_size));

    // Phase 1: edge crossing test
    bool blocked = false;
    for (int cy = cy0; cy <= cy1 && !blocked; cy++) {
        for (int cx = cx0; cx <= cx1 && !blocked; cx++) {
            int cell = cy * grid_nx + cx;
            int e_start = grid_offsets[cell];
            int e_end = grid_offsets[cell + 1];
            for (int ei = e_start; ei < e_end; ei++) {
                int edge_idx = grid_edge_indices[ei];
                double ax = edge_coords[4*edge_idx];
                double ay = edge_coords[4*edge_idx+1];
                double bx = edge_coords[4*edge_idx+2];
                double by = edge_coords[4*edge_idx+3];
                if (segment_crosses_interior(ant_x, ant_y, sx, sy, ax, ay, bx, by)) {
                    blocked = true;
                    break;
                }
            }
        }
    }

    if (!blocked) {
        // Phase 2: midpoint interior check (self-occlusion)
        // Check if midpoint is inside any building whose AABB intersects the sight line
        double mx = (ant_x + sx) * 0.5;
        double my = (ant_y + sy) * 0.5;

        for (int bid = 0; bid < n_buildings && !blocked; bid++) {
            // Only check buildings whose AABB intersects the sight line
            double bmin_x = bld_aabbs[4*bid];
            double bmin_y = bld_aabbs[4*bid+1];
            double bmax_x = bld_aabbs[4*bid+2];
            double bmax_y = bld_aabbs[4*bid+3];

            if (sl_max_x < bmin_x || sl_min_x > bmax_x ||
                sl_max_y < bmin_y || sl_min_y > bmax_y) continue;

            // Collinearity guard: skip if both endpoints lie on one of this building's edges
            int be_start = bld_edge_offsets[bid];
            int be_end = bld_edge_offsets[bid + 1];
            bool on_same_edge = false;
            for (int ei = be_start; ei < be_end; ei++) {
                double ex = edge_coords[4*ei], ey = edge_coords[4*ei+1];
                double fx = edge_coords[4*ei+2], fy = edge_coords[4*ei+3];
                double edx = fx - ex, edy = fy - ey;
                double elen = sqrt(edx*edx + edy*edy);
                if (elen < EPS) continue;
                // Distance of antenna to edge line
                double d1 = fabs((ant_x-ex)*edy - (ant_y-ey)*edx) / elen;
                double d2 = fabs((sx-ex)*edy - (sy-ey)*edx) / elen;
                if (d1 < COLLINEAR_EPS && d2 < COLLINEAR_EPS) {
                    on_same_edge = true;
                    break;
                }
            }
            if (on_same_edge) continue;

            // Point-in-polygon test on midpoint
            int v_start = bld_vertex_offsets[bid];
            int v_end = bld_vertex_offsets[bid + 1];
            int nv = v_end - v_start;
            if (nv >= 3 && point_in_polygon(mx, my, &bld_vertices[2*v_start], nv)) {
                blocked = true;
            }
        }
    }

    // Write result: set bit if visible
    if (!blocked) {
        int word = si / 32;
        int bit = si % 32;
        atomicOr(&output[word], 1u << bit);
    }
}


// ─── Device helper: test visibility for one (antenna, sample) pair ──────────

__device__ bool is_visible_device(
    double ant_x, double ant_y,
    double sx, double sy,
    const double* __restrict__ edge_coords,
    const int* __restrict__ grid_offsets,
    const int* __restrict__ grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y,
    double grid_cell_size,
    const double* __restrict__ bld_vertices,
    const int* __restrict__ bld_vertex_offsets,
    const double* __restrict__ bld_aabbs,
    const int* __restrict__ bld_edge_offsets,
    int n_buildings)
{
    double sl_min_x = fmin(ant_x, sx), sl_min_y = fmin(ant_y, sy);
    double sl_max_x = fmax(ant_x, sx), sl_max_y = fmax(ant_y, sy);

    int cx0 = max(0, (int)((sl_min_x - grid_origin_x) / grid_cell_size));
    int cy0 = max(0, (int)((sl_min_y - grid_origin_y) / grid_cell_size));
    int cx1 = min(grid_nx - 1, (int)((sl_max_x - grid_origin_x) / grid_cell_size));
    int cy1 = min(grid_ny - 1, (int)((sl_max_y - grid_origin_y) / grid_cell_size));

    // Phase 1: edge crossing
    for (int cy = cy0; cy <= cy1; cy++) {
        for (int cx = cx0; cx <= cx1; cx++) {
            int cell = cy * grid_nx + cx;
            int e_start = grid_offsets[cell];
            int e_end = grid_offsets[cell + 1];
            for (int ei = e_start; ei < e_end; ei++) {
                int edge_idx = grid_edge_indices[ei];
                if (segment_crosses_interior(ant_x, ant_y, sx, sy,
                    edge_coords[4*edge_idx], edge_coords[4*edge_idx+1],
                    edge_coords[4*edge_idx+2], edge_coords[4*edge_idx+3]))
                    return false;
            }
        }
    }

    // Phase 2: midpoint interior check
    // Use AABB of the midpoint (not full sight line) to limit building scan.
    // Only buildings whose AABB contains the midpoint need checking.
    double mx = (ant_x + sx) * 0.5, my = (ant_y + sy) * 0.5;
    for (int bid = 0; bid < n_buildings; bid++) {
        if (mx < bld_aabbs[4*bid] || mx > bld_aabbs[4*bid+2] ||
            my < bld_aabbs[4*bid+1] || my > bld_aabbs[4*bid+3]) continue;

        int be_start = bld_edge_offsets[bid], be_end = bld_edge_offsets[bid + 1];
        bool on_same_edge = false;
        for (int ei = be_start; ei < be_end; ei++) {
            double edx = edge_coords[4*ei+2] - edge_coords[4*ei];
            double edy = edge_coords[4*ei+3] - edge_coords[4*ei+1];
            double elen = sqrt(edx*edx + edy*edy);
            if (elen < EPS) continue;
            double d1 = fabs((ant_x-edge_coords[4*ei])*edy - (ant_y-edge_coords[4*ei+1])*edx) / elen;
            double d2 = fabs((sx-edge_coords[4*ei])*edy - (sy-edge_coords[4*ei+1])*edx) / elen;
            if (d1 < COLLINEAR_EPS && d2 < COLLINEAR_EPS) { on_same_edge = true; break; }
        }
        if (on_same_edge) continue;

        int v_start = bld_vertex_offsets[bid], v_end = bld_vertex_offsets[bid + 1];
        if (v_end - v_start >= 3 && point_in_polygon(mx, my, &bld_vertices[2*v_start], v_end - v_start))
            return false;
    }
    return true;
}


// ═══════════════════════════════════════════════════════════════════════════
// FUSED BATCH KERNEL: visibility + delta evaluation for N moves at once
// ═══════════════════════════════════════════════════════════════════════════
//
// For each of N candidate antenna moves:
//   1. Compute visibility from new position to all building samples
//   2. Compare with old antenna's visibility (from vis_table bitsets)
//   3. Compute coverage delta (binary + fractional)
//
// Grid:  N blocks (one per move)
// Block: 256 threads (each handles multiple buildings, strided)
// Shared memory: per-block reduction for (binary_delta, frac_delta)
//
// This fuses RT visibility + delta evaluation into ONE kernel launch,
// eliminating the sync overhead between visibility and delta computation.

extern "C" __global__ void rt_batch_fused_kernel(
    // Candidate moves: N × (old_cand_idx, new_antenna_x, new_antenna_y)
    const int* __restrict__ old_cand_indices,    // [n_moves]
    const double* __restrict__ new_ant_x,         // [n_moves]
    const double* __restrict__ new_ant_y,         // [n_moves]
    int n_moves,

    // Vis table for OLD antenna positions (precomputed, CSR format)
    const int* __restrict__ vt_offsets,
    const int* __restrict__ vt_building_ids,
    const unsigned long long* __restrict__ vt_bits,
    int max_words_per_building,

    // SA state
    const unsigned char* __restrict__ vis_count,   // flat [total_samples]
    const int* __restrict__ sample_offsets,         // [n_buildings + 1]
    const double* __restrict__ sample_weights,      // flat [total_samples]
    const double* __restrict__ sample_coords,       // [2 * total_samples] interleaved x,y
    const double* __restrict__ perimeters,          // [n_buildings]
    const int* __restrict__ serviced,               // [n_buildings]
    const double* __restrict__ coverage,            // [n_buildings]
    int n_buildings,
    double tau,

    // Building geometry for RT visibility
    const double* __restrict__ edge_coords,
    const int* __restrict__ grid_offsets,
    const int* __restrict__ grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y,
    double grid_cell_size,
    const double* __restrict__ bld_vertices,
    const int* __restrict__ bld_vertex_offsets,
    const double* __restrict__ bld_aabbs,
    const int* __restrict__ bld_edge_offsets,

    // Output: per-move deltas
    int* __restrict__ out_binary_deltas,           // [n_moves]
    double* __restrict__ out_frac_deltas,          // [n_moves]

    double max_range_sq  // range limit for visibility queries (0 = no limit)
)
{
    int move_idx = blockIdx.x;
    if (move_idx >= n_moves) return;

    double ax = new_ant_x[move_idx];
    double ay = new_ant_y[move_idx];
    int old_ci = old_cand_indices[move_idx];

    // Old candidate's vis_table entries
    int old_vt_start = vt_offsets[old_ci];
    int old_vt_end = vt_offsets[old_ci + 1];

    // Shared memory for per-block reduction
    extern __shared__ char smem[];
    int* s_binary = (int*)smem;
    double* s_frac = (double*)(smem + blockDim.x * sizeof(int));

    int tid = threadIdx.x;
    int local_binary = 0;
    double local_frac = 0.0;

    // Each thread processes multiple buildings (strided).
    // Skip buildings far from both old and new antenna (range filter).
    for (int bid = tid; bid < n_buildings; bid += blockDim.x) {
        double perim = perimeters[bid];
        if (perim < 1e-9) continue;

        // Quick range check: skip if building AABB is far from new antenna
        if (max_range_sq > 0.0) {
            double bmin_x = bld_aabbs[4*bid], bmin_y = bld_aabbs[4*bid+1];
            double bmax_x = bld_aabbs[4*bid+2], bmax_y = bld_aabbs[4*bid+3];
            double dx = (ax < bmin_x) ? (bmin_x - ax) : ((ax > bmax_x) ? (ax - bmax_x) : 0.0);
            double dy = (ay < bmin_y) ? (bmin_y - ay) : ((ay > bmax_y) ? (ay - bmax_y) : 0.0);
            if (dx*dx + dy*dy > max_range_sq) {
                // New antenna is far. Check if old antenna sees this building.
                int found = -1;
                int lo = old_vt_start, hi = old_vt_end;
                while (lo < hi) {
                    int mid = (lo + hi) / 2;
                    if (vt_building_ids[mid] < bid) lo = mid + 1;
                    else if (vt_building_ids[mid] > bid) hi = mid;
                    else { found = mid; break; }
                }
                if (found == -1) continue; // Neither old nor new can see this building
            }
        }

        int s_start = sample_offsets[bid];
        int s_end = sample_offsets[bid + 1];
        int n_samples = s_end - s_start;
        if (n_samples == 0) continue;

        // Binary search for this building in old candidate's vis_table
        int old_entry = -1;
        {
            int lo = old_vt_start, hi = old_vt_end;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                int mid_bid = vt_building_ids[mid];
                if (mid_bid < bid) lo = mid + 1;
                else if (mid_bid > bid) hi = mid;
                else { old_entry = mid; break; }
            }
        }

        // Quick check: if old antenna can't see this building AND new antenna
        // is far away, skip entirely
        if (old_entry == -1 && max_range_sq > 0.0) {
            double dx = ax - bld_aabbs[4*bid], dy = ay - bld_aabbs[4*bid+1];
            double dx2 = ax - bld_aabbs[4*bid+2], dy2 = ay - bld_aabbs[4*bid+3];
            double min_dx = fmin(fabs(dx), fabs(dx2));
            double min_dy = fmin(fabs(dy), fabs(dy2));
            if (ax >= bld_aabbs[4*bid] && ax <= bld_aabbs[4*bid+2]) min_dx = 0;
            if (ay >= bld_aabbs[4*bid+1] && ay <= bld_aabbs[4*bid+3]) min_dy = 0;
            if (min_dx*min_dx + min_dy*min_dy > max_range_sq) continue;
        }

        bool was_serviced = (serviced[bid] != 0);
        double new_vis_len = 0.0;

        for (int s = 0; s < n_samples; s++) {
            int flat_s = s_start + s;
            unsigned char count = vis_count[flat_s];

            // Old antenna's visibility from vis_table
            unsigned char loses = 0;
            if (old_entry >= 0) {
                int word = s / 64;
                int bit = s % 64;
                if (word < max_words_per_building) {
                    unsigned long long w = vt_bits[old_entry * max_words_per_building + word];
                    if ((w >> bit) & 1ULL) loses = 1;
                }
            }

            // New antenna's visibility via RT (on-the-fly)
            unsigned char gains = 0;
            double sx = sample_coords[2 * flat_s];
            double sy = sample_coords[2 * flat_s + 1];

            // Range check
            bool in_range = true;
            if (max_range_sq > 0.0) {
                double rdx = ax - sx, rdy = ay - sy;
                if (rdx*rdx + rdy*rdy > max_range_sq) in_range = false;
            }

            if (in_range) {
                if (is_visible_device(ax, ay, sx, sy,
                    edge_coords, grid_offsets, grid_edge_indices,
                    grid_nx, grid_ny, grid_origin_x, grid_origin_y, grid_cell_size,
                    bld_vertices, bld_vertex_offsets, bld_aabbs, bld_edge_offsets,
                    n_buildings))
                {
                    gains = 1;
                }
            }

            unsigned char new_count = (count >= loses) ? (count - loses + gains) : gains;
            if (new_count > 0) {
                new_vis_len += sample_weights[flat_s];
            }
        }

        double new_cov = new_vis_len / perim;
        if (new_cov > 1.0) new_cov = 1.0;
        bool now_serviced = (new_cov >= tau);

        if (now_serviced && !was_serviced) local_binary += 1;
        if (!now_serviced && was_serviced) local_binary -= 1;
        if (!was_serviced) local_frac += new_cov - coverage[bid];
    }

    // Block-level reduction
    s_binary[tid] = local_binary;
    s_frac[tid] = local_frac;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_binary[tid] += s_binary[tid + stride];
            s_frac[tid] += s_frac[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_binary_deltas[move_idx] = s_binary[0];
        out_frac_deltas[move_idx] = s_frac[0];
    }
}
