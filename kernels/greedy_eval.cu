/**
 * GPU kernel for greedy candidate evaluation.
 *
 * Each thread evaluates ONE candidate's marginal gain: how many new buildings
 * would cross the tau threshold if this candidate were placed.
 *
 * Input: current coverage state (visible_count per sample), candidate positions,
 *        building geometry, spatial grid for visibility testing.
 * Output: per-candidate (binary_gain, fractional_gain).
 */

#define EPS 1e-9
#define COLLINEAR_EPS 1e-6

// ─── Visibility helpers (same as visibility.cu) ─────────────────────────────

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
    return (t > EPS) && (t < 1.0 - EPS) && (u > EPS) && (u < 1.0 - EPS);
}

__device__ bool point_in_polygon(
    double px, double py,
    const double* verts, int n_verts)
{
    bool inside = false;
    int j = n_verts - 1;
    for (int i = 0; i < n_verts; i++) {
        double vix = verts[2*i], viy = verts[2*i+1];
        double vjx = verts[2*j], vjy = verts[2*j+1];
        if (((viy > py) != (vjy > py)) &&
            (px < (vjx - vix) * (py - viy) / (vjy - viy) + vix))
            inside = !inside;
        j = i;
    }
    return inside;
}

__device__ bool on_same_edge(
    double ax, double ay, double bx, double by,
    const double* edge_coords, int edge_start, int edge_count)
{
    for (int e = 0; e < edge_count; e++) {
        int ei = edge_start + e;
        double ex0 = edge_coords[4*ei], ey0 = edge_coords[4*ei+1];
        double ex1 = edge_coords[4*ei+2], ey1 = edge_coords[4*ei+3];
        double dx = ex1 - ex0, dy = ey1 - ey0;
        double len_sq = dx*dx + dy*dy;
        if (len_sq < 1e-18) continue;
        double cross_a = fabs((ax - ex0) * dy - (ay - ey0) * dx);
        double cross_b = fabs((bx - ex0) * dy - (by - ey0) * dx);
        if (cross_a / sqrt(len_sq) < COLLINEAR_EPS &&
            cross_b / sqrt(len_sq) < COLLINEAR_EPS)
            return true;
    }
    return false;
}

__device__ double aabb_dist_sq(
    double px, double py,
    double min_x, double min_y, double max_x, double max_y)
{
    double dx = (px < min_x) ? (min_x - px) : ((px > max_x) ? (px - max_x) : 0.0);
    double dy = (py < min_y) ? (min_y - py) : ((py > max_y) ? (py - max_y) : 0.0);
    return dx*dx + dy*dy;
}

// ─── is_visible: full two-phase check ────────────────────────────────────────

__device__ bool is_visible_gpu(
    double cx, double cy,    // candidate position
    double sx, double sy,    // sample position
    int target_bid,          // which building this sample belongs to
    const double* edges, int n_edges,
    const int* cell_offsets, const int* grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y, double grid_cell_size,
    const double* bld_vertices, const int* bld_vertex_offsets,
    const int* bld_edge_offsets)
{
    // Sight-line AABB
    double min_x = fmin(cx, sx) - EPS;
    double min_y = fmin(cy, sy) - EPS;
    double max_x = fmax(cx, sx) + EPS;
    double max_y = fmax(cy, sy) + EPS;

    int gx0 = max(0, (int)floor((min_x - grid_origin_x) / grid_cell_size));
    int gy0 = max(0, (int)floor((min_y - grid_origin_y) / grid_cell_size));
    int gx1 = min(grid_nx - 1, (int)floor((max_x - grid_origin_x) / grid_cell_size));
    int gy1 = min(grid_ny - 1, (int)floor((max_y - grid_origin_y) / grid_cell_size));

    // Phase 1: segment crossing
    for (int gy = gy0; gy <= gy1; gy++) {
        for (int gx = gx0; gx <= gx1; gx++) {
            int cell = gy * grid_nx + gx;
            int start = cell_offsets[cell];
            int end = cell_offsets[cell + 1];
            for (int j = start; j < end; j++) {
                int ei = grid_edge_indices[j];
                if (segment_crosses_interior(cx, cy, sx, sy,
                    edges[4*ei], edges[4*ei+1], edges[4*ei+2], edges[4*ei+3]))
                    return false;
            }
        }
    }

    // Phase 2: midpoint interior check
    double dist_sq = (cx-sx)*(cx-sx) + (cy-sy)*(cy-sy);
    if (dist_sq > EPS*EPS) {
        int v_start = bld_vertex_offsets[target_bid];
        int v_end = bld_vertex_offsets[target_bid + 1];
        int n_verts = v_end - v_start;
        int e_start = bld_edge_offsets[target_bid];
        int e_count = bld_edge_offsets[target_bid + 1] - e_start;

        if (!on_same_edge(cx, cy, sx, sy, edges, e_start, e_count)) {
            double mid_x = (cx + sx) * 0.5;
            double mid_y = (cy + sy) * 0.5;
            if (point_in_polygon(mid_x, mid_y, &bld_vertices[2*v_start], n_verts))
                return false;
        }
    }

    return true;
}

// ─── Main kernel: evaluate marginal gain per candidate ───────────────────────

extern "C" __global__ void greedy_eval_kernel(
    // Candidates
    const double* __restrict__ candidates, int n_candidates,
    // Samples: interleaved [x,y], sample_building_id, sample_weight
    const double* __restrict__ samples, int n_samples,
    const int* __restrict__ sample_building_id,
    const double* __restrict__ sample_weights,
    // Per-sample visible count from already-placed antennas
    const unsigned char* __restrict__ visible_count,
    // Per-building: is it already serviced? (skip evaluation)
    const int* __restrict__ serviced,  // 0 or 1
    // Per-building coverage info
    const double* __restrict__ building_perimeters, // total perimeter per building
    const double* __restrict__ building_coverage,   // current coverage fraction
    int n_buildings,
    double tau,
    // Building sample offsets (CSR): sample_offsets[bid] = first sample index
    const int* __restrict__ sample_offsets,
    // Geometry for visibility
    const double* __restrict__ edges,
    const int* __restrict__ cell_offsets,
    const int* __restrict__ grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y, double grid_cell_size,
    const double* __restrict__ bld_vertices,
    const int* __restrict__ bld_vertex_offsets,
    const int* __restrict__ bld_edge_offsets,
    const double* __restrict__ bld_aabbs,
    double max_range_sq,
    // Output: per-candidate [binary_gain, fractional_gain]
    int* __restrict__ out_binary_gain,
    double* __restrict__ out_frac_gain)
{
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_candidates) return;

    double cx = candidates[2*ci];
    double cy = candidates[2*ci+1];

    int binary_gain = 0;
    double frac_gain = 0.0;

    // For each building, compute marginal gain from this candidate
    for (int bid = 0; bid < n_buildings; bid++) {
        // Skip already-serviced buildings (no marginal gain possible)
        if (serviced[bid]) continue;

        // Range check
        if (max_range_sq > 0.0) {
            double d2 = aabb_dist_sq(cx, cy,
                bld_aabbs[4*bid], bld_aabbs[4*bid+1],
                bld_aabbs[4*bid+2], bld_aabbs[4*bid+3]);
            if (d2 > max_range_sq) continue;
        }

        double perimeter = building_perimeters[bid];
        if (perimeter < EPS) continue;

        // Check each sample of this building
        int s_start = sample_offsets[bid];
        int s_end = sample_offsets[bid + 1];
        double new_vis_weight = 0.0;
        double old_vis_weight = 0.0;

        for (int si = s_start; si < s_end; si++) {
            double w = sample_weights[si];

            // Already visible from another antenna?
            if (visible_count[si] > 0) {
                old_vis_weight += w;
                new_vis_weight += w;
                continue;
            }

            // Test visibility from this candidate
            double sx = samples[2*si];
            double sy = samples[2*si+1];

            if (is_visible_gpu(cx, cy, sx, sy, bid,
                edges, 0, // n_edges unused in is_visible_gpu
                cell_offsets, grid_edge_indices,
                grid_nx, grid_ny,
                grid_origin_x, grid_origin_y, grid_cell_size,
                bld_vertices, bld_vertex_offsets, bld_edge_offsets))
            {
                new_vis_weight += w;
            }
        }

        double old_cov = old_vis_weight / perimeter;
        double new_cov = new_vis_weight / perimeter;
        if (new_cov > 1.0) new_cov = 1.0;

        // Binary gain: did we cross the threshold?
        if (new_cov >= tau && old_cov < tau) {
            binary_gain += 1;
        }

        // Fractional gain: coverage improvement on unserviced buildings
        double cov_delta = new_cov - old_cov;
        if (cov_delta > 0.0) {
            // Weight by proximity to threshold (buildings closer to tau are more valuable)
            double urgency = 1.0 + 3.0 * (old_cov / tau);
            if (urgency > 4.0) urgency = 4.0;
            frac_gain += cov_delta * urgency;
        }
    }

    out_binary_gain[ci] = binary_gain;
    out_frac_gain[ci] = frac_gain;
}

// ─── Coverage update kernel: after placing an antenna ────────────────────────

extern "C" __global__ void coverage_update_kernel(
    // The placed candidate position
    double cx, double cy,
    // Samples
    const double* __restrict__ samples, int n_samples,
    const int* __restrict__ sample_building_id,
    // Mutable visible count
    unsigned char* __restrict__ visible_count,
    // Building sample offsets
    const int* __restrict__ sample_offsets,
    int n_buildings,
    // Geometry
    const double* __restrict__ edges,
    const int* __restrict__ cell_offsets,
    const int* __restrict__ grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y, double grid_cell_size,
    const double* __restrict__ bld_vertices,
    const int* __restrict__ bld_vertex_offsets,
    const int* __restrict__ bld_edge_offsets,
    const double* __restrict__ bld_aabbs,
    double max_range_sq)
{
    // One thread per sample
    int si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_samples) return;

    int bid = sample_building_id[si];

    // Range check
    if (max_range_sq > 0.0) {
        double d2 = aabb_dist_sq(cx, cy,
            bld_aabbs[4*bid], bld_aabbs[4*bid+1],
            bld_aabbs[4*bid+2], bld_aabbs[4*bid+3]);
        if (d2 > max_range_sq) return;
    }

    double sx = samples[2*si];
    double sy = samples[2*si+1];

    if (is_visible_gpu(cx, cy, sx, sy, bid,
        edges, 0,
        cell_offsets, grid_edge_indices,
        grid_nx, grid_ny,
        grid_origin_x, grid_origin_y, grid_cell_size,
        bld_vertices, bld_vertex_offsets, bld_edge_offsets))
    {
        // Increment visible count (saturating at 255)
        // No race condition: only one antenna is placed at a time
        unsigned char cur = visible_count[si];
        if (cur < 255)
            visible_count[si] = cur + 1;
    }
}
