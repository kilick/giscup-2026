/**
 * GPU visibility kernel for GIS Cup 2026.
 *
 * For each (candidate, sample) pair, tests whether the sight line is blocked
 * by any building interior.  Matches the CPU is_visible() two-phase check:
 *   Phase 1: segment_crosses_interior against all edges in spatial grid cells
 *   Phase 2: midpoint interior check for self-occlusion
 *
 * All arithmetic uses f64 (IEEE 754 double) for bit-exact consistency with CPU.
 */

#define EPS 1e-9
#define COLLINEAR_EPS 1e-6

// ─── Phase 1: strict interior segment crossing ──────────────────────────────

__device__ bool segment_crosses_interior(
    double px, double py, double qx, double qy,  // sight line
    double ax, double ay, double bx, double by)   // edge
{
    double rx = qx - px, ry = qy - py;
    double sx = bx - ax, sy = by - ay;
    double denom = rx * sy - ry * sx;

    if (fabs(denom) < EPS) return false;  // parallel / collinear

    double dpx = ax - px, dpy = ay - py;
    double t = (dpx * sy - dpy * sx) / denom;
    double u = (dpx * ry - dpy * rx) / denom;

    return (t > EPS) && (t < 1.0 - EPS) && (u > EPS) && (u < 1.0 - EPS);
}

// ─── Phase 2: ray-casting point-in-polygon ───────────────────────────────────

__device__ bool point_in_polygon(
    double px, double py,
    const double* verts,  // interleaved [x0,y0, x1,y1, ...]
    int n_verts)
{
    bool inside = false;
    int j = n_verts - 1;
    for (int i = 0; i < n_verts; i++) {
        double vix = verts[2*i], viy = verts[2*i+1];
        double vjx = verts[2*j], vjy = verts[2*j+1];
        if (((viy > py) != (vjy > py)) &&
            (px < (vjx - vix) * (py - viy) / (vjy - viy) + vix))
        {
            inside = !inside;
        }
        j = i;
    }
    return inside;
}

// ─── Phase 2: collinearity guard ─────────────────────────────────────────────
// Check if both endpoints of the sight line lie on the same building edge.
// If so, the midpoint test is unreliable (point-on-boundary ambiguity).

__device__ bool on_same_edge(
    double ax, double ay, double bx, double by,
    const double* edge_coords,   // all edges [x0,y0,x1,y1]
    int edge_start, int edge_count)
{
    for (int e = 0; e < edge_count; e++) {
        int ei = edge_start + e;
        double ex0 = edge_coords[4*ei], ey0 = edge_coords[4*ei+1];
        double ex1 = edge_coords[4*ei+2], ey1 = edge_coords[4*ei+3];

        double dx = ex1 - ex0, dy = ey1 - ey0;
        double len_sq = dx*dx + dy*dy;
        if (len_sq < 1e-18) continue;

        // Distance from point A to edge
        double cross_a = fabs((ax - ex0) * dy - (ay - ey0) * dx);
        double dist_a = cross_a / sqrt(len_sq);

        // Distance from point B to edge
        double cross_b = fabs((bx - ex0) * dy - (by - ey0) * dx);
        double dist_b = cross_b / sqrt(len_sq);

        if (dist_a < COLLINEAR_EPS && dist_b < COLLINEAR_EPS) {
            // Both points are on (or very near) this edge line
            return true;
        }
    }
    return false;
}

// ─── AABB distance for range check ───────────────────────────────────────────

__device__ double aabb_dist_sq(
    double px, double py,
    double min_x, double min_y, double max_x, double max_y)
{
    double dx = (px < min_x) ? (min_x - px) : ((px > max_x) ? (px - max_x) : 0.0);
    double dy = (py < min_y) ? (min_y - py) : ((py > max_y) ? (py - max_y) : 0.0);
    return dx*dx + dy*dy;
}

// ─── Main kernel ─────────────────────────────────────────────────────────────

extern "C" __global__ void visibility_kernel(
    // Candidates: interleaved [x,y] * n_cand_batch
    const double* __restrict__ candidates,
    int n_cand_total,        // total candidates (for bounds checking)
    int cand_offset,         // offset into candidate array for this batch
    int n_cand_batch,        // number of candidates in this batch
    // Samples: interleaved [x,y] * n_samples
    const double* __restrict__ samples,
    int n_samples,
    // Sample → building mapping
    const int* __restrict__ sample_building_id,
    // All edges: interleaved [x0,y0,x1,y1] * n_edges
    const double* __restrict__ edges,
    int n_edges,
    // Spatial grid (CSR)
    const int* __restrict__ cell_offsets,
    const int* __restrict__ grid_edge_indices,
    int grid_nx, int grid_ny,
    double grid_origin_x, double grid_origin_y,
    double grid_cell_size,
    // Building vertex data for Phase 2 (CSR)
    const double* __restrict__ bld_vertices,
    const int* __restrict__ bld_vertex_offsets,
    // Building edge offsets for collinearity check
    const int* __restrict__ bld_edge_offsets,
    // Building AABBs for range check: [min_x, min_y, max_x, max_y] per building
    const double* __restrict__ bld_aabbs,
    // Range limit (-1.0 = no limit)
    double max_range_sq,
    // Output: packed u32 bitset [n_cand_batch * words_per_cand]
    unsigned int* __restrict__ output,
    int words_per_cand)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = n_cand_batch * n_samples;
    if (tid >= total_pairs) return;

    int local_ci = tid / n_samples;
    int si = tid % n_samples;
    int ci = local_ci + cand_offset;
    if (ci >= n_cand_total) return;

    double cx = candidates[2*ci], cy = candidates[2*ci+1];
    double sx = samples[2*si],    sy = samples[2*si+1];
    int target_bid = sample_building_id[si];

    // Range check using building AABB
    if (max_range_sq > 0.0) {
        double d2 = aabb_dist_sq(cx, cy,
            bld_aabbs[4*target_bid], bld_aabbs[4*target_bid+1],
            bld_aabbs[4*target_bid+2], bld_aabbs[4*target_bid+3]);
        if (d2 > max_range_sq) return;
    }

    // Sight-line AABB for grid query
    double min_x = fmin(cx, sx) - EPS;
    double min_y = fmin(cy, sy) - EPS;
    double max_x = fmax(cx, sx) + EPS;
    double max_y = fmax(cy, sy) + EPS;

    int gx0 = max(0, (int)floor((min_x - grid_origin_x) / grid_cell_size));
    int gy0 = max(0, (int)floor((min_y - grid_origin_y) / grid_cell_size));
    int gx1 = min(grid_nx - 1, (int)floor((max_x - grid_origin_x) / grid_cell_size));
    int gy1 = min(grid_ny - 1, (int)floor((max_y - grid_origin_y) / grid_cell_size));

    // ── Phase 1: test edges in overlapping grid cells ────────────────────
    bool blocked = false;
    for (int gy = gy0; gy <= gy1 && !blocked; gy++) {
        for (int gx = gx0; gx <= gx1 && !blocked; gx++) {
            int cell = gy * grid_nx + gx;
            int start = cell_offsets[cell];
            int end = cell_offsets[cell + 1];
            for (int j = start; j < end; j++) {
                int ei = grid_edge_indices[j];
                if (segment_crosses_interior(
                        cx, cy, sx, sy,
                        edges[4*ei], edges[4*ei+1],
                        edges[4*ei+2], edges[4*ei+3]))
                {
                    blocked = true;
                    break;
                }
            }
        }
    }

    // ── Phase 2: midpoint interior check for self-occlusion ──────────────
    if (!blocked) {
        double dist_sq = (cx-sx)*(cx-sx) + (cy-sy)*(cy-sy);
        if (dist_sq > EPS*EPS) {
            int v_start = bld_vertex_offsets[target_bid];
            int v_end   = bld_vertex_offsets[target_bid + 1];
            int n_verts = v_end - v_start;

            int e_start = bld_edge_offsets[target_bid];
            int e_count = bld_edge_offsets[target_bid + 1] - e_start;

            // Collinearity guard: skip interior check if sight line
            // lies along a building edge (midpoint would be on boundary)
            bool collinear = on_same_edge(cx, cy, sx, sy, edges, e_start, e_count);

            if (!collinear) {
                double mid_x = (cx + sx) * 0.5;
                double mid_y = (cy + sy) * 0.5;
                if (point_in_polygon(mid_x, mid_y, &bld_vertices[2*v_start], n_verts)) {
                    blocked = true;
                }
            }
        }
    }

    // ── Write result: set bit if visible ─────────────────────────────────
    if (!blocked) {
        int word_idx = local_ci * words_per_cand + (si / 32);
        unsigned int bit = 1u << (si % 32);
        atomicOr(&output[word_idx], bit);
    }
}
