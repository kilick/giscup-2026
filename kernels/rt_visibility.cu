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
