/**
 * GPU kernels for SA delta evaluation and state update.
 *
 * These kernels operate on a precomputed visibility table stored on GPU
 * in a flat CSR format.  Each SA iteration:
 *   1. sa_delta_kernel: computes per-building score delta for a proposed move
 *   2. Host reduces per-building deltas to a single (binary, fractional) pair
 *   3. If accepted: sa_apply_kernel updates vis_count/coverage/serviced on GPU
 *
 * The vis_table is stored as packed u64 bitsets in CSR format:
 *   - vt_offsets[cand_idx] = start index into vt_entries
 *   - vt_offsets[cand_idx+1] = end index (exclusive)
 *   - vt_building_ids[entry_idx] = which building this entry covers
 *   - vt_bits[entry_idx * words_per_building + w] = packed visibility bits
 *
 * vis_count is stored flat: vis_count[sample_offsets[bid] + s] = count
 */

// ─── sa_delta_kernel ────────────────────────────────────────────────────────
//
// One thread per building.  For each building:
//   1. Look up old_sees (from vis_table for old_cand_idx) via binary search
//   2. Look up new_sees (from vis_table for new_cand_idx) via binary search
//   3. For each sample: compute new_count = vis_count - old_sees + new_sees
//   4. Compute new_coverage, compare with tau to get binary delta
//   5. Write per-building (binary_delta, frac_delta) to output arrays
//
// The host sums the output arrays to get the total delta.

extern "C" __global__ void sa_delta_kernel(
    // Vis table in CSR format (read-only, uploaded once at SA start)
    const int* __restrict__ vt_offsets,       // [n_candidates + 1]
    const int* __restrict__ vt_building_ids,  // [total_entries]
    const unsigned long long* __restrict__ vt_bits, // [total_entries * max_words_per_building]
    int max_words_per_building,               // max u64 words per building's bitset

    // SA mutable state (on GPU, updated by sa_apply_kernel)
    const unsigned char* __restrict__ vis_count, // flat [total_samples]
    const int* __restrict__ sample_offsets,       // [n_buildings + 1] CSR into vis_count
    const double* __restrict__ sample_weights,    // flat [total_samples]
    const double* __restrict__ perimeters,        // [n_buildings]
    const int* __restrict__ serviced,             // [n_buildings] (0 or 1)
    const double* __restrict__ coverage,          // [n_buildings]

    // Move parameters
    int old_cand_idx,
    int new_cand_idx,
    int n_buildings,
    double tau,

    // Output: per-building deltas (host reduces these)
    int* __restrict__ out_binary_delta,     // [n_buildings]
    double* __restrict__ out_frac_delta     // [n_buildings]
)
{
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= n_buildings) return;

    double perim = perimeters[bid];
    if (perim < 1e-9) {
        out_binary_delta[bid] = 0;
        out_frac_delta[bid] = 0.0;
        return;
    }

    int s_start = sample_offsets[bid];
    int s_end = sample_offsets[bid + 1];
    int n_samples = s_end - s_start;
    if (n_samples == 0) {
        out_binary_delta[bid] = 0;
        out_frac_delta[bid] = 0.0;
        return;
    }

    // Binary search for this building in old candidate's vis_table entry
    int old_start = vt_offsets[old_cand_idx];
    int old_end = vt_offsets[old_cand_idx + 1];
    // Find old entry for this building via binary search
    int old_entry = -1;
    {
        int lo = old_start, hi = old_end;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (vt_building_ids[mid] < bid) lo = mid + 1;
            else if (vt_building_ids[mid] > bid) hi = mid;
            else { old_entry = mid; break; }
        }
    }

    // Binary search for this building in new candidate's vis_table entry
    int new_start = vt_offsets[new_cand_idx];
    int new_end = vt_offsets[new_cand_idx + 1];
    int new_entry = -1;
    {
        int lo = new_start, hi = new_end;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (vt_building_ids[mid] < bid) lo = mid + 1;
            else if (vt_building_ids[mid] > bid) hi = mid;
            else { new_entry = mid; break; }
        }
    }

    // If neither old nor new candidate can see this building, delta is 0
    if (old_entry == -1 && new_entry == -1) {
        out_binary_delta[bid] = 0;
        out_frac_delta[bid] = 0.0;
        return;
    }

    bool was_serviced = (serviced[bid] != 0);

    // Compute new coverage after the swap
    double new_vis_len = 0.0;
    for (int s = 0; s < n_samples; s++) {
        int flat_s = s_start + s;
        unsigned char count = vis_count[flat_s];

        // Check if old candidate sees this sample
        unsigned char loses = 0;
        if (old_entry >= 0) {
            int word = s / 64;
            int bit = s % 64;
            if (word < max_words_per_building) {
                unsigned long long w = vt_bits[old_entry * max_words_per_building + word];
                if ((w >> bit) & 1ULL) loses = 1;
            }
        }

        // Check if new candidate sees this sample
        unsigned char gains = 0;
        if (new_entry >= 0) {
            int word = s / 64;
            int bit = s % 64;
            if (word < max_words_per_building) {
                unsigned long long w = vt_bits[new_entry * max_words_per_building + word];
                if ((w >> bit) & 1ULL) gains = 1;
            }
        }

        unsigned char new_count;
        if (count >= loses) {
            new_count = count - loses + gains;
        } else {
            new_count = gains; // saturating sub
        }

        if (new_count > 0) {
            new_vis_len += sample_weights[flat_s];
        }
    }

    double new_cov = new_vis_len / perim;
    if (new_cov > 1.0) new_cov = 1.0;
    bool now_serviced = (new_cov >= tau);

    int bin_delta = 0;
    if (now_serviced && !was_serviced) bin_delta = 1;
    if (!now_serviced && was_serviced) bin_delta = -1;

    double frac = 0.0;
    if (!was_serviced) {
        frac = new_cov - coverage[bid];
    }

    out_binary_delta[bid] = bin_delta;
    out_frac_delta[bid] = frac;
}


// ─── sa_apply_kernel ────────────────────────────────────────────────────────
//
// After accepting a move: update vis_count, coverage, serviced on GPU.
// One thread per building (same as delta kernel).
// Only needs to touch buildings referenced by old or new candidate.

extern "C" __global__ void sa_apply_kernel(
    // Vis table (read-only)
    const int* __restrict__ vt_offsets,
    const int* __restrict__ vt_building_ids,
    const unsigned long long* __restrict__ vt_bits,
    int max_words_per_building,

    // SA mutable state (read-write)
    unsigned char* __restrict__ vis_count,       // flat [total_samples]
    const int* __restrict__ sample_offsets,       // [n_buildings + 1]
    const double* __restrict__ sample_weights,
    const double* __restrict__ perimeters,
    int* __restrict__ serviced,
    double* __restrict__ coverage_arr,

    // Move parameters
    int old_cand_idx,
    int new_cand_idx,
    int n_buildings,
    double tau,

    // Output: score change (atomically accumulated)
    int* __restrict__ score_delta  // single int, initialized to 0 by host
)
{
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= n_buildings) return;

    double perim = perimeters[bid];
    if (perim < 1e-9) return;

    int s_start = sample_offsets[bid];
    int s_end = sample_offsets[bid + 1];
    int n_samples = s_end - s_start;
    if (n_samples == 0) return;

    // Binary search for old/new entries (same as delta kernel)
    int old_entry = -1;
    {
        int lo = vt_offsets[old_cand_idx];
        int hi = vt_offsets[old_cand_idx + 1];
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (vt_building_ids[mid] < bid) lo = mid + 1;
            else if (vt_building_ids[mid] > bid) hi = mid;
            else { old_entry = mid; break; }
        }
    }
    int new_entry = -1;
    {
        int lo = vt_offsets[new_cand_idx];
        int hi = vt_offsets[new_cand_idx + 1];
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (vt_building_ids[mid] < bid) lo = mid + 1;
            else if (vt_building_ids[mid] > bid) hi = mid;
            else { new_entry = mid; break; }
        }
    }

    if (old_entry == -1 && new_entry == -1) return;

    // Update vis_count and compute new coverage
    bool changed = false;
    double new_vis_len = 0.0;

    for (int s = 0; s < n_samples; s++) {
        int flat_s = s_start + s;

        // Old sees?
        bool old_sees = false;
        if (old_entry >= 0) {
            int word = s / 64;
            int bit = s % 64;
            if (word < max_words_per_building) {
                unsigned long long w = vt_bits[old_entry * max_words_per_building + word];
                old_sees = ((w >> bit) & 1ULL) != 0;
            }
        }

        // New sees?
        bool new_sees = false;
        if (new_entry >= 0) {
            int word = s / 64;
            int bit = s % 64;
            if (word < max_words_per_building) {
                unsigned long long w = vt_bits[new_entry * max_words_per_building + word];
                new_sees = ((w >> bit) & 1ULL) != 0;
            }
        }

        if (old_sees != new_sees) {
            if (old_sees) {
                // Decrement
                unsigned char c = vis_count[flat_s];
                vis_count[flat_s] = (c > 0) ? (c - 1) : 0;
            } else {
                // Increment
                unsigned char c = vis_count[flat_s];
                vis_count[flat_s] = (c < 255) ? (c + 1) : 255;
            }
            changed = true;
        }

        if (vis_count[flat_s] > 0) {
            new_vis_len += sample_weights[flat_s];
        }
    }

    if (changed) {
        double new_cov = new_vis_len / perim;
        if (new_cov > 1.0) new_cov = 1.0;
        bool was = (serviced[bid] != 0);
        bool now = (new_cov >= tau);
        coverage_arr[bid] = new_cov;
        serviced[bid] = now ? 1 : 0;

        if (now && !was) atomicAdd(score_delta, 1);
        if (!now && was) atomicAdd(score_delta, -1);
    }
}


// ─── sa_reduce_delta_kernel ─────────────────────────────────────────────────
//
// Parallel reduction of per-building deltas to a single (sum_binary, sum_frac).
// Uses shared memory for intra-block reduction, then atomicAdd for cross-block.

extern "C" __global__ void sa_reduce_delta_kernel(
    const int* __restrict__ binary_deltas,    // [n]
    const double* __restrict__ frac_deltas,   // [n]
    int n,
    int* __restrict__ out_binary_sum,         // single int
    double* __restrict__ out_frac_sum         // single double
)
{
    extern __shared__ char smem[];
    int* s_binary = (int*)smem;
    double* s_frac = (double*)(smem + blockDim.x * sizeof(int));

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load
    s_binary[tid] = (gid < n) ? binary_deltas[gid] : 0;
    s_frac[tid] = (gid < n) ? frac_deltas[gid] : 0.0;
    __syncthreads();

    // Reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_binary[tid] += s_binary[tid + stride];
            s_frac[tid] += s_frac[tid + stride];
        }
        __syncthreads();
    }

    // Block-level result -> global with atomicAdd
    if (tid == 0) {
        atomicAdd(out_binary_sum, s_binary[0]);

        // atomicAdd for double requires compute >= 6.0 (Pascal+)
        atomicAdd(out_frac_sum, s_frac[0]);
    }
}
