//! LP relaxation upper bound for the antenna placement problem.
//!
//! Formulates the problem as a linear program and solves the LP relaxation
//! (fractional antennas allowed) to get an upper bound on the optimal integer
//! solution. The gap between our heuristic score and this bound tells us how
//! close to optimal we are.
//!
//! Requires the `lp` feature: `cargo build --features lp`

#[cfg(feature = "lp")]
pub mod lp {
    use crate::coverage::SampledBuilding;
    use crate::precompute::VisibilityTable;
    use good_lp::*;
    use log::info;
    use std::time::Instant;

    /// Compute an LP relaxation upper bound on the number of buildings
    /// that can be serviced with k antennas at threshold τ.
    ///
    /// Returns (upper_bound_ceil, solve_time_secs).
    ///
    /// Simplified formulation (looser but fast):
    ///   maximize  Σ_b y[b]
    ///   subject to:
    ///     Σ_c x[c] ≤ k                               (antenna budget)
    ///     0 ≤ x[c] ≤ 1                                (LP relaxation)
    ///     0 ≤ y[b] ≤ 1                                (building serviced?)
    ///     For each building b:
    ///       Σ_c x[c] · coverage_weight(c, b)  ≥  τ · perimeter(b) · y[b]
    ///     where coverage_weight(c, b) = sum of sample weights on b visible from c
    ///
    /// This relaxes the "min(1, ...)" on per-sample coverage (overestimates
    /// coverage, making the bound looser but LP smaller). The result is still
    /// a valid upper bound on the integer optimum.
    pub fn compute_lp_upper_bound(
        vis_table: &VisibilityTable,
        sampled_buildings: &[SampledBuilding],
        k: usize,
        tau: f64,
        n_candidates: usize,
    ) -> (usize, f64) {
        let start = Instant::now();
        let n_buildings = sampled_buildings.len();

        // Size check: minilp is a pure-Rust simplex solver, fast for small LPs
        // but slow for large ones. Cap at ~2000 buildings.
        if n_buildings > 2_000 {
            info!("LP upper bound: skipping (too many buildings: {})", n_buildings);
            return (n_buildings, 0.0);
        }
        // CRITICAL: do NOT subsample candidates here.  The LP over a SUBSET
        // of candidates is a *lower* bound on the LP over all candidates,
        // not an upper bound — restricting the search space can only make
        // the LP optimum smaller, breaking the upper bound guarantee on
        // the integer optimum.  An earlier version of this code subsampled
        // to 200 and produced LP bounds < solver scores at high k, which
        // is impossible for a real upper bound.
        //
        // minilp gets very slow past ~2000 candidates × 2000 buildings, so
        // we hard-cap and return the trivial bound (= n_buildings) when the
        // problem is too big.  Better to report "no useful bound" than to
        // silently return a wrong one.
        if n_candidates > 2_500 {
            info!("LP upper bound: skipping (too many candidates: {} > 2500), returning trivial bound", n_candidates);
            return (n_buildings, 0.0);
        }
        let lp_cand_indices: Vec<usize> = (0..n_candidates).collect();
        let lp_n_cands = lp_cand_indices.len();

        // Precompute coverage_weight[lp_idx][b] = total sample weight on building b
        // visible from candidate lp_cand_indices[lp_idx].
        let mut cw: Vec<Vec<(usize, f64)>> = vec![Vec::new(); lp_n_cands];
        for (lp_idx, &ci) in lp_cand_indices.iter().enumerate() {
            for bv in vis_table.reachable(ci) {
                let bid = bv.building_idx;
                if bid >= n_buildings { continue; }
                let sb = &sampled_buildings[bid];
                let mut w = 0.0_f64;
                for (si, &(_pt, weight)) in sb.samples.iter().enumerate() {
                    if bv.sees(si) {
                        w += weight;
                    }
                }
                if w > 1e-12 {
                    cw[lp_idx].push((bid, w));
                }
            }
        }

        let mut problem = ProblemVariables::new();

        // x[c] ∈ [0, 1]: fraction of candidate c placed
        let x: Vec<Variable> = (0..lp_n_cands)
            .map(|_| problem.add(variable().min(0.0).max(1.0)))
            .collect();

        // y[b] ∈ [0, 1]: building b serviced?
        let y: Vec<Variable> = (0..n_buildings)
            .map(|_| problem.add(variable().min(0.0).max(1.0)))
            .collect();

        // Objective: maximize Σ y[b]
        let objective: Expression = y.iter().map(|&v| Expression::from(v)).sum::<Expression>();

        // Budget constraint: Σ x[c] ≤ k
        let budget: Expression = x.iter().map(|&v| Expression::from(v)).sum::<Expression>();

        let mut model = problem.maximise(objective).using(default_solver);
        model = model.with(budget.leq(k as f64));

        // Per-building coverage constraints:
        // Σ_c x[c] · cw[c][b]  ≥  τ · perimeter(b) · y[b]
        for bid in 0..n_buildings {
            let sb = &sampled_buildings[bid];
            if sb.perimeter < 1e-9 { continue; }
            let threshold = tau * sb.perimeter;

            let mut lhs = Expression::default();
            for lp_idx in 0..lp_n_cands {
                for &(b, w) in &cw[lp_idx] {
                    if b == bid {
                        lhs = lhs + w * x[lp_idx];
                    }
                }
            }
            model = model.with((lhs - threshold * y[bid]).geq(0.0));
        }

        info!("LP upper bound: {} vars ({} cands + {} blds), solving...",
            lp_n_cands + n_buildings, lp_n_cands, n_buildings);

        match model.solve() {
            Ok(solution) => {
                let bound: f64 = y.iter().map(|&v| solution.value(v)).sum();
                let bound_ceil = bound.ceil() as usize;
                let elapsed = start.elapsed().as_secs_f64();
                info!("LP upper bound: {:.2} (ceil={}) solved in {:.1}s",
                    bound, bound_ceil, elapsed);
                (bound_ceil, elapsed)
            }
            Err(e) => {
                info!("LP upper bound: solver failed: {:?}", e);
                (n_buildings, start.elapsed().as_secs_f64())
            }
        }
    }
}
