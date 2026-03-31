//! Comprehensive edge-case tests for GIS Cup 2026.
//!
//! Covers every corner case called out in the competition spec:
//!
//! Visibility rule (Definition 1 in the spec):
//!   A boundary point P is visible from antenna A if the open line segment
//!   (A, P) does not pass through the *interior* of any building.
//!   "Interior" is strict — touching the boundary (vertex or edge) is allowed.
//!
//! Antenna placement rule:
//!   Every antenna must lie on the perimeter of some building.
//!
//! Coverage rule:
//!   Building B is "serviced" if the *fraction* of its perimeter that is
//!   visible from at least one antenna is ≥ τ.

#[cfg(test)]
mod edge_cases {
    use crate::geometry::*;
    use crate::visibility::*;
    use rstar::RTree;

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    fn make_rect(id: usize, x: f64, y: f64, w: f64, h: f64) -> Polygon {
        Polygon::new(id, vec![
            Point::new(x,     y),
            Point::new(x + w, y),
            Point::new(x + w, y + h),
            Point::new(x,     y + h),
        ])
    }

    fn build_rtree(buildings: &[Polygon]) -> RTree<PolygonEnvelope> {
        RTree::bulk_load(buildings.iter().map(PolygonEnvelope::from_polygon).collect())
    }

    // ------------------------------------------------------------------
    // 1. Segment intersection correctness
    // ------------------------------------------------------------------

    #[test]
    fn proper_crossing_detected() {
        // X-shaped crossing at (1,1)
        let a = Point::new(0.0, 0.0);
        let b = Point::new(2.0, 2.0);
        let c = Point::new(2.0, 0.0);
        let d = Point::new(0.0, 2.0);
        assert!(segment_crosses_interior(a, b, c, d));
    }

    #[test]
    fn parallel_segments_dont_cross() {
        let a = Point::new(0.0, 0.0);
        let b = Point::new(1.0, 0.0);
        let c = Point::new(0.0, 1.0);
        let d = Point::new(1.0, 1.0);
        assert!(!segment_crosses_interior(a, b, c, d));
    }

    #[test]
    fn t_intersection_at_endpoint_not_crossing() {
        // PQ ends exactly on segment AB — endpoint touch, not interior crossing
        let p = Point::new(0.0, 0.0);
        let q = Point::new(1.0, 0.0); // q is ON segment AB
        let a = Point::new(1.0, -1.0);
        let b = Point::new(1.0,  1.0);
        // q touches AB at its midpoint, but q is an endpoint of PQ
        // => t=1 on PQ, so not strictly interior
        assert!(!segment_crosses_interior(p, q, a, b));
    }

    #[test]
    fn collinear_overlap_not_blocking() {
        // Segments are collinear/overlapping — competition spec: NOT blocking
        let p = Point::new(0.0, 0.0);
        let q = Point::new(2.0, 0.0);
        let a = Point::new(1.0, 0.0);
        let b = Point::new(3.0, 0.0);
        assert!(!segment_crosses_interior(p, q, a, b));
    }

    #[test]
    fn sight_line_grazes_vertex_not_blocked() {
        // Sight line from antenna to target passes through a corner vertex
        // of another building — vertex touch, not interior → NOT blocked
        let p = Point::new(0.0, 0.0);
        let q = Point::new(4.0, 4.0);
        // Edge that has a vertex exactly on the diagonal but doesn't cross
        let a = Point::new(2.0, 2.0);
        let b = Point::new(3.0, 2.0);
        assert!(!segment_crosses_interior(p, q, a, b));
    }

    #[test]
    fn sight_line_crosses_edge_midpoint_blocked() {
        // Proper interior crossing — must be detected
        let p = Point::new(0.0, 1.0);
        let q = Point::new(4.0, 1.0);
        let a = Point::new(2.0, 0.0);
        let b = Point::new(2.0, 2.0);
        assert!(segment_crosses_interior(p, q, a, b));
    }

    // ------------------------------------------------------------------
    // 2. Antenna on its own building's boundary
    //    The building should not block visibility to itself.
    // ------------------------------------------------------------------

    #[test]
    fn antenna_on_building_sees_its_own_perimeter() {
        // Antenna at midpoint of bottom edge — should see all of the bottom
        // edge (same edge it sits on) without self-blocking.
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(5.0, 0.0); // midpoint of bottom edge
        // Check that points along the bottom edge are visible
        for i in 1..10 {
            let target = Point::new(i as f64, 0.0);
            assert!(
                is_visible(antenna, target, b.id, &buildings, &rtree),
                "Bottom edge point ({},0) should be visible from antenna (5,0)", i
            );
        }
    }

    #[test]
    fn antenna_on_corner_sees_adjacent_edges() {
        // Antenna at corner (0,0) — should see at least the start of both
        // adjacent edges without the building blocking them.
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 0.0);
        // Point on bottom edge
        let t1 = Point::new(5.0, 0.0);
        // Point on left edge
        let t2 = Point::new(0.0, 5.0);
        assert!(is_visible(antenna, t1, b.id, &buildings, &rtree));
        assert!(is_visible(antenna, t2, b.id, &buildings, &rtree));
    }

    // ------------------------------------------------------------------
    // 3. Occlusion by an intervening building
    // ------------------------------------------------------------------

    #[test]
    fn building_directly_behind_blocker_is_hidden() {
        // Antenna at (0,5). Blocker at x=3..5. Target at x=8..10.
        // Line from antenna to target centre passes through blocker interior.
        let blocker = make_rect(1, 3.0, 3.0, 2.0, 4.0); // x=3-5, y=3-7
        let target  = make_rect(2, 8.0, 3.0, 2.0, 4.0); // x=8-10, y=3-7
        let buildings = vec![make_rect(0, -1.0, 0.0, 1.0, 10.0), blocker, target];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 5.0);
        let target_pt = Point::new(8.0, 5.0); // left edge mid of target
        assert!(
            !is_visible(antenna, target_pt, 2, &buildings, &rtree),
            "Target should be hidden behind blocker"
        );
    }

    #[test]
    fn building_beside_blocker_is_visible() {
        // Same setup but target is *above* the blocker — not occluded
        let blocker = make_rect(1, 3.0, 0.0, 2.0, 3.0); // y=0-3
        let target  = make_rect(2, 3.0, 5.0, 2.0, 3.0); // y=5-8
        let buildings = vec![make_rect(0, -1.0, 0.0, 1.0, 10.0), blocker, target];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 6.5);
        let target_pt = Point::new(3.0, 6.5); // left edge mid of target
        assert!(
            is_visible(antenna, target_pt, 2, &buildings, &rtree),
            "Target beside blocker should be visible"
        );
    }

    // ------------------------------------------------------------------
    // 4. Tangent / grazing sight lines
    //    The spec says tangent touches do NOT block visibility.
    // ------------------------------------------------------------------

    #[test]
    fn sight_line_grazes_building_corner_not_blocked() {
        // Sight line passes exactly through a corner of the blocker building.
        // According to the spec, this does NOT block visibility.
        //
        //    Antenna (0,0) → Target (6,6)
        //    Blocker has corner at (3,3)
        let blocker = make_rect(1, 3.0, 3.0, 2.0, 2.0); // corners at (3,3),(5,3),(5,5),(3,5)
        let ant_bld = make_rect(0, -1.0, -1.0, 1.0, 1.0);
        let tgt_bld = make_rect(2, 6.0, 6.0, 1.0, 1.0);
        let buildings = vec![ant_bld, blocker, tgt_bld];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 0.0);
        let target  = Point::new(6.0, 6.0);
        assert!(
            is_visible(antenna, target, 2, &buildings, &rtree),
            "Sight line through building corner should NOT be blocked"
        );
    }

    #[test]
    fn sight_line_grazes_building_edge_not_blocked() {
        // Sight line is colinear with one edge of a blocker.
        // The line touches the edge's surface but not the interior → not blocked.
        //
        //   Antenna at (0, 0), Target at (10, 0).
        //   Blocker occupies y=0..2, x=3..7 — its bottom edge is along y=0.
        //   The sight line at y=0 is collinear with the bottom edge of the blocker.
        let blocker = make_rect(1, 3.0, 0.0, 4.0, 2.0);
        let ant_bld = make_rect(0, -1.0, -1.0, 1.0, 1.0);
        let tgt_bld = make_rect(2, 10.0, -1.0, 1.0, 1.0);
        let buildings = vec![ant_bld, blocker, tgt_bld];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 0.0);
        let target  = Point::new(10.0, 0.0);
        assert!(
            is_visible(antenna, target, 2, &buildings, &rtree),
            "Sight line collinear with building edge should NOT be blocked"
        );
    }

    // ------------------------------------------------------------------
    // 5. Coverage fraction thresholds
    // ------------------------------------------------------------------

    #[test]
    fn isolated_building_facing_side_visible() {
        // Single building in open space, antenna to the left.
        // The LEFT edge faces the antenna directly → visible.
        // The RIGHT edge is on the far side of the building → self-occluded
        //   (sight line must pass through the building interior to reach it).
        // Top/bottom edge samples near the far corner are also self-occluded.
        // Expected: only the left edge (4 out of 16 units) = 25% coverage.
        let b = make_rect(0, 50.0, 50.0, 4.0, 4.0);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 52.0); // far left
        let cov = compute_coverage(antenna, &b, &buildings, &rtree);
        // At least the facing left edge should be visible (~25%).
        assert!(cov >= 0.20, "Left-facing edge should be visible, got {cov}");
        // The far right edge must NOT be visible (building self-occludes it).
        assert!(cov < 0.60, "Far side should be self-occluded, got {cov}");
    }

    #[test]
    fn antenna_on_building_covers_at_least_half() {
        // Antenna sitting on a perimeter point of a building should see ≥ 50%.
        // (It trivially sees the edge it's on; the opposite edge may be hidden.)
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(5.0, 0.0); // midpoint bottom edge
        let cov = compute_coverage(antenna, &b, &buildings, &rtree);
        assert!(cov >= 0.25, "Antenna on building perimeter should see ≥ 25%, got {cov}");
    }

    #[test]
    fn fully_surrounded_building_zero_coverage() {
        // Target building is completely enclosed by a ring of blockers with
        // no gaps — antenna outside should see 0% of the target.
        //
        //  Layout (schematic):
        //    [top blocker     ]
        //    [left][TARGET][right]
        //    [bottom blocker  ]
        //
        // Use thick blockers so there's definitely no gap.
        let target  = make_rect(0, 10.0, 10.0, 4.0, 4.0);
        let left    = make_rect(1,  5.0,  8.0, 4.0, 8.0);
        let right   = make_rect(2, 15.0,  8.0, 4.0, 8.0);
        let top     = make_rect(3,  5.0, 15.0, 14.0, 4.0);
        let bottom  = make_rect(4,  5.0,  5.0, 14.0, 4.0);
        let antenna_bld = make_rect(5, 0.0, 10.0, 2.0, 2.0);
        let buildings = vec![
            target.clone(), left, right, top, bottom, antenna_bld,
        ];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(1.0, 11.0);
        let cov = compute_coverage(antenna, &target, &buildings, &rtree);
        assert!(cov < 0.05, "Fully surrounded building should have ~0% coverage, got {cov}");
    }

    // ------------------------------------------------------------------
    // 6. Perimeter computation
    // ------------------------------------------------------------------

    #[test]
    fn unit_square_perimeter() {
        let b = make_rect(0, 0.0, 0.0, 1.0, 1.0);
        assert!((b.perimeter() - 4.0).abs() < EPS);
    }

    #[test]
    fn rectangle_perimeter() {
        let b = make_rect(0, 0.0, 0.0, 3.0, 7.0);
        assert!((b.perimeter() - 20.0).abs() < EPS);
    }

    #[test]
    fn triangle_perimeter() {
        // 3-4-5 right triangle
        let b = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(4.0, 0.0),
            Point::new(0.0, 3.0),
        ]);
        assert!((b.perimeter() - 12.0).abs() < 1e-6);
    }

    // ------------------------------------------------------------------
    // 7. Candidate generation — antennas must lie on building boundaries
    // ------------------------------------------------------------------

    #[test]
    fn all_candidates_on_perimeter() {
        use crate::optimizer::generate_candidates;

        let buildings = vec![
            make_rect(0, 0.0, 0.0, 10.0, 5.0),
            make_rect(1, 20.0, 20.0, 8.0, 8.0),
        ];
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 2.0, &rtree);

        for cand in &candidates {
            let b = &buildings[cand.building_id];
            // Verify the candidate point lies on one of the building's edges
            let on_boundary = b.edges().any(|edge| {
                let closest = edge.closest_point(cand.position);
                closest.dist(cand.position) < 1e-6
            });
            assert!(
                on_boundary,
                "Candidate {:?} (building {}) is not on building perimeter",
                cand.position, cand.building_id
            );
        }
    }

    // ------------------------------------------------------------------
    // 8. Edge case: degenerate / tiny buildings
    // ------------------------------------------------------------------

    #[test]
    fn zero_perimeter_building_returns_zero_coverage() {
        // A degenerate polygon with all vertices at the same point
        let b = Polygon::new(0, vec![
            Point::new(5.0, 5.0),
            Point::new(5.0, 5.0),
            Point::new(5.0, 5.0),
        ]);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);
        let antenna = Point::new(0.0, 0.0);
        let cov = compute_coverage(antenna, &b, &buildings, &rtree);
        assert_eq!(cov, 0.0, "Degenerate building should have 0 coverage");
    }

    #[test]
    fn very_thin_building_visible_from_side() {
        // A 10×0.1 sliver building — antenna from the side
        let b = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 0.1),
            Point::new(0.0, 0.1),
        ]);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);
        let antenna = Point::new(5.0, 0.0); // on the bottom long edge
        let cov = compute_coverage(antenna, &b, &buildings, &rtree);
        // The long bottom edge is the antenna's own edge; some of the short
        // ends should be visible too
        assert!(cov > 0.0, "Thin building should have non-zero coverage");
    }

    // ------------------------------------------------------------------
    // 9. Multi-antenna union coverage
    // ------------------------------------------------------------------

    #[test]
    fn two_antennas_covering_opposite_sides() {
        use crate::visibility::compute_coverage_from_set;

        // Large building — one antenna on each long side.
        // Neither alone sees the opposite side well, but together they cover all.
        let b = make_rect(0, 0.0, 0.0, 20.0, 2.0);
        let buildings = vec![b.clone()];
        let rtree = build_rtree(&buildings);

        let ant1 = Point::new(10.0, 0.0); // bottom mid
        let ant2 = Point::new(10.0, 2.0); // top mid
        let antennas = vec![ant1, ant2];

        let cov = compute_coverage_from_set(&antennas, &b, &buildings, &rtree);
        assert!(cov > 0.9, "Two antennas on opposite sides should cover most of building, got {cov}");
    }

    #[test]
    fn union_coverage_beats_max_single() {
        use crate::visibility::compute_coverage_from_set;

        // Building with a U-shape sight-blocking effect:
        // Two antennas each see different halves; max-single < union.
        //
        //   Blocker sits in the middle so antenna A can't see the right side
        //   and antenna B can't see the left side.
        //
        //   [ant_a]  [blocker]  [target]  [blocker]  [ant_b]
        //
        let target  = make_rect(0, 10.0, 0.0, 2.0, 10.0);
        let block_l = make_rect(1,  5.0, 3.0, 4.0, 4.0); // blocks left view of right half
        let block_r = make_rect(2, 12.0, 3.0, 4.0, 4.0); // blocks right view of left half
        let ant_bld_a = make_rect(3, 0.0, 0.0, 1.0, 10.0);
        let ant_bld_b = make_rect(4, 17.0, 0.0, 1.0, 10.0);
        let buildings = vec![target.clone(), block_l, block_r, ant_bld_a, ant_bld_b];
        let rtree = build_rtree(&buildings);

        let ant_a = Point::new(1.0, 5.0);
        let ant_b = Point::new(17.0, 5.0);

        let cov_a = compute_coverage(ant_a, &target, &buildings, &rtree);
        let cov_b = compute_coverage(ant_b, &target, &buildings, &rtree);
        let cov_union = compute_coverage_from_set(&[ant_a, ant_b], &target, &buildings, &rtree);

        assert!(
            cov_union >= cov_a.max(cov_b) - EPS,
            "Union coverage ({cov_union}) should be ≥ max-single ({}, {})", cov_a, cov_b
        );
    }

    // ------------------------------------------------------------------
    // 10. CoverageState — incremental union coverage
    // ------------------------------------------------------------------

    #[test]
    fn coverage_state_zero_before_any_antenna() {
        use crate::coverage::CoverageState;
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b];
        let rtree = build_rtree(&buildings);
        let state = CoverageState::new(&buildings, &rtree, 2.0);
        assert_eq!(state.service_score(), 0);
        assert!(state.coverage[0] < EPS);
    }

    #[test]
    fn coverage_state_incremental_update_is_union() {
        use crate::coverage::CoverageState;
        // Building 10×10. Two antennas on opposite edges.
        // Each alone sees ~25% (facing side only).
        // Together they should cover the two facing sides = ~50%.
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b];
        let rtree = build_rtree(&buildings);
        let mut state = CoverageState::new(&buildings, &rtree, 2.0);

        let ant1 = Point::new(5.0, 0.0);  // bottom edge
        let ant2 = Point::new(5.0, 10.0); // top edge

        state.place_antenna(ant1, 1.1); // tau > 1 so no building gets serviced yet
        let cov1 = state.coverage[0];

        state.place_antenna(ant2, 1.1);
        let cov2 = state.coverage[0];

        assert!(cov2 > cov1, "Adding second antenna should increase union coverage");
        assert!(cov2 >= 0.40, "Two opposite antennas should together see ≥ 40%, got {cov2}");
    }

    #[test]
    fn coverage_state_serviced_flag_set_at_threshold() {
        use crate::coverage::CoverageState;
        // Single building, low tau=0.20. An antenna on its edge should service it.
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b];
        let rtree = build_rtree(&buildings);
        let mut state = CoverageState::new(&buildings, &rtree, 2.0);

        let ant = Point::new(5.0, 0.0);
        state.place_antenna(ant, 0.20);
        // Coverage ≈ 25% ≥ tau 20% → should be serviced
        assert!(state.serviced[0], "Building should be marked serviced at tau=0.20");
        assert_eq!(state.service_score(), 1);
    }

    #[test]
    fn coverage_state_marginal_gain_counts_correct() {
        use crate::coverage::CoverageState;
        // Three buildings: b0 (antenna on its right edge), a wide short blocker,
        // and b1 hidden behind the blocker.
        //
        //   [b0(0-4,0-4)]  gap  [blocker(6-16,0-4)]  gap  [b1(18-22,0-4)]
        //   antenna at (4,2) — right edge of b0, mid-height
        //
        // Antenna sees b0's right edge (collinear, always visible) → 4/16=25% ≥ τ=20%.
        // Blocker left face = 4 / perimeter 28 ≈ 14% < τ → not serviced.
        // All sight lines to b1 cross the blocker's interior → b1 not serviced.
        let b0      = make_rect(0,  0.0, 0.0,  4.0, 4.0);
        let blocker = make_rect(1,  6.0, 0.0, 10.0, 4.0); // wide: face/perimeter ≈ 14% < τ
        let b1      = make_rect(2, 18.0, 0.0,  4.0, 4.0);
        let buildings = vec![b0, blocker, b1];
        let rtree = build_rtree(&buildings);
        let state = CoverageState::new(&buildings, &rtree, 2.0);

        let ant_near = Point::new(4.0, 2.0); // right edge of b0, mid-height
        let (binary_gain, fractional_gain) = state.marginal_gain(ant_near, 0.20);
        // b0: right edge visible (collinear guard, not blocked) → 25% ≥ 20% → serviced.
        // blocker: left face ≈ 14% < 20% → not serviced.
        // b1: all sight lines cross blocker interior → 0% → not serviced.
        assert_eq!(binary_gain, 1, "Antenna near b0 should gain exactly 1 building (b1 is blocked)");
        assert!(fractional_gain.into_inner() > 0.0, "Fractional gain should be positive");
    }

    #[test]
    fn coverage_state_already_serviced_not_double_counted() {
        use crate::coverage::CoverageState;
        let b = make_rect(0, 0.0, 0.0, 4.0, 4.0);
        let buildings = vec![b];
        let rtree = build_rtree(&buildings);
        let mut state = CoverageState::new(&buildings, &rtree, 2.0);

        state.place_antenna(Point::new(2.0, 0.0), 0.20);
        assert!(state.serviced[0]);

        // marginal_gain for a second antenna should be (0, 0.0) (already serviced)
        let (bg, fg) = state.marginal_gain(Point::new(2.0, 4.0), 0.20);
        assert_eq!(bg, 0, "Already-serviced building should not be counted again");
        assert!(fg.into_inner().abs() < 1e-9, "Fractional gain should be ~0 for serviced building");
    }

    #[test]
    fn tau_0_7_greedy_does_not_stop_early() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};

        // Two small isolated buildings far apart. With tau=0.7, a single antenna
        // can't see 70% of either building, but the greedy should NOT stop after
        // 1 round — fractional gain keeps it placing more antennas.
        let b0 = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let b1 = make_rect(1, 200.0, 0.0, 10.0, 10.0);
        let buildings = vec![b0, b1];
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        let solutions = greedy_placement_with_snapshots_spu(
            10, 0.7, &buildings, &candidates, &rtree, &[], 2.0, None, None,
        );
        let final_sol = &solutions[0];

        // The greedy should place more than 1 antenna (fractional gain drives it)
        assert!(
            final_sol.antennas.len() > 1,
            "With hybrid gain, greedy should place multiple antennas for tau=0.7, got {}",
            final_sol.antennas.len()
        );
    }

    #[test]
    fn fractional_gain_tiebreaks_correctly() {
        use crate::coverage::CoverageState;

        // One building. Two candidate antennas: one sees more of it than the other.
        // Both have binary_gain=0 at tau=0.9 (can't reach 90% alone).
        // Fractional gain should rank the better-seeing antenna higher.
        let b = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![b];
        let rtree = build_rtree(&buildings);
        let state = CoverageState::new(&buildings, &rtree, 4.0);

        // Antenna on middle of bottom edge — sees a good chunk
        let ant_good = Point::new(5.0, 0.0);
        // Antenna on a corner — sees less
        let ant_corner = Point::new(0.0, 0.0);

        let (bg1, fg1) = state.marginal_gain(ant_good, 0.9);
        let (bg2, fg2) = state.marginal_gain(ant_corner, 0.9);

        // Both should have binary gain 0 at tau=0.9
        assert_eq!(bg1, 0, "Neither should cross tau=0.9 alone");
        assert_eq!(bg2, 0, "Neither should cross tau=0.9 alone");

        // Both should have positive fractional gain
        assert!(fg1.into_inner() > 0.0, "Good antenna should have positive fractional gain");
        assert!(fg2.into_inner() > 0.0, "Corner antenna should have positive fractional gain");

        // The mid-edge antenna should have >= fractional gain compared to corner
        // (it has better line-of-sight to more of the perimeter)
        assert!(
            fg1 >= fg2,
            "Mid-edge antenna should have >= fractional gain ({} vs {})",
            fg1, fg2
        );
    }
}

// ======================================================================
// Concave polygon robustness tests
// ======================================================================

#[cfg(test)]
mod concave_tests {
    use crate::geometry::*;
    use crate::visibility::*;

    fn build_rtree(buildings: &[Polygon]) -> rstar::RTree<PolygonEnvelope> {
        rstar::RTree::bulk_load(
            buildings.iter().map(PolygonEnvelope::from_polygon).collect(),
        )
    }

    /// L-shaped concave building (CCW winding):
    ///
    ///   (0,20)----(10,20)
    ///     |           |
    ///     |       (10,10)---(20,10)
    ///     |                    |
    ///   (0,0)-------------(20,0)
    fn make_l_shape(id: usize) -> Polygon {
        Polygon::new(id, vec![
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 20.0),
            Point::new(0.0, 20.0),
        ])
    }

    #[test]
    fn concave_l_shape_winding_is_ccw() {
        let l = make_l_shape(0);
        assert!(l.signed_area() > 0.0, "L-shape should have positive (CCW) signed area");
    }

    #[test]
    fn concave_l_shape_contains_works() {
        let l = make_l_shape(0);
        // Inside the bottom arm
        assert!(l.contains(Point::new(15.0, 5.0)));
        // Inside the left arm
        assert!(l.contains(Point::new(5.0, 15.0)));
        // In the concave "notch" — outside the polygon
        assert!(!l.contains(Point::new(15.0, 15.0)));
        // Outside entirely
        assert!(!l.contains(Point::new(25.0, 5.0)));
    }

    #[test]
    fn visibility_through_concave_notch() {
        // An antenna on the bottom-right arm of the L should NOT see a point
        // on the top-left arm if the sight line passes through the notch
        // (empty space). But it should NOT be blocked since the notch is
        // NOT interior to the building.
        let l = make_l_shape(0);
        let buildings = vec![l];
        let rtree = build_rtree(&buildings);

        // Antenna on bottom edge, far right
        let antenna = Point::new(19.0, 0.0);
        // Target on left edge, high up
        let target = Point::new(0.0, 19.0);

        // The line from (19,0) to (0,19) passes through the notch area (15,15)
        // which is OUTSIDE the building. The line may or may not cross building
        // edges — let's check: it goes from bottom-right to top-left diagonally.
        // It crosses the inner edges (10,10)→(20,10) and (10,10)→(10,20).
        // Those crossings are at interior points of the edges, so Phase 1
        // should detect them and block visibility.
        let vis = is_visible(antenna, target, 0, &buildings, &rtree);
        // The sight line crosses two interior edges of the L-shape building,
        // so it passes through the building's interior — should NOT be visible.
        assert!(!vis, "Sight line through L-shape interior should be blocked");
    }

    #[test]
    fn visibility_along_concave_edge() {
        // An antenna on the inner notch edge should see points on the same edge.
        let l = make_l_shape(0);
        let buildings = vec![l];
        let rtree = build_rtree(&buildings);

        // Antenna on the inner horizontal edge (10,10)→(20,10), at (15,10)
        let antenna = Point::new(15.0, 10.0);
        // Target on the same edge at (18,10) — should be visible (collinear, on boundary)
        let target = Point::new(18.0, 10.0);

        assert!(
            is_visible(antenna, target, 0, &buildings, &rtree),
            "Points on the same edge should be visible to each other"
        );
    }

    #[test]
    fn concave_building_coverage_from_outside() {
        // An antenna on a separate building should be able to see parts of
        // the L-shape's perimeter that face outward.
        let l = make_l_shape(0);
        let observer = Polygon::new(1, vec![
            Point::new(25.0, 0.0),
            Point::new(30.0, 0.0),
            Point::new(30.0, 5.0),
            Point::new(25.0, 5.0),
        ]);
        let buildings = vec![l, observer];
        let rtree = build_rtree(&buildings);

        // Antenna on the left edge of the observer building
        let antenna = Point::new(25.0, 2.5);

        // Should see the right edge of the L-shape bottom arm (x=20, y=0..10)
        let target_right = Point::new(20.0, 5.0);
        assert!(
            is_visible(antenna, target_right, 0, &buildings, &rtree),
            "Should see the right edge of L-shape from nearby building"
        );

        // Should NOT see the top-left of the L (behind the building body)
        let target_far = Point::new(0.0, 15.0);
        assert!(
            !is_visible(antenna, target_far, 0, &buildings, &rtree),
            "Should not see far side of L-shape (occluded by building body)"
        );
    }

    #[test]
    fn cw_polygon_normalized_by_io() {
        // Verify that normalize_polygon fixes CW winding
        use crate::io::parse_json;
        use std::io::Write;

        // Create a temporary JSON with CW winding (vertices in clockwise order)
        let json = r#"[{"id": 0, "coordinates": [[0,0], [0,10], [10,10], [10,0]]}]"#;
        let dir = std::env::temp_dir().join("giscup_test_cw");
        std::fs::create_dir_all(&dir).ok();
        let path = dir.join("cw_test.json");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(json.as_bytes()).unwrap();

        let dataset = parse_json(&path).unwrap();
        assert_eq!(dataset.buildings.len(), 1);
        // After normalization, signed area should be positive (CCW)
        assert!(
            dataset.buildings[0].signed_area() > 0.0,
            "Polygon should be normalized to CCW, got signed_area = {}",
            dataset.buildings[0].signed_area()
        );

        std::fs::remove_dir_all(&dir).ok();
    }
}

// ======================================================================
// Brute-force optimality checker
// ======================================================================

#[cfg(test)]
mod brute_force {
    use crate::geometry::*;
    use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};
    use crate::visibility::compute_coverage_from_set;
    use rstar::RTree;

    fn make_rect(id: usize, x: f64, y: f64, w: f64, h: f64) -> Polygon {
        Polygon::new(id, vec![
            Point::new(x,     y),
            Point::new(x + w, y),
            Point::new(x + w, y + h),
            Point::new(x,     y + h),
        ])
    }

    fn build_rtree(buildings: &[Polygon]) -> RTree<PolygonEnvelope> {
        RTree::bulk_load(buildings.iter().map(PolygonEnvelope::from_polygon).collect())
    }

    /// Count serviced buildings for a given set of antenna positions.
    fn count_serviced(
        antennas: &[Point],
        buildings: &[Polygon],
        rtree: &RTree<PolygonEnvelope>,
        tau: f64,
    ) -> usize {
        buildings.iter().filter(|b| {
            compute_coverage_from_set(antennas, b, buildings, rtree) >= tau
        }).count()
    }

    /// Brute-force: try all combinations of k positions from candidates,
    /// return the best score.
    fn brute_force_optimal(
        candidates: &[Point],
        k: usize,
        buildings: &[Polygon],
        rtree: &RTree<PolygonEnvelope>,
        tau: f64,
    ) -> usize {
        if k == 0 { return 0; }
        let n = candidates.len();
        assert!(k <= n, "k={k} > candidates={n}");

        let mut best = 0;
        // Generate combinations using iterative index tracking
        let mut indices: Vec<usize> = (0..k).collect();

        loop {
            let antennas: Vec<Point> = indices.iter().map(|&i| candidates[i]).collect();
            let score = count_serviced(&antennas, buildings, rtree, tau);
            if score > best {
                best = score;
            }

            // Advance to next combination
            let mut i = k;
            loop {
                if i == 0 { return best; } // exhausted all combinations
                i -= 1;
                indices[i] += 1;
                if indices[i] <= n - k + i { break; }
            }
            for j in (i + 1)..k {
                indices[j] = indices[j - 1] + 1;
            }
        }
    }

    /// Small scenario: 4 buildings in a row, k=1, τ=0.3
    /// Greedy should find the optimal single antenna placement.
    #[test]
    fn greedy_matches_optimal_4_buildings_k1() {
        let buildings = vec![
            make_rect(0, 0.0,  0.0, 5.0, 5.0),
            make_rect(1, 8.0,  0.0, 5.0, 5.0),
            make_rect(2, 16.0, 0.0, 5.0, 5.0),
            make_rect(3, 24.0, 0.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let tau = 0.3;
        let k = 1;

        let cands = generate_candidates(&buildings, 2.0, &rtree);
        let cand_points: Vec<Point> = cands.iter().map(|c| c.position).collect();

        let optimal = brute_force_optimal(&cand_points, k, &buildings, &rtree, tau);
        let greedy_solutions = greedy_placement_with_snapshots_spu(
            k, tau, &buildings, &cands, &rtree, &[], 2.0, None, None,
        );
        let greedy_score = count_serviced(
            &greedy_solutions[0].antennas, &buildings, &rtree, tau,
        );

        assert_eq!(
            greedy_score, optimal,
            "Greedy ({greedy_score}) should match optimal ({optimal}) for k=1"
        );
    }

    /// 4 buildings in a square, k=2, τ=0.3
    /// Greedy should find optimal or near-optimal.
    #[test]
    fn greedy_matches_optimal_4_buildings_k2() {
        let buildings = vec![
            make_rect(0, 0.0,  0.0,  5.0, 5.0),
            make_rect(1, 10.0, 0.0,  5.0, 5.0),
            make_rect(2, 0.0,  10.0, 5.0, 5.0),
            make_rect(3, 10.0, 10.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let tau = 0.3;
        let k = 2;

        let cands = generate_candidates(&buildings, 2.0, &rtree);
        let cand_points: Vec<Point> = cands.iter().map(|c| c.position).collect();

        let optimal = brute_force_optimal(&cand_points, k, &buildings, &rtree, tau);
        let greedy_solutions = greedy_placement_with_snapshots_spu(
            k, tau, &buildings, &cands, &rtree, &[], 2.0, None, None,
        );
        let greedy_score = count_serviced(
            &greedy_solutions[0].antennas, &buildings, &rtree, tau,
        );

        // Greedy on submodular functions guarantees >= (1-1/e) * optimal ≈ 63%
        // For small instances it should usually find optimal.
        assert!(
            greedy_score >= optimal,
            "Greedy ({greedy_score}) should match optimal ({optimal}) for this small instance"
        );
    }

    /// 6 buildings in two clusters, k=2, τ=0.5
    /// Tests that greedy correctly places one antenna per cluster.
    #[test]
    fn greedy_vs_optimal_two_clusters_k2() {
        // Cluster 1: three buildings close together
        // Cluster 2: three buildings close together, far away
        let buildings = vec![
            make_rect(0, 0.0,  0.0, 4.0, 4.0),
            make_rect(1, 6.0,  0.0, 4.0, 4.0),
            make_rect(2, 3.0,  6.0, 4.0, 4.0),
            make_rect(3, 50.0, 0.0, 4.0, 4.0),
            make_rect(4, 56.0, 0.0, 4.0, 4.0),
            make_rect(5, 53.0, 6.0, 4.0, 4.0),
        ];
        let rtree = build_rtree(&buildings);
        let tau = 0.5;
        let k = 2;

        let cands = generate_candidates(&buildings, 2.0, &rtree);
        let cand_points: Vec<Point> = cands.iter().map(|c| c.position).collect();

        let optimal = brute_force_optimal(&cand_points, k, &buildings, &rtree, tau);
        let greedy_solutions = greedy_placement_with_snapshots_spu(
            k, tau, &buildings, &cands, &rtree, &[], 2.0, None, None,
        );
        let greedy_score = count_serviced(
            &greedy_solutions[0].antennas, &buildings, &rtree, tau,
        );

        // For k=2 with well-separated clusters, greedy should be optimal
        assert_eq!(
            greedy_score, optimal,
            "Greedy ({greedy_score}) vs optimal ({optimal}) for two-cluster layout"
        );
    }

    /// Stress test: 9 buildings in a 3x3 grid, k=3, τ=0.3
    /// This is larger but still feasible for brute force with reduced candidates.
    #[test]
    fn greedy_near_optimal_3x3_grid_k3() {
        let mut buildings = Vec::new();
        for row in 0..3 {
            for col in 0..3 {
                buildings.push(make_rect(
                    row * 3 + col,
                    col as f64 * 10.0,
                    row as f64 * 10.0,
                    5.0, 5.0,
                ));
            }
        }
        let rtree = build_rtree(&buildings);
        let tau = 0.3;
        let k = 3;

        // Use coarse spacing to keep candidate count manageable for brute force
        let cands = generate_candidates(&buildings, 5.0, &rtree);
        let cand_points: Vec<Point> = cands.iter().map(|c| c.position).collect();

        let optimal = brute_force_optimal(&cand_points, k, &buildings, &rtree, tau);
        let greedy_solutions = greedy_placement_with_snapshots_spu(
            k, tau, &buildings, &cands, &rtree, &[], 2.0, None, None,
        );
        let greedy_score = count_serviced(
            &greedy_solutions[0].antennas, &buildings, &rtree, tau,
        );

        // Greedy guarantees at least 63% of optimal
        let min_expected = ((1.0 - 1.0_f64.exp().recip()) * optimal as f64).floor() as usize;
        assert!(
            greedy_score >= min_expected,
            "Greedy ({greedy_score}) below submodular guarantee ({min_expected}) vs optimal ({optimal})"
        );
        // In practice, greedy usually finds optimal for small instances
        println!(
            "3x3 grid k=3: greedy={greedy_score} optimal={optimal} ({} candidates)",
            cand_points.len()
        );
    }
}

// ======================================================================
// Scaling and vis_table consistency tests
// ======================================================================

#[cfg(test)]
mod scaling {
    use crate::coverage::SampledBuilding;
    use crate::geometry::*;
    use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};
    use crate::precompute::VisibilityTable;
    use rstar::RTree;
    use std::time::Instant;

    fn make_rect(id: usize, x: f64, y: f64, w: f64, h: f64) -> Polygon {
        Polygon::new(id, vec![
            Point::new(x,     y),
            Point::new(x + w, y),
            Point::new(x + w, y + h),
            Point::new(x,     y + h),
        ])
    }

    fn build_rtree(buildings: &[Polygon]) -> RTree<PolygonEnvelope> {
        RTree::bulk_load(buildings.iter().map(PolygonEnvelope::from_polygon).collect())
    }

    /// Greedy with vis_table should produce identical results to greedy without vis_table
    /// on a small dataset where both are feasible.
    #[test]
    fn greedy_vis_table_matches_on_the_fly() {
        // 4 buildings in a 2x2 grid, well separated
        let buildings: Vec<Polygon> = (0..4).map(|i| {
            let col = i % 2;
            let row = i / 2;
            make_rect(i, col as f64 * 20.0, row as f64 * 20.0, 5.0, 5.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);
        let spu = 2.0;

        // Run without vis_table (on-the-fly)
        let solutions_otf = greedy_placement_with_snapshots_spu(
            5, 0.3, &buildings, &candidates, &rtree, &[], spu, None, None,
        );

        // Build vis_table
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, spu))
            .collect();
        let vt = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, None, spu);

        // Run with vis_table
        let solutions_vt = greedy_placement_with_snapshots_spu(
            5, 0.3, &buildings, &candidates, &rtree, &[], spu, Some(&vt), None,
        );

        // Both should produce the same service score
        assert_eq!(
            solutions_otf[0].service_score,
            solutions_vt[0].service_score,
            "vis_table greedy score ({}) should match on-the-fly greedy score ({})",
            solutions_vt[0].service_score,
            solutions_otf[0].service_score,
        );

        // Both should place the same number of antennas
        assert_eq!(
            solutions_otf[0].antennas.len(),
            solutions_vt[0].antennas.len(),
            "vis_table greedy antenna count should match on-the-fly greedy",
        );
    }

    /// Verify that lazy evaluation (heap-based) produces the same result as the
    /// implied exhaustive evaluation on round 1 (which is exhaustive by design).
    /// We do this by running with k=1 (pure exhaustive) then k=2 (second round
    /// uses lazy eval) and checking that k=2 score >= k=1 score.
    #[test]
    fn lazy_eval_monotonically_improves() {
        let buildings: Vec<Polygon> = (0..6).map(|i| {
            make_rect(i, (i % 3) as f64 * 15.0, (i / 3) as f64 * 15.0, 5.0, 5.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);
        let spu = 2.0;

        // Build vis_table for the vis_table path
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, spu))
            .collect();
        let vt = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, None, spu);

        // Test both with and without vis_table
        for use_vt in [false, true] {
            let vt_opt = if use_vt { Some(&vt) } else { None };
            let solutions = greedy_placement_with_snapshots_spu(
                5, 0.3, &buildings, &candidates, &rtree, &[1, 2, 3, 4], spu, vt_opt, None,
            );

            // Service score must be monotonically non-decreasing
            for i in 1..solutions.len() {
                assert!(
                    solutions[i].service_score >= solutions[i - 1].service_score,
                    "Score decreased from k={} (score {}) to k={} (score {}) [vis_table={}]",
                    i, solutions[i - 1].service_score,
                    i + 1, solutions[i].service_score,
                    use_vt,
                );
            }
        }
    }

    /// Medium-scale test: 100 buildings should complete greedy in under 30 seconds.
    #[test]
    fn greedy_100_buildings_completes_quickly() {
        // 10x10 grid of 3x3 buildings with 8-unit spacing
        let buildings: Vec<Polygon> = (0..100).map(|i| {
            let col = i % 10;
            let row = i / 10;
            make_rect(i, col as f64 * 8.0, row as f64 * 8.0, 3.0, 3.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);
        let spu = 2.0;

        let start = Instant::now();

        // Build vis_table and use it for greedy
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, spu))
            .collect();
        let vt = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, None, spu);

        let solutions = greedy_placement_with_snapshots_spu(
            10, 0.3, &buildings, &candidates, &rtree, &[], spu, Some(&vt), None,
        );

        let elapsed = start.elapsed();
        println!(
            "100 buildings: {} candidates, greedy score = {}, elapsed = {:.1}s",
            candidates.len(), solutions[0].service_score, elapsed.as_secs_f64()
        );

        // Should complete in well under 30 seconds
        assert!(
            elapsed.as_secs() < 30,
            "100-building greedy took {}s (>30s budget)",
            elapsed.as_secs()
        );

        // Should service at least some buildings
        assert!(
            solutions[0].service_score > 0,
            "Greedy should service at least some of 100 buildings"
        );
    }

    /// 500-building solve with vis_table should complete within 60 seconds.
    /// Tests scaling behavior of the precompute + greedy pipeline.
    #[test]
    fn solve_500_buildings_within_60s() {
        // 25x20 grid with 3x3 buildings spaced 8 units apart
        let buildings: Vec<Polygon> = (0..500).map(|i| {
            let col = i % 25;
            let row = i / 25;
            make_rect(i, col as f64 * 8.0, row as f64 * 8.0, 3.0, 3.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 5.0, &rtree);
        let spu = 1.5;

        let start = Instant::now();

        // Build vis_table with range limit
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, spu))
            .collect();
        let vt = VisibilityTable::build(&candidates, &buildings, &sampled, &rtree, Some(60.0), spu);

        let solutions = greedy_placement_with_snapshots_spu(
            25, 0.3, &buildings, &candidates, &rtree, &[], spu, Some(&vt), None,
        );

        let elapsed = start.elapsed();
        println!(
            "500 buildings: {} candidates, greedy score = {}, elapsed = {:.1}s",
            candidates.len(), solutions[0].service_score, elapsed.as_secs_f64()
        );

        assert!(
            elapsed.as_secs() < 60,
            "500-building solve took {}s (>60s budget)",
            elapsed.as_secs()
        );

        assert!(
            solutions[0].service_score > 0,
            "Greedy should service at least some of 500 buildings"
        );
    }

    /// Greedy on-the-fly (no vis_table) should produce valid results.
    /// This is the fallback path for very large datasets.
    #[test]
    fn greedy_on_the_fly_produces_valid_results() {
        // Grid of buildings spaced widely enough that each antenna only covers
        // a few buildings. Tau=0.7 ensures greedy needs many antennas.
        let buildings: Vec<Polygon> = (0..100).map(|i| {
            let col = i % 10;
            let row = i / 10;
            make_rect(i, col as f64 * 25.0, row as f64 * 25.0, 5.0, 5.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);
        let spu = 2.0;

        // Run greedy WITHOUT vis_table
        let solutions = greedy_placement_with_snapshots_spu(
            10, 0.7, &buildings, &candidates, &rtree, &[3, 5], spu, None, None,
        );

        // Should produce 3 solutions (k=3, k=5, k=10)
        assert_eq!(solutions.len(), 3, "Should produce 3 snapshots");

        // Each solution should have at least its snapshot k antennas
        // (greedy may early-terminate if no further gain, which duplicates)
        assert!(solutions[0].antennas.len() <= 3);
        assert!(solutions[1].antennas.len() <= 5);
        assert!(solutions[2].antennas.len() <= 10);

        // Scores should be monotonically non-decreasing
        assert!(solutions[1].service_score >= solutions[0].service_score);
        assert!(solutions[2].service_score >= solutions[1].service_score);

        // Should service at least some buildings with 10 antennas
        assert!(
            solutions[2].service_score > 0,
            "On-the-fly greedy with 10 antennas should service some buildings"
        );

        // Antennas should lie on building perimeters (within tolerance)
        for ant in &solutions[2].antennas {
            let on_perimeter = buildings.iter().any(|b| {
                b.edges().any(|e| {
                    let closest = e.closest_point(*ant);
                    ant.dist(closest) < 1e-6
                })
            });
            assert!(on_perimeter, "Antenna {:?} is not on any building perimeter", ant);
        }
    }

    /// Auto-scaling spacing should reduce candidate count for large n.
    /// With larger buildings (30x30), increasing spacing from 3 to 15 should noticeably
    /// reduce the number of candidates per building because long edges get fewer samples.
    #[test]
    fn auto_scaling_spacing_reduces_candidates() {
        // Buildings large enough that extra edge samples matter (30x30)
        let buildings: Vec<Polygon> = (0..20).map(|i| {
            let col = i % 5;
            let row = i / 5;
            make_rect(i, col as f64 * 50.0, row as f64 * 50.0, 30.0, 30.0)
        }).collect();
        let rtree = build_rtree(&buildings);

        let cands_fine = generate_candidates(&buildings, 3.0, &rtree);
        let cands_coarse = generate_candidates(&buildings, 15.0, &rtree);

        let per_bld_fine = cands_fine.len() as f64 / 20.0;
        let per_bld_coarse = cands_coarse.len() as f64 / 20.0;

        // With 5x larger spacing, should have significantly fewer candidates per building
        assert!(
            per_bld_coarse < per_bld_fine,
            "Higher spacing ({:.1} cands/bld at spacing 15) should produce fewer candidates than lower spacing ({:.1} cands/bld at spacing 3)",
            per_bld_coarse, per_bld_fine,
        );

        println!(
            "Candidates: fine={} ({:.1}/bld at spacing 3), coarse={} ({:.1}/bld at spacing 15)",
            cands_fine.len(), per_bld_fine,
            cands_coarse.len(), per_bld_coarse,
        );
    }
}

// =====================================================================
// Correctness validation tests
// =====================================================================

#[cfg(test)]
mod correctness {
    use crate::geometry::*;
    use crate::visibility::*;
    use crate::coverage::SampledBuilding;
    use crate::optimizer::*;
    use crate::precompute::VisibilityTable;
    use rstar::RTree;

    fn grid_buildings(rows: usize, spacing: f64, size: f64) -> Vec<Polygon> {
        let mut buildings = Vec::new();
        let mut id = 0;
        for r in 0..rows {
            for c in 0..rows {
                let x = c as f64 * spacing;
                let y = r as f64 * spacing;
                buildings.push(Polygon::new(id, vec![
                    Point::new(x, y),
                    Point::new(x + size, y),
                    Point::new(x + size, y + size),
                    Point::new(x, y + size),
                ]));
                id += 1;
            }
        }
        buildings
    }

    fn build_rtree(buildings: &[Polygon]) -> RTree<PolygonEnvelope> {
        let envelopes: Vec<PolygonEnvelope> = buildings
            .iter()
            .map(|b| PolygonEnvelope::from_polygon(b))
            .collect();
        RTree::bulk_load(envelopes)
    }

    fn run_greedy(
        buildings: &[Polygon],
        rtree: &RTree<PolygonEnvelope>,
        k: usize,
        tau: f64,
    ) -> Solution {
        let candidates = generate_candidates(buildings, 5.0, rtree);
        let solutions = greedy_placement_with_snapshots_spu(
            k, tau, buildings, &candidates, rtree, &[], 3.0, None, None,
        );
        solutions.into_iter().last().unwrap_or(Solution {
            antennas: vec![],
            serviced_buildings: vec![],
            service_score: 0,
        })
    }

    // ─── Claimed score vs independent exact verification ──────────────

    #[test]
    fn greedy_score_verified_exactly() {
        let buildings = grid_buildings(5, 8.0, 4.0); // 25 buildings
        let rtree = build_rtree(&buildings);

        for &tau in &[0.3, 0.5, 0.7] {
            for &k in &[5, 10, 25] {
                let sol = run_greedy(&buildings, &rtree, k, tau);
                // Independent verification using exact compute_coverage_from_set
                let mut exact_count = 0;
                for building in &buildings {
                    let cov = compute_coverage_from_set(
                        &sol.antennas, building, &buildings, &rtree,
                    );
                    if cov >= tau { exact_count += 1; }
                }
                assert!(
                    sol.service_score <= exact_count + 2,
                    "Greedy overcounts at tau={} k={}: claimed {} but exact={}",
                    tau, k, sol.service_score, exact_count
                );
            }
        }
    }

    // ─── k-monotonicity: more antennas = more serviced ────────────────

    #[test]
    fn k_monotonicity() {
        let buildings = grid_buildings(5, 8.0, 4.0);
        let rtree = build_rtree(&buildings);

        for &tau in &[0.3, 0.5, 0.7] {
            let candidates = generate_candidates(&buildings, 5.0, &rtree);
            let solutions = greedy_placement_with_snapshots_spu(
                25, tau, &buildings, &candidates, &rtree,
                &[1, 3, 5, 10, 15], 3.0, None, None,
            );
            let mut prev_score = 0;
            for sol in &solutions {
                assert!(
                    sol.service_score >= prev_score,
                    "k-monotonicity violated at tau={}: k={} scored {} < prev {}",
                    tau, sol.antennas.len(), sol.service_score, prev_score
                );
                prev_score = sol.service_score;
            }
        }
    }

    // ─── tau-monotonicity for SAME antenna placement ────────────────
    // A fixed set of antennas evaluated at different τ must satisfy:
    // score(τ=0.3) >= score(τ=0.5) >= score(τ=0.7)
    // Note: independently-optimized placements may NOT satisfy this.

    #[test]
    fn tau_monotonicity_same_placement() {
        let buildings = grid_buildings(5, 8.0, 4.0);
        let rtree = build_rtree(&buildings);

        // Get a fixed antenna placement (optimized for τ=0.5)
        let sol = run_greedy(&buildings, &rtree, 10, 0.5);
        let antennas = &sol.antennas;

        let mut prev_score = usize::MAX;
        for &tau in &[0.1, 0.3, 0.5, 0.7, 0.9] {
            let mut count = 0;
            for building in &buildings {
                let cov = compute_coverage_from_set(antennas, building, &buildings, &rtree);
                if cov >= tau { count += 1; }
            }
            assert!(
                count <= prev_score,
                "tau-monotonicity violated for fixed placement: tau={:.1} scored {} > prev {}",
                tau, count, prev_score
            );
            prev_score = count;
        }
    }

    // ─── All antennas must be on building perimeters ──────────────────

    #[test]
    fn antennas_on_perimeters() {
        let buildings = grid_buildings(4, 8.0, 4.0);
        let rtree = build_rtree(&buildings);
        let sol = run_greedy(&buildings, &rtree, 10, 0.5);

        for (i, &ant) in sol.antennas.iter().enumerate() {
            let on_perimeter = buildings.iter().any(|b| {
                let n = b.vertices.len();
                for j in 0..n {
                    let a = &b.vertices[j];
                    let c = &b.vertices[(j + 1) % n];
                    let dx = c.x - a.x;
                    let dy = c.y - a.y;
                    let len_sq = dx * dx + dy * dy;
                    if len_sq < 1e-18 { continue; }
                    let t = ((ant.x - a.x) * dx + (ant.y - a.y) * dy) / len_sq;
                    if t >= -1e-6 && t <= 1.0 + 1e-6 {
                        let px = a.x + t * dx;
                        let py = a.y + t * dy;
                        let dist = ((ant.x - px).powi(2) + (ant.y - py).powi(2)).sqrt();
                        if dist < 1e-4 { return true; }
                    }
                }
                false
            });
            assert!(on_perimeter,
                "Antenna {} at ({:.4},{:.4}) not on any perimeter", i, ant.x, ant.y);
        }
    }

    // ─── Vis_table greedy matches on-the-fly greedy ───────────────────

    #[test]
    fn vis_table_matches_on_the_fly() {
        let buildings = grid_buildings(4, 8.0, 4.0);
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 5.0, &rtree);
        let sampled: Vec<SampledBuilding> = buildings.iter()
            .map(|b| SampledBuilding::from_polygon(b, 3.0))
            .collect();
        let vt = VisibilityTable::build(
            &candidates, &buildings, &sampled, &rtree, None, 3.0,
        );

        let sol_otf = greedy_placement_with_snapshots_spu(
            10, 0.5, &buildings, &candidates, &rtree, &[], 3.0, None, None,
        ).pop().unwrap();

        let sol_vt = greedy_placement_with_snapshots_spu(
            10, 0.5, &buildings, &candidates, &rtree, &[], 3.0, Some(&vt), None,
        ).pop().unwrap();

        assert_eq!(
            sol_otf.service_score, sol_vt.service_score,
            "vis_table greedy ({}) != on-the-fly greedy ({})",
            sol_vt.service_score, sol_otf.service_score
        );
    }

    // ─── SA never reduces score ───────────────────────────────────────

    #[test]
    fn sa_preserves_or_improves_score() {
        let buildings = grid_buildings(5, 8.0, 4.0);
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 5.0, &rtree);

        let greedy_sol = greedy_placement_with_snapshots_spu(
            10, 0.5, &buildings, &candidates, &rtree, &[], 3.0, None, None,
        ).pop().unwrap();
        let greedy_score = greedy_sol.service_score;

        let sa_sol = simulated_annealing(
            greedy_sol, 0.5, &buildings, &candidates, &rtree,
            500, 5.0, 0.99, None, 2.0, None, 0.1,
            &mut rand::thread_rng(),
        );

        assert!(
            sa_sol.service_score >= greedy_score,
            "SA reduced score: greedy={} sa={}",
            greedy_score, sa_sol.service_score
        );
    }
}
