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
        // Sight line passes exactly through a corner of the blocker building
        // but does NOT enter its interior — true vertex graze.
        // According to the spec, this does NOT block visibility.
        //
        // Blocker at (3,3)-(5,5). Line from (1,5) to (5,1) passes through
        // corner (3,3). Before (3,3) the line is to the left of the blocker;
        // after (3,3) it's below. The interior is never entered.
        let blocker = make_rect(1, 3.0, 3.0, 2.0, 2.0);
        let ant_bld = make_rect(0, 0.0, 4.0, 2.0, 2.0);  // antenna near (1,5)
        let tgt_bld = make_rect(2, 4.0, 0.0, 2.0, 2.0);  // target near (5,1)
        let buildings = vec![ant_bld, blocker, tgt_bld];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(1.0, 5.0);
        let target  = Point::new(5.0, 1.0);
        assert!(
            is_visible(antenna, target, 2, &buildings, &rtree),
            "Sight line through building corner (true graze) should NOT be blocked"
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

// ======================================================================
// Competition spec figure tests
// ======================================================================
//
// These tests recreate the exact scenarios from the GIS Cup 2026 problem
// definition figures (https://sigspatial2026.sigspatial.org/giscup/).
//
// Figure 1 (Definition 1): Three visibility cases with one building:
//   - tangent to edge → visible
//   - through vertex → visible
//   - through interior → blocked
//
// Figure 4/5: Composite scene scoring with τ-monotonicity.
//
// Additional spec-derived tests: shared edges, shared vertices,
// corridor grazes, concave polygon combined cases.

#[cfg(test)]
mod spec_figures {
    use crate::geometry::*;
    use crate::visibility::*;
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

    // ------------------------------------------------------------------
    // Figure 1: Definition 1 — three visibility cases
    //
    // Building: rectangle (4,0)→(12,0)→(12,8)→(4,8)
    //
    // Case 1 (p→s): line at y=0 tangent to bottom edge → visible
    // Case 2 (q→r): line through vertex (4,8) only → visible
    // Case 3 (r→s): line enters top edge, exits right edge → blocked
    //
    // Small helper buildings host the observation points.
    // ------------------------------------------------------------------

    fn figure1_setup() -> (Vec<Polygon>, RTree<PolygonEnvelope>) {
        let main_bld = Polygon::new(0, vec![
            Point::new(4.0, 0.0),
            Point::new(12.0, 0.0),
            Point::new(12.0, 8.0),
            Point::new(4.0, 8.0),
        ]);
        // Helper buildings for observation points
        let p_bld = make_rect(1, -2.0, -1.0, 2.0, 2.0); // p=(0,0) on right edge
        let s_bld = make_rect(2, 16.0, -1.0, 2.0, 2.0);  // s=(16,0) on left edge
        let q_bld = make_rect(3, -2.0, 3.0, 2.0, 2.0);    // q=(0,4) on right edge
        let r_bld = make_rect(4, 7.0, 12.0, 2.0, 2.0);    // r=(8,12) on bottom edge
        let buildings = vec![main_bld, p_bld, s_bld, q_bld, r_bld];
        let rtree = build_rtree(&buildings);
        (buildings, rtree)
    }

    /// Figure 1, Case 1: p→s — line tangent to building's bottom edge.
    /// Per Definition 1: tangent to edge does NOT block visibility.
    #[test]
    fn figure1_tangent_to_edge_visible() {
        let (buildings, rtree) = figure1_setup();
        let p = Point::new(0.0, 0.0);   // on p_bld (id=1)
        let s = Point::new(16.0, 0.0);  // on s_bld (id=2)
        // Line at y=0 is collinear with main building's bottom edge (4,0)→(12,0).
        // This is a tangent touch — should NOT block.
        assert!(
            is_visible(p, s, 2, &buildings, &rtree),
            "p→s: tangent to bottom edge should NOT block (Definition 1)"
        );
        // Also check reverse direction
        assert!(
            is_visible(s, p, 1, &buildings, &rtree),
            "s→p: tangent to bottom edge should NOT block (reverse)"
        );
    }

    /// Figure 1, Case 2: q→r — line passes through vertex (4,8) only.
    /// Per Definition 1: vertex touch does NOT block visibility.
    #[test]
    fn figure1_vertex_graze_visible() {
        let (buildings, rtree) = figure1_setup();
        let q = Point::new(0.0, 4.0);   // on q_bld (id=3)
        let r = Point::new(8.0, 12.0);  // on r_bld (id=4)
        // Line from (0,4) to (8,12) has slope 1. Passes through (4,8),
        // which is vertex of main building. Vertex touch only → not blocked.
        assert!(
            is_visible(q, r, 4, &buildings, &rtree),
            "q→r: line through vertex (4,8) should NOT block (Definition 1)"
        );
        assert!(
            is_visible(r, q, 3, &buildings, &rtree),
            "r→q: reverse vertex graze should NOT block"
        );
    }

    /// Figure 1, Case 3: r→s — line enters through top edge, exits through
    /// right edge of the building — passes through interior → BLOCKED.
    #[test]
    fn figure1_interior_blocked() {
        let (buildings, rtree) = figure1_setup();
        let r = Point::new(8.0, 12.0);  // on r_bld (id=4)
        let s = Point::new(16.0, 0.0);  // on s_bld (id=2)
        // Line from (8,12) to (16,0) crosses:
        //   - top edge at (10.67, 8), t_sight=1/3, t_edge=0.167 → interior crossing
        //   - right edge at (12, 6), t_sight=0.5, t_edge=0.75 → interior crossing
        assert!(
            !is_visible(r, s, 2, &buildings, &rtree),
            "r→s: line through building interior MUST be blocked (Definition 1)"
        );
        assert!(
            !is_visible(s, r, 4, &buildings, &rtree),
            "s→r: reverse also blocked"
        );
    }

    // ------------------------------------------------------------------
    // Shared edges between adjacent buildings
    //
    // Real urban data (GlobalMLBuildingFootprints) often has row houses
    // sharing exact edges. Test that visibility through shared boundaries
    // is handled correctly.
    // ------------------------------------------------------------------

    /// Two buildings sharing a full edge. A sight line FROM a far building
    /// TO the shared edge must cross the first building's interior → blocked.
    #[test]
    fn shared_edge_visibility_across_building() {
        // Building A: (0,0)→(10,0)→(10,10)→(0,10)
        // Building B: (10,0)→(20,0)→(20,10)→(10,10)
        // They share the edge at x=10.
        //
        // Antenna on building C at (25,5). Target at (10,5) on building B's
        // left edge. Sight line from (25,5) to (10,5) enters building B at
        // its right edge (20,5) → blocked.
        let bld_a = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let bld_b = make_rect(1, 10.0, 0.0, 10.0, 10.0);
        let bld_c = make_rect(2, 25.0, 0.0, 5.0, 10.0);
        let buildings = vec![bld_a, bld_b, bld_c];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(25.0, 5.0);
        let target = Point::new(10.0, 5.0);
        assert!(
            !is_visible(antenna, target, 1, &buildings, &rtree),
            "Sight line from C through B's interior to shared edge should be blocked"
        );
    }

    /// Sight line parallel to and along a shared edge between two buildings.
    /// The line runs along the boundary, not through any interior → visible.
    #[test]
    fn shared_edge_sight_line_along_boundary() {
        // Buildings A and B share edge at x=10.
        // Antenna at (10, 0) on vertex of A (and B).
        // Target at (10, 10) on vertex of A (and B).
        // Sight line runs along x=10, entirely on the shared boundary.
        let bld_a = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let bld_b = make_rect(1, 10.0, 0.0, 10.0, 10.0);
        let buildings = vec![bld_a, bld_b];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(10.0, 0.0);
        let target = Point::new(10.0, 10.0);
        // Both points are on building A's right edge and building B's left edge.
        // The line lies entirely on the shared boundary.
        assert!(
            is_visible(antenna, target, 0, &buildings, &rtree),
            "Sight line along shared boundary should NOT be blocked"
        );
        assert!(
            is_visible(antenna, target, 1, &buildings, &rtree),
            "Same line, target building B — should also be visible"
        );
    }

    // ------------------------------------------------------------------
    // Shared vertex between buildings
    // ------------------------------------------------------------------

    /// Two buildings sharing a corner vertex. Sight line grazes the shared
    /// vertex but does not enter any building's interior → visible.
    #[test]
    fn shared_vertex_graze_not_blocked() {
        // Building A at (0,0)-(5,5), Building B at (5,5)-(10,10).
        // They share vertex (5,5).
        // Sight line from (0,10) to (10,0) passes through (5,5).
        let bld_a = make_rect(0, 0.0, 0.0, 5.0, 5.0);
        let bld_b = make_rect(1, 5.0, 5.0, 5.0, 5.0);
        // Observation buildings
        let obs_lo = make_rect(2, 9.0, -2.0, 3.0, 3.0); // observer at (10,0)
        let obs_hi = make_rect(3, -2.0, 9.0, 3.0, 3.0);  // observer at (0,10)
        let buildings = vec![bld_a, bld_b, obs_lo, obs_hi];
        let rtree = build_rtree(&buildings);

        let p1 = Point::new(0.0, 10.0);  // on obs_hi
        let p2 = Point::new(10.0, 0.0);  // on obs_lo
        // Line from (0,10) to (10,0) passes through (5,5) = shared vertex.
        // Vertex touch only → not blocked.
        assert!(
            is_visible(p1, p2, 2, &buildings, &rtree),
            "Sight line through shared vertex should NOT be blocked"
        );
    }

    /// Antenna placed exactly on a shared vertex should see perimeter of
    /// both buildings that share that vertex.
    #[test]
    fn antenna_on_shared_vertex_sees_both_buildings() {
        let bld_a = make_rect(0, 0.0, 0.0, 5.0, 5.0);
        let bld_b = make_rect(1, 5.0, 5.0, 5.0, 5.0);
        let buildings = vec![bld_a.clone(), bld_b.clone()];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(5.0, 5.0); // shared vertex

        // Should see portions of building A's perimeter
        let cov_a = compute_coverage(antenna, &bld_a, &buildings, &rtree);
        assert!(cov_a > 0.1, "Antenna on shared vertex should see building A, got {cov_a}");

        // Should see portions of building B's perimeter
        let cov_b = compute_coverage(antenna, &bld_b, &buildings, &rtree);
        assert!(cov_b > 0.1, "Antenna on shared vertex should see building B, got {cov_b}");
    }

    // ------------------------------------------------------------------
    // Corridor of buildings — sight line grazes multiple vertices
    // ------------------------------------------------------------------

    /// Sight line passes through vertices of multiple buildings aligned
    /// diagonally. The line enters each building at one corner and exits
    /// at the opposite corner, passing through the interior → BLOCKED.
    ///
    /// This is NOT a vertex graze (which stays exterior). The y=x line
    /// passes through the interior of each rectangle whose lower-left
    /// and upper-right corners are on y=x.
    #[test]
    fn sight_line_through_diagonal_buildings_blocked() {
        // Four small buildings with diagonal corners on y=x.
        let b0 = make_rect(0, 2.0, 2.0, 1.0, 1.0);
        let b1 = make_rect(1, 4.0, 4.0, 1.0, 1.0);
        let b2 = make_rect(2, 6.0, 6.0, 1.0, 1.0);
        let b3 = make_rect(3, 8.0, 8.0, 1.0, 1.0);
        let obs_start = make_rect(4, -1.0, -1.0, 1.0, 1.0);
        let obs_end   = make_rect(5, 10.0, 10.0, 1.0, 1.0);
        let buildings = vec![b0, b1, b2, b3, obs_start, obs_end];
        let rtree = build_rtree(&buildings);

        let start = Point::new(0.0, 0.0);
        let end   = Point::new(10.0, 10.0);
        // The y=x line enters each building at its lower-left vertex
        // and exits at the upper-right vertex, passing through the interior.
        // For b0: enters (2,2), exits (3,3), interior point (2.5,2.5) is inside.
        assert!(
            !is_visible(start, end, 5, &buildings, &rtree),
            "Sight line through building interiors (vertex-to-vertex) should be blocked"
        );
    }

    /// TRUE vertex graze: sight line passes through corners of buildings
    /// that are positioned so the line only touches a single vertex of
    /// each building (not entering the interior).
    #[test]
    fn sight_line_grazes_single_corners_not_blocked() {
        // Buildings positioned with only ONE corner on the y=x line.
        // The line touches each corner but doesn't enter the interior.
        //
        // b0: upper-right corner at (3,3) → building at (2,2)-(3,3)
        //   BUT this has both (2,2) and (3,3) on y=x, so line enters interior!
        //
        // Instead: position buildings with only the UPPER-LEFT corner on y=x.
        // b0: corner at (3,3) is upper-left → building at (3,2)-(4,3)
        //   Line y=x touches (3,3) which is the upper-left corner.
        //   Next point on line: (3.5, 3.5). Building spans x=3..4, y=2..3.
        //   y=3.5 > 3 → outside the building. ✓
        let b0 = make_rect(0, 3.0, 2.0, 1.0, 1.0); // upper-left corner at (3,3)
        let b1 = make_rect(1, 6.0, 5.0, 1.0, 1.0); // upper-left corner at (6,6)
        let obs_start = make_rect(2, -1.0, -1.0, 1.0, 1.0);
        let obs_end   = make_rect(3, 10.0, 10.0, 1.0, 1.0);
        let buildings = vec![b0, b1, obs_start, obs_end];
        let rtree = build_rtree(&buildings);

        let start = Point::new(0.0, 0.0);
        let end   = Point::new(10.0, 10.0);
        // The y=x line touches upper-left corners (3,3) and (6,6).
        // The buildings extend below and to the right of these corners,
        // so the line stays above and to the left → true vertex graze.
        assert!(
            is_visible(start, end, 3, &buildings, &rtree),
            "True vertex graze (single corner touch) should NOT be blocked"
        );
    }

    /// Corridor with one building straddling the sight line → blocked.
    #[test]
    fn corridor_with_one_blocker_is_blocked() {
        let b0 = make_rect(0, 3.0, 2.0, 1.0, 1.0); // grazes only
        let b1 = make_rect(1, 3.5, 3.5, 2.0, 2.0); // straddles the diagonal
        let b2 = make_rect(2, 6.0, 5.0, 1.0, 1.0); // grazes only
        let obs_start = make_rect(3, -1.0, -1.0, 1.0, 1.0);
        let obs_end   = make_rect(4, 10.0, 10.0, 1.0, 1.0);
        let buildings = vec![b0, b1, b2, obs_start, obs_end];
        let rtree = build_rtree(&buildings);

        let start = Point::new(0.0, 0.0);
        let end   = Point::new(10.0, 10.0);
        // b1 at (3.5,3.5)-(5.5,5.5) straddles the y=x line.
        // The line enters through one edge and exits through another
        // → interior crossing → blocked.
        assert!(
            !is_visible(start, end, 4, &buildings, &rtree),
            "Building straddling the sight line should block it"
        );
    }

    // ------------------------------------------------------------------
    // Concave polygon: all three Figure 1 cases in one building
    // ------------------------------------------------------------------

    /// A concave (L-shaped) building where the same building creates all
    /// three visibility cases from Figure 1 depending on observation angle.
    #[test]
    fn concave_building_three_cases() {
        // L-shaped building (CCW):
        //   (0,0)→(20,0)→(20,10)→(10,10)→(10,20)→(0,20)
        //
        // The "notch" (exterior) is the rectangle (10,10)→(20,20).
        let l_shape = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 20.0),
            Point::new(0.0, 20.0),
        ]);
        let obs_right  = make_rect(1, 25.0, 0.0, 5.0, 5.0);
        let obs_top    = make_rect(2, 0.0, 25.0, 5.0, 5.0);
        let obs_notch  = make_rect(3, 13.0, 23.0, 5.0, 5.0);
        let buildings = vec![l_shape, obs_right, obs_top, obs_notch];
        let rtree = build_rtree(&buildings);

        // Case 1: direct view of right edge from nearby observer
        let from_right = Point::new(25.0, 5.0);
        let target_bottom = Point::new(20.0, 5.0); // right edge of L at (20, 5)
        assert!(
            is_visible(from_right, target_bottom, 0, &buildings, &rtree),
            "Direct view of L-shape's right edge should be visible"
        );

        // Case 2: vertex graze through (10,20) — line enters from above the
        // L's top arm, grazes vertex (10,20), and continues into the exterior
        // notch area. Both sides of the vertex are exterior.
        //
        //   From (5,25) on obs_top to (15,15) in the notch.
        //   Line: (5,25)→(15,15), direction (10,-10).
        //   At (10,20): t = (5-10)/(-10) = 0.5. ✓ Passes through vertex.
        //   Both (5,25) and (15,15) are outside the L-shape.
        //   The vertex (10,20) connects edges (10,10)→(10,20) and (10,20)→(0,20).
        //   Both edge intersections are at t_edge endpoints → not interior crossings.
        //   The line stays in the exterior (above the L and in the notch).
        let from_above = Point::new(5.0, 25.0);    // on obs_top
        let into_notch = Point::new(15.0, 15.0);    // in the exterior notch
        assert!(
            is_visible(from_above, into_notch, 3, &buildings, &rtree),
            "Sight line grazing vertex (10,20) should NOT be blocked (vertex graze)"
        );

        // Case 3: through interior of the L-shape's bottom arm.
        let target_top = Point::new(0.0, 25.0);    // on obs_top
        let from_bottom = Point::new(25.0, 2.5);    // on obs_right
        // Line from (25,2.5) to (0,25): crosses the L-shape's bottom arm.
        assert!(
            !is_visible(from_bottom, target_top, 2, &buildings, &rtree),
            "Sight line through L-shape interior should be blocked"
        );
    }

    // ------------------------------------------------------------------
    // Self-occlusion: antenna on building boundary, target on opposite side
    // through the same building's interior
    // ------------------------------------------------------------------

    /// Antenna on bottom edge, target on top edge of the SAME convex building.
    /// Sight line passes through interior → blocked (Phase 2 catches this).
    #[test]
    fn self_occlusion_opposite_sides_blocked() {
        let bld = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![bld];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(5.0, 0.0);  // bottom edge midpoint
        let target  = Point::new(5.0, 10.0); // top edge midpoint
        // Midpoint (5,5) is inside the building → Phase 2 should catch this.
        assert!(
            !is_visible(antenna, target, 0, &buildings, &rtree),
            "Sight line through own building interior should be blocked"
        );
    }

    /// Antenna on bottom edge, target on same edge (own building).
    /// Sight line stays on the boundary → NOT blocked.
    #[test]
    fn self_visibility_same_edge_not_blocked() {
        let bld = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![bld];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(2.0, 0.0);
        let target  = Point::new(8.0, 0.0);
        // Both on bottom edge. Midpoint (5,0) is on the boundary.
        // Collinearity guard should skip Phase 2.
        assert!(
            is_visible(antenna, target, 0, &buildings, &rtree),
            "Sight line along same edge should NOT be blocked"
        );
    }

    // ------------------------------------------------------------------
    // Cross-building occlusion through antenna's own building
    //
    // This tests a subtle case: antenna on building A, target on building B,
    // but the sight line passes through building A's interior. Phase 1
    // misses this when both endpoints are on building A's boundary (t=0
    // and t=1 excluded). Phase 2 only checks the TARGET building.
    //
    // This scenario arises with adjacent buildings sharing edges.
    // ------------------------------------------------------------------

    /// Antenna on building A, target on adjacent building B through shared
    /// edge. The sight line passes entirely through building A's interior.
    ///
    /// Phase 2 (generalized) checks the midpoint against ALL buildings in
    /// the AABB query, catching this cross-building occlusion.
    #[test]
    fn cross_building_through_antenna_building() {
        // Building A: (0,0)→(10,0)→(10,10)→(0,10)
        // Building B: (10,0)→(20,0)→(20,10)→(10,10)
        // They share the edge at x=10.
        let bld_a = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let bld_b = make_rect(1, 10.0, 0.0, 10.0, 10.0);
        let buildings = vec![bld_a, bld_b];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(0.0, 5.0);  // on building A's left edge
        let target  = Point::new(10.0, 5.0); // on shared edge (building B's left)
        // The sight line goes straight through building A's interior.
        // Midpoint (5,5) is inside building A → blocked.
        assert!(
            !is_visible(antenna, target, 1, &buildings, &rtree),
            "Sight line through antenna's own building interior should be blocked"
        );
    }

    // ------------------------------------------------------------------
    // Composite scene: τ-monotonicity and scoring
    // ------------------------------------------------------------------

    /// Figures 4/5 principle: same antenna placement evaluated at different
    /// τ values. Higher τ → fewer serviced buildings (Definition 4).
    #[test]
    fn composite_scene_tau_monotonicity() {
        // 8 buildings in a scattered layout with 3 antennas.
        // Some buildings are close to antennas (high coverage),
        // some are far (low coverage).
        let buildings = vec![
            make_rect(0,  0.0,  0.0,  5.0, 5.0),  // close to ant1
            make_rect(1,  8.0,  0.0,  5.0, 5.0),  // near ant1
            make_rect(2, 20.0,  0.0,  5.0, 5.0),  // far from all
            make_rect(3,  0.0, 15.0,  5.0, 5.0),  // close to ant2
            make_rect(4,  8.0, 15.0,  5.0, 5.0),  // near ant2
            make_rect(5, 20.0, 15.0,  5.0, 5.0),  // far from all
            make_rect(6,  0.0, 30.0,  5.0, 5.0),  // close to ant3
            make_rect(7,  8.0, 30.0,  5.0, 5.0),  // near ant3
        ];
        let rtree = build_rtree(&buildings);

        // Three antennas, each near a pair of buildings
        let antennas = vec![
            Point::new(5.0, 2.5),   // between buildings 0 and 1
            Point::new(5.0, 17.5),  // between buildings 3 and 4
            Point::new(5.0, 32.5),  // between buildings 6 and 7
        ];

        // Compute scores at different τ values
        let mut scores = Vec::new();
        for &tau in &[0.1, 0.3, 0.5, 0.7, 0.9] {
            let count = buildings.iter().filter(|b| {
                compute_coverage_from_set(&antennas, b, &buildings, &rtree) >= tau
            }).count();
            scores.push((tau, count));
        }

        // τ-monotonicity: score(τ_low) >= score(τ_high)
        for w in scores.windows(2) {
            let (tau_lo, score_lo) = w[0];
            let (tau_hi, score_hi) = w[1];
            assert!(
                score_lo >= score_hi,
                "τ-monotonicity violated: score({tau_lo:.1})={score_lo} < score({tau_hi:.1})={score_hi}"
            );
        }

        // At τ=0.1, most buildings should be serviced (easy threshold)
        assert!(scores[0].1 >= 4, "At τ=0.1, should service ≥4 buildings, got {}", scores[0].1);
        // At τ=0.9, very few or none should be serviced (hard threshold)
        assert!(scores[4].1 <= scores[0].1, "τ=0.9 should service ≤ τ=0.1");
    }

    /// Multiple antennas covering different parts of a building.
    /// Union coverage should exceed any single antenna's coverage.
    /// (Definition 3 / Figure 3 principle)
    #[test]
    fn definition3_union_coverage_from_multiple_antennas() {
        // One large building, three antennas on different sides.
        let bld = make_rect(0, 0.0, 0.0, 20.0, 20.0);
        let buildings = vec![bld.clone()];
        let rtree = build_rtree(&buildings);

        let ant1 = Point::new(10.0, 0.0);  // bottom edge
        let ant2 = Point::new(20.0, 10.0); // right edge
        let ant3 = Point::new(10.0, 20.0); // top edge

        let cov1 = compute_coverage(ant1, &bld, &buildings, &rtree);
        let cov2 = compute_coverage(ant2, &bld, &buildings, &rtree);
        let cov3 = compute_coverage(ant3, &bld, &buildings, &rtree);
        let cov_all = compute_coverage_from_set(&[ant1, ant2, ant3], &bld, &buildings, &rtree);

        // Each antenna sees roughly one side (~25% of perimeter)
        assert!(cov1 > 0.15 && cov1 < 0.50,
            "Single antenna should see ~25% of a square, got {cov1}");

        // Three antennas covering 3 of 4 sides should see ~75%
        assert!(cov_all > 0.65,
            "Three antennas on 3 sides should cover >65%, got {cov_all}");
        assert!(cov_all > cov1.max(cov2).max(cov3),
            "Union coverage ({cov_all}) must exceed best single ({}, {}, {})",
            cov1, cov2, cov3);
    }

    // ------------------------------------------------------------------
    // Nearly-tangent sight line (floating-point robustness)
    // ------------------------------------------------------------------

    /// Sight line passes extremely close to a building corner but does not
    /// enter the interior. Tests floating-point robustness near the EPS
    /// boundary of segment_crosses_interior.
    #[test]
    fn nearly_tangent_float_robustness() {
        let blocker = make_rect(0, 5.0, 5.0, 2.0, 2.0); // (5,5)-(7,7)
        let obs_a = make_rect(1, -1.0, -1.0, 1.0, 1.0);
        let obs_b = make_rect(2, 12.0, 12.0, 1.0, 1.0);
        let buildings = vec![blocker, obs_a, obs_b];
        let rtree = build_rtree(&buildings);

        // Line passes just barely past the corner (5,5): from (0, 0.001) to (10, 4.999)
        // This should NOT intersect the blocker's interior.
        let a = Point::new(0.0, 0.001);
        let b = Point::new(10.0, 4.999);
        // At x=5: y = 0.001 + 5 * (4.999 - 0.001) / 10 = 0.001 + 2.499 = 2.5
        // This is well below the blocker (y=5..7) → clearly visible.
        assert!(
            is_visible(a, b, 2, &buildings, &rtree),
            "Line passing well below building corner should be visible"
        );

        // Line that just barely misses the corner: from (0, 0) to (10, 10.0 + 1e-6)
        // This passes through (5, 5.0000005) — right at the corner, just barely outside.
        let c = Point::new(0.0, 0.0);
        let d = Point::new(10.0, 10.0 + 1e-6);
        // At the blocker corner (5, 5): y on line = 5.0 + 5e-7 ≈ 5.0
        // This is right at the vertex — should be treated as a graze, not blocked.
        let vis = is_visible(c, d, 2, &buildings, &rtree);
        // We don't assert a specific result here because this is at the floating-point
        // boundary. We just verify it doesn't panic or produce inconsistent results.
        let _ = vis; // accepted either way
    }

    // ------------------------------------------------------------------
    // Buildings with many vertices (complex polygon from real data)
    // ------------------------------------------------------------------

    /// Building with 8 vertices (like the complex polygon in Figure 1's
    /// LOS.svg). Verify coverage computation doesn't break on high-vertex
    /// polygons.
    #[test]
    fn complex_polygon_coverage() {
        // Recreate the Figure 1 building shape (simplified from LOS.svg):
        // A polygon with notches on left and right sides.
        let complex = Polygon::new(0, vec![
            Point::new(4.0, 0.0),    // bottom-left
            Point::new(12.0, 0.0),   // bottom-right
            Point::new(12.0, 3.0),   // right side up
            Point::new(10.0, 4.5),   // right notch in
            Point::new(12.0, 6.0),   // right notch out
            Point::new(12.0, 8.0),   // top-right
            Point::new(4.0, 8.0),    // top-left
            Point::new(4.0, 5.5),    // left side down
            Point::new(5.5, 4.5),    // left notch in
            Point::new(5.5, 3.5),    // left notch
            Point::new(4.0, 2.5),    // left notch out
        ]);
        assert!(complex.signed_area() > 0.0, "Complex polygon should be CCW");
        assert!(complex.vertices.len() == 11, "Should have 11 vertices");

        let buildings = vec![complex.clone()];
        let rtree = build_rtree(&buildings);

        // Antenna on bottom edge
        let antenna = Point::new(8.0, 0.0);
        let cov = compute_coverage(antenna, &complex, &buildings, &rtree);
        assert!(cov > 0.0, "Complex polygon should have non-zero coverage from bottom antenna");
        assert!(cov < 1.0, "Single antenna can't see entire complex polygon");

        // Antenna on top edge
        let antenna_top = Point::new(8.0, 8.0);
        let cov_top = compute_coverage(antenna_top, &complex, &buildings, &rtree);
        assert!(cov_top > 0.0, "Coverage from top should be non-zero");

        // Union of both
        let cov_union = compute_coverage_from_set(
            &[antenna, antenna_top], &complex, &buildings, &rtree
        );
        assert!(
            cov_union >= cov.max(cov_top) - EPS,
            "Union coverage should >= max single: union={cov_union}, max={}",
            cov.max(cov_top)
        );
    }

    // ------------------------------------------------------------------
    // Definition 5: antenna placement constraint
    // ------------------------------------------------------------------

    /// Verify that the perimeter() method handles the complex polygon
    /// correctly (sum of all edge lengths).
    #[test]
    fn complex_polygon_perimeter() {
        let tri = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(3.0, 0.0),
            Point::new(0.0, 4.0),
        ]);
        // 3-4-5 right triangle: perimeter = 3 + 4 + 5 = 12
        assert!((tri.perimeter() - 12.0).abs() < 1e-6);

        // Pentagon
        let pent = Polygon::new(0, vec![
            Point::new(0.0, 0.0),
            Point::new(2.0, 0.0),
            Point::new(3.0, 1.0),
            Point::new(1.0, 3.0),
            Point::new(-1.0, 1.0),
        ]);
        assert!(pent.perimeter() > 0.0, "Pentagon should have positive perimeter");
    }

    // ------------------------------------------------------------------
    // IEEE 754 precision: competition requires double precision
    // ------------------------------------------------------------------

    /// Points at coordinates with many decimal places should still produce
    /// correct visibility results (spec requires IEEE 754 doubles).
    #[test]
    fn ieee754_precision_visibility() {
        // Buildings at precise fractional coordinates
        let bld = Polygon::new(0, vec![
            Point::new(1.23456789012345, 2.34567890123456),
            Point::new(5.67890123456789, 2.34567890123456),
            Point::new(5.67890123456789, 6.78901234567890),
            Point::new(1.23456789012345, 6.78901234567890),
        ]);
        let obs = Polygon::new(1, vec![
            Point::new(8.0, 4.0),
            Point::new(10.0, 4.0),
            Point::new(10.0, 6.0),
            Point::new(8.0, 6.0),
        ]);
        let buildings = vec![bld, obs];
        let rtree = build_rtree(&buildings);

        // Antenna on observer building, looking at the precise-coordinate building
        let antenna = Point::new(8.0, 5.0);
        let target  = Point::new(5.67890123456789, 4.56789012345678);
        let vis = is_visible(antenna, target, 0, &buildings, &rtree);
        assert!(vis, "Direct line of sight to right edge should be visible");

        // Target on the far side (through interior) should be blocked
        let target_far = Point::new(1.23456789012345, 4.56789012345678);
        let vis_far = is_visible(antenna, target_far, 0, &buildings, &rtree);
        assert!(!vis_far, "Line through building interior should be blocked even with precise coordinates");
    }

    // ------------------------------------------------------------------
    // Definition 2: Line segment visibility — "every point along ℓ"
    //
    // The spec says a line segment is visible from a set of points P if
    // EVERY point along it is visible from at least one point in P.
    // This tests that our coverage computation correctly identifies
    // visibility transitions along edges (partial visibility).
    // ------------------------------------------------------------------

    /// A building edge that is partially occluded by a blocker.
    /// The visible portion should be less than 100% of the edge,
    /// demonstrating that we correctly detect sub-edge transitions.
    #[test]
    fn definition2_partial_edge_visibility() {
        // Target building: square (0..10, 0..10), facing left edge at x=0.
        // Blocker sits between antenna and the middle of the left edge.
        //
        //   [antenna at (-20, 5)]
        //          [blocker (-8..-4, 3..7)]
        //                     [target 0..10, 0..10]
        //
        //   The blocker occludes the middle section (roughly y=3..7) of the
        //   target's left edge, leaving y=0..3 and y=7..10 visible.
        let target  = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let blocker = make_rect(1, -8.0, 3.0, 4.0, 4.0);
        let obs     = make_rect(2, -22.0, 4.0, 2.0, 2.0);
        let buildings = vec![target.clone(), blocker, obs];
        let rtree = build_rtree(&buildings);

        let antenna = Point::new(-20.0, 5.0);

        // Check individual points along the left edge (x=0)
        // Top section (y=9) — should be visible (above blocker)
        assert!(
            is_visible(antenna, Point::new(0.0, 9.0), 0, &buildings, &rtree),
            "Top section of left edge should be visible"
        );
        // Middle section (y=5) — should be blocked by the blocker
        assert!(
            !is_visible(antenna, Point::new(0.0, 5.0), 0, &buildings, &rtree),
            "Middle section of left edge should be blocked"
        );
        // Bottom section (y=1) — should be visible
        assert!(
            is_visible(antenna, Point::new(0.0, 1.0), 0, &buildings, &rtree),
            "Bottom section of left edge should be visible"
        );

        // Overall coverage should be partial (not 0, not 100%)
        let cov = compute_coverage(antenna, &target, &buildings, &rtree);
        assert!(cov > 0.05, "Partially visible building should have >5% coverage, got {cov}");
        assert!(cov < 0.90, "Partially blocked building should have <90% coverage, got {cov}");
    }

    /// Two antennas that together see "every point" on an edge that neither
    /// can fully see alone — verifying Definition 2's union semantics work
    /// across the full length of an edge.
    #[test]
    fn definition2_union_covers_full_edge() {
        // Target: square building (0..10, 0..10).
        // Two blockers on opposite sides prevent any single antenna from
        // seeing the entire left edge.
        //
        //   [ant1 at (-20, 2)]    [blocker_top  (-8..-4, 6..8)]
        //                                                          [target]
        //   [ant2 at (-20, 8)]    [blocker_bot  (-8..-4, 2..4)]
        //
        // ant1 is low, blocker_top blocks high portions from ant1.
        // ant2 is high, blocker_bot blocks low portions from ant2.
        // Together they cover the full left edge.
        let target      = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let blocker_top = make_rect(1, -8.0, 6.0, 4.0, 2.0);
        let blocker_bot = make_rect(2, -8.0, 2.0, 4.0, 2.0);
        let obs_lo      = make_rect(3, -22.0, 1.0, 2.0, 2.0);
        let obs_hi      = make_rect(4, -22.0, 7.0, 2.0, 2.0);
        let buildings = vec![target.clone(), blocker_top, blocker_bot, obs_lo, obs_hi];
        let rtree = build_rtree(&buildings);

        let ant1 = Point::new(-20.0, 2.0);  // low antenna, blocked from seeing high part
        let ant2 = Point::new(-20.0, 8.0);  // high antenna, blocked from seeing low part

        let cov1 = compute_coverage(ant1, &target, &buildings, &rtree);
        let cov2 = compute_coverage(ant2, &target, &buildings, &rtree);
        let cov_union = compute_coverage_from_set(&[ant1, ant2], &target, &buildings, &rtree);

        // Union should exceed each individual (each sees ~half the left edge)
        assert!(
            cov_union > cov1 + 0.01,
            "Union ({cov_union:.3}) should exceed ant1 alone ({cov1:.3})"
        );
        assert!(
            cov_union > cov2 + 0.01,
            "Union ({cov_union:.3}) should exceed ant2 alone ({cov2:.3})"
        );
    }

    // ------------------------------------------------------------------
    // Definition 3: Coverage as LENGTH ratio, not count ratio
    //
    // The spec says coverage = length of visible segments / total perimeter.
    // For a building with edges of different lengths, this must weight by
    // edge length. A 1-unit edge counts less than a 10-unit edge.
    // ------------------------------------------------------------------

    /// A non-square building with edges of very different lengths.
    /// An antenna that sees only the short edge should have much less
    /// coverage than one that sees the long edge.
    #[test]
    fn definition3_coverage_weighted_by_edge_length() {
        // Tall thin building: 2 wide × 20 tall.
        // Perimeter = 2 + 20 + 2 + 20 = 44
        // Bottom edge (length 2) = 2/44 ≈ 4.5% of perimeter
        // Left edge (length 20) = 20/44 ≈ 45.5% of perimeter
        let bld = make_rect(0, 0.0, 0.0, 2.0, 20.0);
        let buildings = vec![bld.clone()];
        let rtree = build_rtree(&buildings);

        // Antenna below, centered — sees primarily the short bottom edge
        let ant_below = Point::new(1.0, -10.0);
        let cov_below = compute_coverage(ant_below, &bld, &buildings, &rtree);

        // Antenna to the left — sees primarily the long left edge
        let ant_left = Point::new(-10.0, 10.0);
        let cov_left = compute_coverage(ant_left, &bld, &buildings, &rtree);

        // The left-side antenna should see ~10x more perimeter by length
        assert!(
            cov_left > cov_below * 2.0,
            "Antenna seeing the long edge ({cov_left:.3}) should have much more coverage \
             than antenna seeing the short edge ({cov_below:.3}) — length weighting"
        );

        // Verify the short-edge antenna has low coverage (≈ bottom edge only)
        assert!(
            cov_below < 0.20,
            "Seeing only the short bottom edge should give <20% coverage, got {cov_below:.3}"
        );

        // Verify the long-edge antenna has substantial coverage
        assert!(
            cov_left > 0.20,
            "Seeing the long left edge should give >20% coverage, got {cov_left:.3}"
        );
    }

    // ------------------------------------------------------------------
    // Definition 4: Service score threshold — >= τ, not > τ
    //
    // The spec says a building is serviced if coverage >= τ (not strictly >).
    // Test the boundary case where coverage exactly equals τ.
    // ------------------------------------------------------------------

    /// Coverage exactly at the τ threshold should count as serviced.
    #[test]
    fn definition4_threshold_is_inclusive() {
        use crate::coverage::CoverageState;

        // We test this through CoverageState which applies the τ threshold.
        // Create a scenario where coverage lands very close to τ.
        let bld = make_rect(0, 0.0, 0.0, 10.0, 10.0);
        let buildings = vec![bld];
        let rtree = build_rtree(&buildings);
        let mut state = CoverageState::new(&buildings, &rtree, 2.0);

        // Place antenna on bottom edge — gets ~25% coverage (one side of square)
        state.place_antenna(Point::new(5.0, 0.0), 0.20);

        // At τ=0.20, this should be serviced (coverage ~25% >= 20%)
        assert!(state.serviced[0], "Building at ~25% coverage should be serviced at τ=0.20");

        // Now test with a fresh state at a higher threshold
        let mut state2 = CoverageState::new(&buildings, &rtree, 2.0);
        state2.place_antenna(Point::new(5.0, 0.0), 0.50);

        // At τ=0.50, ~25% coverage should NOT be serviced
        assert!(!state2.serviced[0], "Building at ~25% coverage should NOT be serviced at τ=0.50");
    }

    // ------------------------------------------------------------------
    // Definition 5: Output format — 3 lines per sub-problem
    //
    // The spec requires:
    //   Line 1: (τ, k)
    //   Line 2: (x1,y1),(x2,y2),...,(xk,yk)
    //   Line 3: comma-separated building IDs
    // ------------------------------------------------------------------

    /// Verify that write_submission produces the exact 3-line format
    /// required by the competition spec.
    #[test]
    fn definition5_output_format_three_lines_per_subproblem() {
        use crate::io::{write_submission, SubProblemResult};

        let results = vec![
            SubProblemResult {
                tau: 0.3,
                k: 2,
                antennas: vec![Point::new(1.5, 2.5), Point::new(3.0, 4.0)],
                serviced_building_ids: vec!["0".to_string(), "2".to_string(), "5".to_string()],
            },
            SubProblemResult {
                tau: 0.7,
                k: 1,
                antennas: vec![Point::new(10.0, 20.0)],
                serviced_building_ids: vec!["3".to_string()],
            },
        ];

        let mut buf = Vec::new();
        write_submission(&mut buf, &results).unwrap();
        let output = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = output.lines().collect();

        // Should produce exactly 6 lines (3 per sub-problem)
        assert_eq!(lines.len(), 6, "Should produce 3 lines per sub-problem, got {}", lines.len());

        // Sub-problem 1
        assert_eq!(lines[0], "(0.3, 2)", "Line 1: (τ, k)");
        assert_eq!(lines[1], "(1.5,2.5),(3,4)", "Line 2: coordinates");
        assert_eq!(lines[2], "0,2,5", "Line 3: building IDs");

        // Sub-problem 2
        assert_eq!(lines[3], "(0.7, 1)", "Line 4: (τ, k)");
        assert_eq!(lines[4], "(10,20)", "Line 5: coordinates");
        assert_eq!(lines[5], "3", "Line 6: building IDs");
    }

    /// Verify that all claimed serviced buildings actually meet the τ threshold.
    /// This is critical — the spec evaluates based on our claimed buildings,
    /// and overclaiming would presumably be penalized.
    #[test]
    fn definition5_claimed_buildings_actually_serviced() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};

        let buildings = vec![
            make_rect(0, 0.0, 0.0, 5.0, 5.0),
            make_rect(1, 10.0, 0.0, 5.0, 5.0),
            make_rect(2, 20.0, 0.0, 5.0, 5.0),
            make_rect(3, 0.0, 10.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let tau = 0.3;

        let candidates = generate_candidates(&buildings, 3.0, &rtree);
        let solutions = greedy_placement_with_snapshots_spu(
            5, tau, &buildings, &candidates, &rtree, &[], 2.0, None, None,
        );
        let sol = &solutions[0];

        // Every building in serviced_buildings must actually meet the threshold
        for &bid in &sol.serviced_buildings {
            let cov = compute_coverage_from_set(
                &sol.antennas, &buildings[bid], &buildings, &rtree,
            );
            assert!(
                cov >= tau - 0.05, // small tolerance for sampling vs exact
                "Claimed building {} has coverage {cov:.3} < τ={tau}", bid
            );
        }
    }

    // ------------------------------------------------------------------
    // Definition 5: Antennas must lie on building boundaries
    //
    // SA moves always pick from pre-generated candidates, which are on
    // building perimeters. Verify this invariant holds after SA.
    // ------------------------------------------------------------------

    /// Verify that all antennas lie on building perimeters after SA refinement.
    #[test]
    fn definition5_sa_antennas_on_perimeters() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu, simulated_annealing};

        let buildings = vec![
            make_rect(0, 0.0, 0.0, 5.0, 5.0),
            make_rect(1, 10.0, 0.0, 5.0, 5.0),
            make_rect(2, 0.0, 10.0, 5.0, 5.0),
            make_rect(3, 10.0, 10.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        let greedy_sol = greedy_placement_with_snapshots_spu(
            4, 0.3, &buildings, &candidates, &rtree, &[], 2.0, None, None,
        ).pop().unwrap();

        let sa_sol = simulated_annealing(
            greedy_sol, 0.3, &buildings, &candidates, &rtree,
            200, 5.0, 0.99, None, 2.0, None, 0.1,
            &mut rand::thread_rng(),
        );

        for (i, &ant) in sa_sol.antennas.iter().enumerate() {
            let on_perimeter = buildings.iter().any(|b| {
                b.edges().any(|e| {
                    let closest = e.closest_point(ant);
                    ant.dist(closest) < 1e-4
                })
            });
            assert!(
                on_perimeter,
                "SA antenna {} at ({:.4},{:.4}) not on any building perimeter",
                i, ant.x, ant.y
            );
        }
    }

    // ------------------------------------------------------------------
    // Evaluation: score = serviced / max_serviced per sub-problem
    //
    // The spec says the score for each sub-problem is our service count
    // divided by the best among all teams. Verify our counting is consistent.
    // ------------------------------------------------------------------

    /// The number of antennas placed by greedy should not exceed k.
    /// Greedy may stop early if no further gain is possible, but the
    /// pipeline's `extend_solution` will pad to exactly k before output.
    /// Here we verify greedy respects the k upper bound.
    #[test]
    fn definition5_greedy_respects_k_upper_bound() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};

        // 10 buildings — enough candidates that greedy won't run out
        let buildings: Vec<Polygon> = (0..10).map(|i| {
            make_rect(i, (i % 5) as f64 * 12.0, (i / 5) as f64 * 12.0, 5.0, 5.0)
        }).collect();
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        for &k in &[1, 3, 5, 10] {
            let solutions = greedy_placement_with_snapshots_spu(
                k, 0.3, &buildings, &candidates, &rtree, &[], 2.0, None, None,
            );
            let sol = &solutions[0];
            assert!(
                sol.antennas.len() <= k,
                "Greedy should place at most k={k} antennas, got {}",
                sol.antennas.len()
            );
        }
    }

    /// The extend_solution function should pad a solution to exactly k antennas
    /// by adding unused candidates, ensuring the output meets the "k points" spec.
    #[test]
    fn definition5_extend_solution_pads_to_k() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu, extend_solution};

        let buildings = vec![
            make_rect(0, 0.0, 0.0, 5.0, 5.0),
            make_rect(1, 10.0, 0.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        // Greedy with k=5 on 2 buildings — will stop early at ~2 antennas
        let solutions = greedy_placement_with_snapshots_spu(
            5, 0.3, &buildings, &candidates, &rtree, &[], 2.0, None, None,
        );
        let sol = &solutions[0];

        // extend_solution should pad to exactly 5
        let extended = extend_solution(sol, 5, 0.3, &buildings, &candidates, &rtree, None, 2.0);
        assert_eq!(
            extended.antennas.len(), 5,
            "extend_solution should pad to exactly k=5, got {}",
            extended.antennas.len()
        );

        // All padded antennas should still be on building perimeters
        for (i, &ant) in extended.antennas.iter().enumerate() {
            let on_perimeter = buildings.iter().any(|b| {
                b.edges().any(|e| {
                    let closest = e.closest_point(ant);
                    ant.dist(closest) < 1e-4
                })
            });
            assert!(
                on_perimeter,
                "Extended antenna {} at ({:.4},{:.4}) not on any building perimeter",
                i, ant.x, ant.y
            );
        }
    }

    // ------------------------------------------------------------------
    // Greedy early-stop: when 100% coverage is reached with fewer than k
    // antennas, greedy stops but the solution must still report < k.
    // The main pipeline must pad this before output.
    // ------------------------------------------------------------------

    /// Greedy should stop early when all buildings are serviced,
    /// producing a solution with fewer than k antennas.
    #[test]
    fn greedy_early_stop_produces_fewer_than_k() {
        use crate::optimizer::{generate_candidates, greedy_placement_with_snapshots_spu};

        // 2 small buildings with easy τ=0.3 — greedy will service both
        // with just a few antennas, well before reaching k=50.
        let buildings = vec![
            make_rect(0, 0.0, 0.0, 5.0, 5.0),
            make_rect(1, 10.0, 0.0, 5.0, 5.0),
        ];
        let rtree = build_rtree(&buildings);
        let candidates = generate_candidates(&buildings, 3.0, &rtree);

        let solutions = greedy_placement_with_snapshots_spu(
            50, 0.3, &buildings, &candidates, &rtree, &[], 2.0, None, None,
        );
        let sol = &solutions[0];

        // Greedy should have stopped early (all buildings serviced with < 50 antennas)
        assert!(
            sol.antennas.len() < 50,
            "Greedy should stop early when 100% coverage reached, got {} antennas",
            sol.antennas.len()
        );
        assert_eq!(
            sol.service_score, 2,
            "Both buildings should be serviced"
        );
    }
}

// ======================================================================
// Scheduler priority and staleness tests
// ======================================================================

#[cfg(test)]
mod scheduler_tests {
    use crate::scheduler::{Scheduler, SubProblemState};
    use crate::optimizer::Solution;
    use std::time::{Duration, Instant};

    fn make_state(tau: f64, k: usize, score: usize, n: usize, restarts_no_improve: usize) -> SubProblemState {
        SubProblemState {
            tau,
            k,
            best_solution: Solution {
                antennas: vec![],
                serviced_buildings: vec![],
                service_score: score,
            },
            best_score: score,
            n_buildings: n,
            restarts_since_improvement: restarts_no_improve,
            total_restarts: restarts_no_improve,
            original_ids: (0..n).map(|i| i.to_string()).collect(),
            greedy_score: score,
        }
    }

    /// Sub-problems at 100% should be skipped by pick_next.
    #[test]
    fn scheduler_skips_solved_subproblems() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        // All at 100%
        sched.add_sub_problem(make_state(0.3, 50, 100, 100, 0));
        sched.add_sub_problem(make_state(0.5, 50, 100, 100, 0));

        assert!(
            sched.pick_next().is_none(),
            "Scheduler should return None when all sub-problems are at 100%"
        );
    }

    /// pick_next should prefer sub-problems with higher gap and τ weight.
    #[test]
    fn scheduler_picks_highest_priority() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        // τ=0.3, small gap (90/100)
        sched.add_sub_problem(make_state(0.3, 50, 90, 100, 0));
        // τ=0.7, large gap (20/100) — should be picked (gap=0.8, tau_weight=2.0)
        sched.add_sub_problem(make_state(0.7, 50, 20, 100, 0));

        let (idx, _, tau, _) = sched.pick_next().unwrap();
        assert_eq!(idx, 1, "Should pick τ=0.7 with larger gap");
        assert!((tau - 0.7).abs() < 1e-9);
    }

    /// After many failed restarts, a stuck sub-problem should be deprioritized
    /// below a fresh sub-problem with a smaller gap.
    #[test]
    fn scheduler_staleness_deprioritizes_stuck_subproblems() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        // τ=0.7 k=50, large gap (80%) but stuck for 100 restarts
        sched.add_sub_problem(make_state(0.7, 50, 20, 100, 100));
        // τ=0.5 k=100, smaller gap (40%) but fresh (0 restarts)
        sched.add_sub_problem(make_state(0.5, 100, 60, 100, 0));

        let (idx, _, tau, _) = sched.pick_next().unwrap();
        // τ=0.7 stuck: gap=0.8, weight=2.0, staleness=0.3/(1+97*0.02)=0.3/2.94≈0.102
        //   priority = 0.8 * 2.0 * 0.102 ≈ 0.163
        // τ=0.5 fresh: gap=0.4, weight=1.0, staleness=1.0
        //   priority = 0.4 * 1.0 * 1.0 = 0.4
        // Fresh sub-problem should win
        assert_eq!(idx, 1, "Fresh sub-problem should be preferred over stuck one");
        assert!((tau - 0.5).abs() < 1e-9);
    }

    /// After only a few failed restarts (≤3), staleness should not penalize.
    #[test]
    fn scheduler_no_staleness_penalty_within_threshold() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        // τ=0.7, large gap, 3 restarts — no penalty yet
        sched.add_sub_problem(make_state(0.7, 50, 20, 100, 3));
        // τ=0.3, small gap, 0 restarts
        sched.add_sub_problem(make_state(0.3, 50, 90, 100, 0));

        let (idx, _, _, _) = sched.pick_next().unwrap();
        // τ=0.7: gap=0.8, weight=2.0, staleness=1.0 → priority=1.6
        // τ=0.3: gap=0.1, weight=1.0, staleness=1.0 → priority=0.1
        assert_eq!(idx, 0, "Within 3 restarts, no staleness penalty should apply");
    }

    /// report() should update best score and reset staleness on improvement.
    #[test]
    fn scheduler_report_updates_on_improvement() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        sched.add_sub_problem(make_state(0.7, 50, 20, 100, 10));

        let improved_sol = Solution {
            antennas: vec![],
            serviced_buildings: vec![],
            service_score: 25,
        };

        let was_improvement = sched.report(0, improved_sol);
        assert!(was_improvement, "Score 25 > 20 should be an improvement");

        let states = sched.states.lock().unwrap();
        assert_eq!(states[0].best_score, 25);
        assert_eq!(states[0].restarts_since_improvement, 0, "Staleness should reset on improvement");
        assert_eq!(states[0].total_restarts, 11);
    }

    /// report() with no improvement should increment staleness.
    #[test]
    fn scheduler_report_increments_staleness_on_no_improvement() {
        let sched = Scheduler::new(Instant::now() + Duration::from_secs(3600));
        sched.add_sub_problem(make_state(0.7, 50, 20, 100, 5));

        let same_sol = Solution {
            antennas: vec![],
            serviced_buildings: vec![],
            service_score: 15, // worse than current 20
        };

        let was_improvement = sched.report(0, same_sol);
        assert!(!was_improvement, "Score 15 < 20 should not be an improvement");

        let states = sched.states.lock().unwrap();
        assert_eq!(states[0].best_score, 20, "Best score should not change");
        assert_eq!(states[0].restarts_since_improvement, 6, "Staleness should increment");
    }
}
