//! Micro-benchmarks for the hot execution paths.
//!
//! Run with:
//!   cargo bench
//!   cargo bench -- is_visible        # only the is_visible bench
//!   cargo bench -- marginal_gain     # only the marginal_gain bench
//!
//! Results are written to `target/criterion/` as HTML reports.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use giscup_2026::coverage::CoverageState;
use giscup_2026::geometry::{Point, Polygon, PolygonEnvelope};
use giscup_2026::optimizer::{generate_candidates, greedy_placement_with_snapshots};
use giscup_2026::visibility::{compute_coverage, is_visible};
use rstar::RTree;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn make_square(id: usize, x: f64, y: f64, size: f64) -> Polygon {
    Polygon::new(
        id,
        vec![
            Point::new(x, y),
            Point::new(x + size, y),
            Point::new(x + size, y + size),
            Point::new(x, y + size),
        ],
    )
}

/// Generate a grid of n×n non-overlapping buildings with gaps.
fn grid_buildings(n: usize, size: f64, gap: f64) -> Vec<Polygon> {
    let stride = size + gap;
    let mut buildings = Vec::with_capacity(n * n);
    for row in 0..n {
        for col in 0..n {
            let id = row * n + col;
            buildings.push(make_square(id, col as f64 * stride, row as f64 * stride, size));
        }
    }
    buildings
}

fn build_rtree(buildings: &[Polygon]) -> RTree<PolygonEnvelope> {
    RTree::bulk_load(buildings.iter().map(PolygonEnvelope::from_polygon).collect())
}

// ---------------------------------------------------------------------------
// Benchmark: is_visible (single query)
// ---------------------------------------------------------------------------

fn bench_is_visible(c: &mut Criterion) {
    let buildings = grid_buildings(10, 5.0, 3.0); // 10×10 = 100 buildings
    let rtree = build_rtree(&buildings);

    // Antenna on building 0, querying a point on the far side of building 99.
    let antenna = Point::new(0.0, 2.5);
    let target = Point::new(79.0, 76.5); // mid-right edge of building 99
    let target_id = 99;

    c.bench_function("is_visible (100 buildings)", |b| {
        b.iter(|| is_visible(black_box(antenna), black_box(target), target_id, &buildings, &rtree))
    });
}

// ---------------------------------------------------------------------------
// Benchmark: compute_coverage (one building, many obstacles)
// ---------------------------------------------------------------------------

fn bench_compute_coverage(c: &mut Criterion) {
    let buildings = grid_buildings(5, 5.0, 3.0); // 5×5 = 25 buildings
    let rtree = build_rtree(&buildings);
    let antenna = Point::new(0.0, 2.5);
    let target_building = buildings[12].clone(); // centre of grid

    c.bench_function("compute_coverage (25 buildings)", |b| {
        b.iter(|| {
            compute_coverage(
                black_box(antenna),
                black_box(&target_building),
                &buildings,
                &rtree,
            )
        })
    });
}

// ---------------------------------------------------------------------------
// Benchmark: CoverageState::marginal_gain (greedy hot path)
// ---------------------------------------------------------------------------

fn bench_marginal_gain(c: &mut Criterion) {
    for n in [5usize, 10] {
        let buildings = grid_buildings(n, 5.0, 3.0);
        let rtree = build_rtree(&buildings);
        let state = CoverageState::new(&buildings, &rtree, 2.0);
        let antenna = Point::new(2.5, 2.5);
        let tau = 0.3;
        let label = format!("{}×{} grid ({} buildings)", n, n, n * n);

        c.bench_with_input(
            BenchmarkId::new("marginal_gain", &label),
            &(buildings, rtree, state, antenna, tau),
            |b, (blds, rt, st, ant, tau)| {
                b.iter(|| st.marginal_gain(black_box(*ant), black_box(*tau)))
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Benchmark: greedy_placement_with_snapshots end-to-end
// ---------------------------------------------------------------------------

fn bench_greedy(c: &mut Criterion) {
    let buildings = grid_buildings(5, 5.0, 3.0); // 25 buildings
    let rtree = build_rtree(&buildings);
    let candidates = generate_candidates(&buildings, 5.0, &rtree);
    let tau = 0.3;
    let k = 10;

    c.bench_function(&format!("greedy k={k} (25 buildings, {} candidates)", candidates.len()), |b| {
        b.iter(|| {
            greedy_placement_with_snapshots(
                black_box(k),
                black_box(tau),
                &buildings,
                &candidates,
                &rtree,
                &[],
            )
        })
    });
}

// ---------------------------------------------------------------------------

criterion_group!(
    benches,
    bench_is_visible,
    bench_compute_coverage,
    bench_marginal_gain,
    bench_greedy,
);
criterion_main!(benches);
