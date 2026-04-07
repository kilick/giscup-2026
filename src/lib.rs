//! GIS Cup 2026 — library crate for benchmarking and integration testing.
//!
//! The main entry point is `src/main.rs`.  This file re-exports the internal
//! modules so that `benches/` and external tests can reference them without
//! duplicating the module tree.

pub mod adaptive;
pub mod coverage;
pub mod geometry;
#[cfg(feature = "cuda")]
pub mod gpu_grid;
#[cfg(feature = "cuda")]
pub mod gpu_greedy;
#[cfg(feature = "cuda")]
pub mod gpu_precompute;
pub mod io;
pub mod live_viz;
pub mod optimizer;
pub mod precompute;
pub mod svg;
pub mod tiling;
pub mod upper_bound;
#[cfg(feature = "cuda")]
pub mod rt_visibility;
pub mod visibility;
