# OptiX standalone benchmark — findings

**Hardware:** RTX 4090 (compute capability 8.9)
**Software:** OptiX SDK 9.1.0, CUDA 13.2, MSVC 14.44
**Test:** Synthetic grid-placed building scene, edges extruded to vertical triangle pairs, BVH built once, N rays traced per `optixLaunch`. Anyhit + `TERMINATE_ON_FIRST_HIT` for "is line of sight blocked" semantics.

## Build setup

OptiX integrates cleanly without cmake — `nvcc --optix-ir` for the device kernel and `cl.exe` for the host compiles in seconds. See `optix_bench/build.bat`.

## Raw ray throughput (large batches, post-warmup)

| Buildings | Triangles | GAS build | GAS memory | Rays/launch | Per-launch | Rays/sec |
|---|---|---|---|---|---|---|
| 10K | 80K | 2.3 ms | 5.3 MB | 1M | 117 μs | **8.5 G** |
| 100K | 800K | 7.0 ms | 53.5 MB | 1M | 160 μs | **6.3 G** |
| 1M | 8M | 64 ms | 535 MB | 1M | 403 μs | **2.5 G** |

GAS build is essentially free — even at 1M edges it's 64 ms one-time. GAS memory is comparable to per-tile vis_tables (535 MB at 1M is similar to ~1.3 GB total vis_table memory the current solver allocates at that scale).

## Launch overhead vs batch size (10K bldgs, 3000m area)

| Rays/launch | Per-launch (μs) | Effective rays/sec |
|---|---|---|
| 100 | 25 μs | 4.0 M |
| 1,000 | 19 μs | 54 M |
| 5,000 | 20 μs | 247 M |
| 50,000 | 25 μs | 2.0 G |
| 500,000 | 65 μs | 7.7 G |
| 1,000,000 | 117 μs | 8.5 G |

**Launch overhead floor: ~17–25 μs.** Below ~50K rays per launch you're paying mostly for the kernel launch, not for ray traces. Above ~500K rays per launch you're saturating ray throughput.

## Per-scene per-ray cost

Inferring from elapsed - launch_overhead, the per-ray cost grows logarithmically with scene size:

| Scene | Per-ray cost | BVH depth (rough) |
|---|---|---|
| 10K bldgs | ~0.13 ns | shallow |
| 100K bldgs | ~0.20 ns | medium |
| 1M bldgs | ~0.40 ns | deep |

## What this means for SA throughput

A typical SA "move" requires evaluating visibility from a new antenna position to all samples on nearby buildings. With a range filter, ~5,000 rays per move is realistic.

**Single-move launches (no batching):**
- 100K dataset: 5K × 0.20 ns + 18 μs launch = 19 μs/move → **53K moves/sec**
- 1M dataset: 5K × 0.40 ns + 18 μs launch = 20 μs/move → **50K moves/sec**

**Batched 64-move launches (320K rays per launch):**
- 100K dataset: 63 μs/launch → **1.0 M moves/sec**
- 1M dataset: 134 μs/launch → **478 K moves/sec**

## Comparison to current SOTA

| Approach | Dataset | Moves/sec |
|---|---|---|
| CPU sparse delta SA | 1.5K | ~1,100 |
| Existing GPU vis_table batch SA | 1.5K | ~95,000 |
| Existing CUDA RT (`kernels/rt_visibility.cu`, fused) | 1.5K | ~25 (too slow) |
| **OptiX, single-move launches** | 10K–1M | **~50,000** |
| **OptiX, 64-move batched launches** | 100K | **~1,000,000** |
| **OptiX, 64-move batched launches** | 1M | **~478,000** |

**On paper, batched OptiX SA is 5–10× faster than the existing GPU vis_table SA.**

## But — the score impact is unclear

This benchmark measures **raw ray throughput only**. It does not include:
- SA state update bookkeeping (visibility counts per sample, coverage delta per building, reduction across moves, SA temperature/state)
- The actual SA hot loop (move generation, tabu, restarts, etc.)

These costs are comparable between current GPU SA and a hypothetical OptiX SA, so the ratios above are upper bounds.

More importantly, **the spacing experiment showed that SA already plateaus** within the current time budgets on competition-scale datasets. Even a 10× faster SA loop would not appreciably improve final scores, because:
1. The SA loop is not the bottleneck — solution quality is bounded by the search-space topology, not iteration count.
2. `extreme_density` τ=0.7 reaches ~96% in ~30 seconds and stays there indefinitely.
3. Larger datasets are k/n-limited, not solver-limited.

## Recommendation: do not integrate OptiX into the SA loop

Despite the impressive raw throughput, the practical gain to **competition scores** is small or zero:

1. **Competition-scale (1.5K–10K bldgs):** SA already plateaus within seconds. A faster SA loop adds nothing because the bottleneck is search-space topology, not iteration count. ✗
2. **Large datasets (10K–1M):** Current tiled solver handles these gracefully (700s for 1M, see stress test findings). Replacing it with a monolithic OptiX-based solver could help quality marginally (no tile boundaries) but would be a significant rewrite. △
3. **Massive datasets (5M+):** Current architecture would actually struggle. OptiX could rescue this. But GIS Cup historically uses datasets ≤ 100K, so this is hypothetical. ✗

Combined with the implementation cost (estimated 1–2 weeks of focused C++/Rust FFI work for production-quality integration), **OptiX integration is not justified for the current competition scope**.

## What's worth keeping from this work

- **`optix_bench/`** — standalone benchmark harness. Useful as a reference if priorities ever shift toward OptiX.
- **The build.bat invocation pattern** — proves OptiX can be compiled cleanly with just nvcc + cl.exe, no cmake.
- **The empirical numbers** — anyone curious about RT ray throughput on this hardware now has a calibrated reference.

## When OptiX integration WOULD become worth it

If any of the following turn out to be true on competition day:

- **Dataset is > 5M buildings:** current tiled solver becomes uncomfortable.
- **k is much higher** (e.g., k=10000 on a 1M dataset): SA on the tiled solver might become a bottleneck even with the current architecture.
- **Building geometry is very complex** (concave, many vertices): the current `is_visible` two-phase check becomes much slower per query, and OptiX's hardware AS would dominate.

None of these match GIS Cup historical patterns, so it's a "keep in back pocket" rather than "ship now."
