// OptiX kernel for visibility benchmark.
//
// Rays are pre-generated on host (origin, direction, tmax). Each thread
// traces one ray and writes 1 if blocked, 0 if not. Uses anyhit +
// TERMINATE_ON_FIRST_HIT for minimum-cost any-hit semantics, which is what
// "is the line of sight blocked?" needs.

#include <optix.h>

struct Params {
    OptixTraversableHandle handle;
    const float3* ray_origins;
    const float3* ray_directions;
    const float* ray_tmaxes;
    unsigned int* hits;       // 1 = blocked, 0 = clear
    unsigned int n_rays;
};

extern "C" {
    __constant__ Params params;
}

extern "C" __global__ void __raygen__rg() {
    const uint3 idx = optixGetLaunchIndex();
    const unsigned int i = idx.x;
    if (i >= params.n_rays) return;

    float3 origin = params.ray_origins[i];
    float3 direction = params.ray_directions[i];
    float tmax = params.ray_tmaxes[i];

    unsigned int hit = 0;
    optixTrace(
        params.handle,
        origin,
        direction,
        0.001f,  // tmin (avoid self-intersection at origin building edge)
        tmax,
        0.0f,    // rayTime
        OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        0,  // SBT offset
        1,  // SBT stride
        0,  // miss SBT index
        hit
    );

    params.hits[i] = hit;
}

extern "C" __global__ void __miss__ms() {
    optixSetPayload_0(0);  // not blocked
}

extern "C" __global__ void __closesthit__ch() {
    optixSetPayload_0(1);  // blocked
}
