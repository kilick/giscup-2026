// OptiX standalone benchmark for GIS Cup 2026 visibility queries.
//
// Generates a synthetic 2D building scene (rectangles on a perturbed grid),
// extrudes each edge to a thin 3D triangle pair, builds an OptiX BVH, and
// traces N random rays through it. Reports rays/sec.
//
// Goal: measure raw OptiX throughput on RTX 4090 to compare against the
// existing CUDA spatial-grid kernel (~80M ray-traces/sec from the fused
// benchmark commit) and the precomputed vis_table approach (~95K moves/sec).

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error " << err << " at " << __FILE__ << ":" << __LINE__ \
                  << " — " << cudaGetErrorString(err) << "\n"; \
        std::exit(1); \
    } \
} while(0)

#define OPTIX_CHECK(call) do { \
    OptixResult res = call; \
    if (res != OPTIX_SUCCESS) { \
        std::cerr << "OptiX error " << res << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        std::exit(1); \
    } \
} while(0)

struct Params {
    OptixTraversableHandle handle;
    const float3* ray_origins;
    const float3* ray_directions;
    const float* ray_tmaxes;
    unsigned int* hits;
    unsigned int n_rays;
};

template<typename T>
struct SbtRecord {
    __declspec(align(OPTIX_SBT_RECORD_ALIGNMENT)) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

struct EmptyData {};
typedef SbtRecord<EmptyData> EmptyRecord;

static void context_log_cb(unsigned int level, const char* tag, const char* message, void*) {
    std::cerr << "[OptiX][" << level << "][" << tag << "] " << message << "\n";
}

// Read a file into a string.
static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open " << path << "\n";
        std::exit(1);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Generate N synthetic buildings as axis-aligned rectangles on a perturbed
// grid. Each building contributes 4 edges → 8 triangles (2 per edge, thin
// extrusion in z). Returns flat triangle vertex array of size 9*n_triangles.
struct Scene {
    std::vector<float3> vertices;  // 3 verts per triangle
    int n_buildings;
    int n_triangles;
    float bbox_size;
};

Scene gen_scene(int n_buildings, float area, float min_size, float max_size, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> size_dist(min_size, max_size);

    int cells_per_side = (int)std::ceil(std::sqrt((double)n_buildings));
    float cell_size = area / cells_per_side;
    float jitter = cell_size * 0.05f;
    std::uniform_real_distribution<float> jit_dist(-jitter * 0.5f, jitter * 0.5f);

    Scene s;
    s.n_buildings = n_buildings;
    s.bbox_size = area;
    s.vertices.reserve((size_t)n_buildings * 24);  // 4 edges × 2 tris × 3 verts

    int placed = 0;
    for (int gy = 0; gy < cells_per_side && placed < n_buildings; gy++) {
        for (int gx = 0; gx < cells_per_side && placed < n_buildings; gx++) {
            float cx = (gx + 0.5f) * cell_size + jit_dist(rng);
            float cy = (gy + 0.5f) * cell_size + jit_dist(rng);
            float w = size_dist(rng);
            float h = size_dist(rng);
            float hw = w * 0.5f;
            float hh = h * 0.5f;
            // Four corners of the rectangle (CCW)
            float3 c0 = make_float3(cx - hw, cy - hh, 0.0f);
            float3 c1 = make_float3(cx + hw, cy - hh, 0.0f);
            float3 c2 = make_float3(cx + hw, cy + hh, 0.0f);
            float3 c3 = make_float3(cx - hw, cy + hh, 0.0f);
            // Top corners (extrude in z = 1.0)
            float3 t0 = make_float3(c0.x, c0.y, 1.0f);
            float3 t1 = make_float3(c1.x, c1.y, 1.0f);
            float3 t2 = make_float3(c2.x, c2.y, 1.0f);
            float3 t3 = make_float3(c3.x, c3.y, 1.0f);
            // Each edge → 2 triangles forming a thin vertical quad.
            // Edge 0: c0-c1
            s.vertices.push_back(c0); s.vertices.push_back(c1); s.vertices.push_back(t1);
            s.vertices.push_back(c0); s.vertices.push_back(t1); s.vertices.push_back(t0);
            // Edge 1: c1-c2
            s.vertices.push_back(c1); s.vertices.push_back(c2); s.vertices.push_back(t2);
            s.vertices.push_back(c1); s.vertices.push_back(t2); s.vertices.push_back(t1);
            // Edge 2: c2-c3
            s.vertices.push_back(c2); s.vertices.push_back(c3); s.vertices.push_back(t3);
            s.vertices.push_back(c2); s.vertices.push_back(t3); s.vertices.push_back(t2);
            // Edge 3: c3-c0
            s.vertices.push_back(c3); s.vertices.push_back(c0); s.vertices.push_back(t0);
            s.vertices.push_back(c3); s.vertices.push_back(t0); s.vertices.push_back(t3);
            placed++;
        }
    }
    s.n_triangles = (int)(s.vertices.size() / 3);
    return s;
}

// Generate M test rays at the z=0.5 plane between random pairs of points
// in the scene bbox.
struct Rays {
    std::vector<float3> origins;
    std::vector<float3> directions;
    std::vector<float> tmaxes;
};

Rays gen_rays(int n_rays, float bbox_size, float max_dist, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> pos_dist(0.0f, bbox_size);
    std::uniform_real_distribution<float> ang_dist(0.0f, 6.28318530718f);
    std::uniform_real_distribution<float> dist_dist(10.0f, max_dist);

    Rays r;
    r.origins.reserve(n_rays);
    r.directions.reserve(n_rays);
    r.tmaxes.reserve(n_rays);
    for (int i = 0; i < n_rays; i++) {
        float ox = pos_dist(rng);
        float oy = pos_dist(rng);
        float angle = ang_dist(rng);
        float dist = dist_dist(rng);
        r.origins.push_back(make_float3(ox, oy, 0.5f));
        r.directions.push_back(make_float3(std::cos(angle), std::sin(angle), 0.0f));
        r.tmaxes.push_back(dist);
    }
    return r;
}

int main(int argc, char* argv[]) {
    int n_buildings = 10000;
    int n_rays = 1000000;
    int n_iters = 10;
    float area = 1000.0f;
    float max_ray_dist = 200.0f;
    std::string ptx_path = "optix_bench/optix_bench.optixir";

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) n_buildings = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) n_rays = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-i") && i + 1 < argc) n_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-a") && i + 1 < argc) area = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) max_ray_dist = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--ptx") && i + 1 < argc) ptx_path = argv[++i];
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            std::cout << "Usage: optix_bench [-n n_buildings] [-r n_rays] [-i n_iters]\n"
                      << "                   [-a area] [-d max_ray_dist] [--ptx path]\n";
            return 0;
        }
    }

    std::cout << "OptiX visibility benchmark\n"
              << "  n_buildings = " << n_buildings << "\n"
              << "  n_rays      = " << n_rays << "\n"
              << "  n_iters     = " << n_iters << "\n"
              << "  area        = " << area << " m\n"
              << "  max_ray_dist= " << max_ray_dist << " m\n";

    // ── Generate scene + rays ─────────────────────────────────────────────
    auto t0 = std::chrono::steady_clock::now();
    Scene scene = gen_scene(n_buildings, area, 8.0f, 25.0f, 1);
    auto t1 = std::chrono::steady_clock::now();
    double scene_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  scene gen   = " << std::fixed << std::setprecision(1) << scene_ms
              << " ms (" << scene.n_triangles << " triangles)\n";

    Rays rays = gen_rays(n_rays, area, max_ray_dist, 2);

    // ── CUDA + OptiX init ─────────────────────────────────────────────────
    CUDA_CHECK(cudaFree(0));
    OPTIX_CHECK(optixInit());

    OptixDeviceContext context = nullptr;
    OptixDeviceContextOptions ctx_opts = {};
    ctx_opts.logCallbackFunction = &context_log_cb;
    ctx_opts.logCallbackLevel = 3;
    OPTIX_CHECK(optixDeviceContextCreate(0, &ctx_opts, &context));

    // ── Build GAS ────────────────────────────────────────────────────────
    auto t2 = std::chrono::steady_clock::now();
    CUdeviceptr d_vertices = 0;
    size_t verts_bytes = scene.vertices.size() * sizeof(float3);
    CUDA_CHECK(cudaMalloc((void**)&d_vertices, verts_bytes));
    CUDA_CHECK(cudaMemcpy((void*)d_vertices, scene.vertices.data(), verts_bytes, cudaMemcpyHostToDevice));

    OptixBuildInput build_input = {};
    build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    build_input.triangleArray.vertexStrideInBytes = sizeof(float3);
    build_input.triangleArray.numVertices = (unsigned int)scene.vertices.size();
    build_input.triangleArray.vertexBuffers = &d_vertices;
    unsigned int input_flags[1] = { OPTIX_GEOMETRY_FLAG_NONE };
    build_input.triangleArray.flags = input_flags;
    build_input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes gas_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context, &accel_opts, &build_input, 1, &gas_sizes));

    CUdeviceptr d_temp = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_temp, gas_sizes.tempSizeInBytes));
    CUdeviceptr d_gas = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_gas, gas_sizes.outputSizeInBytes));

    OptixTraversableHandle gas_handle;
    OPTIX_CHECK(optixAccelBuild(context, 0, &accel_opts, &build_input, 1,
                                 d_temp, gas_sizes.tempSizeInBytes,
                                 d_gas, gas_sizes.outputSizeInBytes,
                                 &gas_handle, nullptr, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree((void*)d_temp));
    CUDA_CHECK(cudaFree((void*)d_vertices));

    auto t3 = std::chrono::steady_clock::now();
    double gas_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    std::cout << "  GAS build   = " << gas_ms << " ms (" << (gas_sizes.outputSizeInBytes / 1024.0 / 1024.0)
              << " MB)\n";

    // ── Compile module ────────────────────────────────────────────────────
    OptixModuleCompileOptions mod_opts = {};
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts = {};
    pipe_opts.usesMotionBlur = false;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues = 1;
    pipe_opts.numAttributeValues = 0;
    pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.usesPrimitiveTypeFlags = (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    std::string ptx = read_file(ptx_path);
    OptixModule module = nullptr;
    char log[4096]; size_t log_size = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(context, &mod_opts, &pipe_opts,
                                   ptx.c_str(), ptx.size(), log, &log_size, &module));
    if (log_size > 1) std::cerr << "[module log] " << log << "\n";

    // ── Program groups ───────────────────────────────────────────────────
    OptixProgramGroup raygen_pg = nullptr, miss_pg = nullptr, hit_pg = nullptr;
    OptixProgramGroupOptions pg_opts = {};

    OptixProgramGroupDesc rg_desc = {};
    rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_desc.raygen.module = module;
    rg_desc.raygen.entryFunctionName = "__raygen__rg";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &rg_desc, 1, &pg_opts, log, &log_size, &raygen_pg));

    OptixProgramGroupDesc ms_desc = {};
    ms_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    ms_desc.miss.module = module;
    ms_desc.miss.entryFunctionName = "__miss__ms";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &ms_desc, 1, &pg_opts, log, &log_size, &miss_pg));

    OptixProgramGroupDesc hg_desc = {};
    hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg_desc.hitgroup.moduleCH = module;
    hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    log_size = sizeof(log);
    OPTIX_CHECK(optixProgramGroupCreate(context, &hg_desc, 1, &pg_opts, log, &log_size, &hit_pg));

    // ── Pipeline ─────────────────────────────────────────────────────────
    OptixPipeline pipeline = nullptr;
    OptixPipelineLinkOptions link_opts = {};
    link_opts.maxTraceDepth = 1;
    OptixProgramGroup pgs[] = { raygen_pg, miss_pg, hit_pg };
    log_size = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(context, &pipe_opts, &link_opts, pgs, 3,
                                     log, &log_size, &pipeline));

    OptixStackSizes stack_sizes = {};
    for (auto pg : pgs) OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &stack_sizes, pipeline));
    uint32_t dcs_traversal, dcs_state, cont_size;
    OPTIX_CHECK(optixUtilComputeStackSizes(&stack_sizes, 1, 0, 0,
                                            &dcs_traversal, &dcs_state, &cont_size));
    OPTIX_CHECK(optixPipelineSetStackSize(pipeline, dcs_traversal, dcs_state, cont_size, 1));

    // ── SBT ───────────────────────────────────────────────────────────────
    EmptyRecord rg_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(raygen_pg, &rg_sbt));
    EmptyRecord ms_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(miss_pg, &ms_sbt));
    EmptyRecord hg_sbt = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(hit_pg, &hg_sbt));

    CUdeviceptr d_rg = 0, d_ms = 0, d_hg = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_rg, sizeof(EmptyRecord)));
    CUDA_CHECK(cudaMemcpy((void*)d_rg, &rg_sbt, sizeof(EmptyRecord), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void**)&d_ms, sizeof(EmptyRecord)));
    CUDA_CHECK(cudaMemcpy((void*)d_ms, &ms_sbt, sizeof(EmptyRecord), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc((void**)&d_hg, sizeof(EmptyRecord)));
    CUDA_CHECK(cudaMemcpy((void*)d_hg, &hg_sbt, sizeof(EmptyRecord), cudaMemcpyHostToDevice));

    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord = d_rg;
    sbt.missRecordBase = d_ms;
    sbt.missRecordStrideInBytes = sizeof(EmptyRecord);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = d_hg;
    sbt.hitgroupRecordStrideInBytes = sizeof(EmptyRecord);
    sbt.hitgroupRecordCount = 1;

    // ── Upload rays + allocate hit buffer ─────────────────────────────────
    CUdeviceptr d_origins = 0, d_dirs = 0, d_tmax = 0, d_hits = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_origins, n_rays * sizeof(float3)));
    CUDA_CHECK(cudaMalloc((void**)&d_dirs,    n_rays * sizeof(float3)));
    CUDA_CHECK(cudaMalloc((void**)&d_tmax,    n_rays * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_hits,    n_rays * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemcpy((void*)d_origins, rays.origins.data(),    n_rays * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)d_dirs,    rays.directions.data(), n_rays * sizeof(float3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)d_tmax,    rays.tmaxes.data(),     n_rays * sizeof(float),  cudaMemcpyHostToDevice));

    Params params;
    params.handle = gas_handle;
    params.ray_origins = (float3*)d_origins;
    params.ray_directions = (float3*)d_dirs;
    params.ray_tmaxes = (float*)d_tmax;
    params.hits = (unsigned int*)d_hits;
    params.n_rays = n_rays;

    CUdeviceptr d_params = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_params, sizeof(Params)));
    CUDA_CHECK(cudaMemcpy((void*)d_params, &params, sizeof(Params), cudaMemcpyHostToDevice));

    // ── Warm-up launch ────────────────────────────────────────────────────
    CUstream stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    OPTIX_CHECK(optixLaunch(pipeline, stream, d_params, sizeof(Params), &sbt, n_rays, 1, 1));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // ── Timed iterations ──────────────────────────────────────────────────
    auto t_start = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; it++) {
        OPTIX_CHECK(optixLaunch(pipeline, stream, d_params, sizeof(Params), &sbt, n_rays, 1, 1));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto t_end = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double total_rays = (double)n_rays * n_iters;
    double rays_per_sec = total_rays / (elapsed_ms / 1000.0);

    // Verify some hits happened
    std::vector<unsigned int> hits(n_rays);
    CUDA_CHECK(cudaMemcpy(hits.data(), (void*)d_hits, n_rays * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    int n_hit = 0;
    for (auto h : hits) if (h) n_hit++;

    std::cout << "\nResults:\n"
              << "  total rays  = " << total_rays << "\n"
              << "  elapsed     = " << elapsed_ms << " ms\n"
              << "  per-launch  = " << (elapsed_ms / n_iters) << " ms\n"
              << "  rays/sec    = " << std::scientific << std::setprecision(3) << rays_per_sec << "\n"
              << "  blocked     = " << n_hit << " / " << n_rays << " ("
              << std::fixed << std::setprecision(1) << (100.0 * n_hit / n_rays) << "%)\n";

    // ── Cleanup ───────────────────────────────────────────────────────────
    cudaFree((void*)d_origins);
    cudaFree((void*)d_dirs);
    cudaFree((void*)d_tmax);
    cudaFree((void*)d_hits);
    cudaFree((void*)d_params);
    cudaFree((void*)d_rg);
    cudaFree((void*)d_ms);
    cudaFree((void*)d_hg);
    cudaFree((void*)d_gas);
    optixPipelineDestroy(pipeline);
    optixProgramGroupDestroy(hit_pg);
    optixProgramGroupDestroy(miss_pg);
    optixProgramGroupDestroy(raygen_pg);
    optixModuleDestroy(module);
    optixDeviceContextDestroy(context);
    cudaStreamDestroy(stream);
    return 0;
}
