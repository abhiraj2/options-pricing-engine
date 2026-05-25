// Objective-C++ bridge: C++ OptionSurface → Metal GPU dispatch → results
//
// The Metal kernel source below is identical to src/metal/kernels.metal.
// Keep them in sync manually (or add a CMake step to auto-embed the file).
// Using runtime compilation (newLibraryWithSource:) avoids requiring
// the Xcode app (xcrun metal); Metal.framework embeds its own compiler.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "metal/pricer_bridge.hpp"
#include <stdexcept>
#include <cstdio>

// ── Embedded kernel source ────────────────────────────────────────────────────
// Identical to src/metal/kernels.metal — keep in sync.
static const char* const kMetalSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct PricerParams {
    float    S;
    float    r;
    float    T_min;
    float    T_max;
    float    K_min;
    float    K_max;
    int      n_strikes;
    int      n_expiries;
    int      n_paths;
    uint     seed_base;
};

static inline uint pcg_advance(thread uint& state) {
    state     = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
static inline float uniform_f(thread uint& state) {
    return float(pcg_advance(state)) / float(0xFFFFFFFFu);
}
static inline float2 box_muller(thread uint& state) {
    float u1 = max(uniform_f(state), 1e-7f);
    float u2 = uniform_f(state);
    float r  = sqrt(-2.0f * log(u1));
    float th = 2.0f * M_PI_F * u2;
    return float2(r * cos(th), r * sin(th));
}

kernel void monte_carlo_pricer(
    device const PricerParams& params   [[ buffer(0) ]],
    device const float*        sigmas   [[ buffer(1) ]],
    device       float*        prices   [[ buffer(2) ]],
    device       float*        std_errs [[ buffer(3) ]],
    threadgroup  float*        tg_sum   [[ threadgroup(0) ]],
    threadgroup  float*        tg_sum2  [[ threadgroup(1) ]],
    uint3 tgid  [[ threadgroup_position_in_grid  ]],
    uint  tid   [[ thread_index_in_threadgroup   ]],
    uint3 tg_sz [[ threads_per_threadgroup       ]])
{
    const uint k_idx    = tgid.x;
    const uint t_idx    = tgid.y;
    const uint n_tg     = tg_sz.x;
    const uint node_idx = t_idx * uint(params.n_strikes) + k_idx;

    const float K = params.K_min
                  + float(k_idx) / float(params.n_strikes - 1)
                  * (params.K_max - params.K_min);
    const float T = params.T_min
                  + float(t_idx) / float(params.n_expiries - 1)
                  * (params.T_max - params.T_min);

    const float sigma     = sigmas[node_idx];
    const float drift     = (params.r - 0.5f * sigma * sigma) * T;
    const float diffusion = sigma * sqrt(T);
    const float discount  = exp(-params.r * T);

    uint rng = params.seed_base ^ (node_idx * 1664525u + tid);

    const int n_local = params.n_paths / int(n_tg);
    const int n_bm    = n_local / 4;

    float local_sum = 0.0f, local_sum2 = 0.0f;
    for (int i = 0; i < n_bm; ++i) {
        const float2 z = box_muller(rng);

        float sp = params.S * exp(drift + diffusion * z.x);
        float sn = params.S * exp(drift - diffusion * z.x);
        float p  = 0.5f * (max(sp - K, 0.0f) + max(sn - K, 0.0f));
        local_sum  += p;
        local_sum2 += p * p;

        sp = params.S * exp(drift + diffusion * z.y);
        sn = params.S * exp(drift - diffusion * z.y);
        p  = 0.5f * (max(sp - K, 0.0f) + max(sn - K, 0.0f));
        local_sum  += p;
        local_sum2 += p * p;
    }

    tg_sum [tid] = local_sum;
    tg_sum2[tid] = local_sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = n_tg / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            tg_sum [tid] += tg_sum [tid + stride];
            tg_sum2[tid] += tg_sum2[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        const int   n_eff = 2 * n_bm * int(n_tg);
        const float mean  = n_eff > 0 ? tg_sum[0]  / float(n_eff) : 0.0f;
        const float var   = n_eff > 0
                          ? max(tg_sum2[0] / float(n_eff) - mean * mean, 0.0f)
                          : 0.0f;
        prices  [node_idx] = discount * mean;
        std_errs[node_idx] = discount * sqrt(var / float(max(n_eff, 1)));
    }
}
)MSL";

// ── Impl ──────────────────────────────────────────────────────────────────────
struct MetalPricer::Impl {
    id<MTLDevice>               device   = nil;
    id<MTLCommandQueue>         queue    = nil;
    id<MTLComputePipelineState> pipeline = nil;
};

MetalPricer::MetalPricer() : impl_(std::make_unique<Impl>()) {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device)
        throw std::runtime_error("MetalPricer: no Metal device available");

    impl_->queue = [impl_->device newCommandQueue];

    NSError* err = nil;
    NSString* src = [NSString stringWithUTF8String:kMetalSource];
    id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src
                                                     options:nil
                                                       error:&err];
    if (!lib) {
        std::string msg = "MetalPricer: shader compilation failed: ";
        msg += err.localizedDescription.UTF8String;
        throw std::runtime_error(msg);
    }

    id<MTLFunction> fn = [lib newFunctionWithName:@"monte_carlo_pricer"];
    if (!fn)
        throw std::runtime_error("MetalPricer: kernel function not found");

    impl_->pipeline = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
    if (!impl_->pipeline) {
        std::string msg = "MetalPricer: pipeline creation failed: ";
        msg += err.localizedDescription.UTF8String;
        throw std::runtime_error(msg);
    }
}

MetalPricer::~MetalPricer() = default;

void MetalPricer::price_surface(OptionSurface& surface, int n_paths) {
    const int N          = static_cast<int>(surface.points.size());
    const int n_strikes  = surface.n_strikes;
    const int n_expiries = surface.n_expiries;

    // ── Allocate unified-memory buffers (no CPU↔GPU copy on Apple Silicon) ───
    auto alloc = [&](NSUInteger bytes) {
        return [impl_->device newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> params_buf  = alloc(sizeof(PricerParams));
    id<MTLBuffer> sigma_buf   = alloc(N * sizeof(float));
    id<MTLBuffer> price_buf   = alloc(N * sizeof(float));
    id<MTLBuffer> std_err_buf = alloc(N * sizeof(float));

    // ── Fill input buffers ────────────────────────────────────────────────────
    auto* sp = reinterpret_cast<PricerParams*>(params_buf.contents);
    sp->S          = surface.S;
    sp->r          = surface.r;
    sp->K_min      = surface.points[0].K;
    sp->K_max      = surface.points[n_strikes - 1].K;
    sp->T_min      = surface.points[0].T;
    sp->T_max      = surface.points.back().T;
    sp->n_strikes  = n_strikes;
    sp->n_expiries = n_expiries;
    sp->n_paths    = n_paths;
    sp->seed_base  = 0xDEADBEEFu;

    auto* sigmas = reinterpret_cast<float*>(sigma_buf.contents);
    for (int i = 0; i < N; ++i) sigmas[i] = surface.points[i].sigma;

    // ── Dispatch ──────────────────────────────────────────────────────────────
    constexpr NSUInteger kThreadsPerGroup = 64;
    // 64 floats × 2 buffers (tg_sum, tg_sum2) = 512 bytes threadgroup memory
    constexpr NSUInteger kTGMemBytes = kThreadsPerGroup * sizeof(float);

    id<MTLCommandBuffer>        cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pipeline];
    [enc setBuffer:params_buf  offset:0 atIndex:0];
    [enc setBuffer:sigma_buf   offset:0 atIndex:1];
    [enc setBuffer:price_buf   offset:0 atIndex:2];
    [enc setBuffer:std_err_buf offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:kTGMemBytes atIndex:0];  // tg_sum
    [enc setThreadgroupMemoryLength:kTGMemBytes atIndex:1];  // tg_sum2

    // One threadgroup per (K,T) node; 64 threads within each group.
    [enc dispatchThreadgroups:MTLSizeMake(n_strikes, n_expiries, 1)
        threadsPerThreadgroup:MTLSizeMake(kThreadsPerGroup, 1, 1)];

    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // ── Read results (already in CPU-accessible shared memory) ───────────────
    auto* prices   = reinterpret_cast<float*>(price_buf.contents);
    auto* std_errs = reinterpret_cast<float*>(std_err_buf.contents);
    for (int i = 0; i < N; ++i) {
        surface.points[i].price   = prices[i];
        surface.points[i].std_err = std_errs[i];
    }
}
