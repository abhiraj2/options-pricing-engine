// GPU Monte Carlo options pricer — Apple Metal Shading Language
//
// Dispatch layout:
//   threadgroupsPerGrid = {n_strikes, n_expiries, 1}   one threadgroup per (K,T) node
//   threadsPerThreadgroup = {64, 1, 1}                 64 threads simulate paths in parallel
//
// THIS FILE IS THE CANONICAL KERNEL SOURCE.
// The same source is embedded as a raw string in pricer_bridge.mm for runtime
// compilation (used when the offline .metallib is absent).  Keep both in sync.

#include <metal_stdlib>
using namespace metal;

// Must exactly match PricerParams in include/metal/pricer_bridge.hpp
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

// ── PCG-style hash RNG ────────────────────────────────────────────────────────
// 32-bit state; ~16 bytes — fits entirely in registers.
// Matches the spirit of PCG64 used on the CPU (different permutation, same quality).
static inline uint pcg_advance(thread uint& state) {
    state     = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float uniform_f(thread uint& state) {
    return float(pcg_advance(state)) / float(0xFFFFFFFFu);
}

// ── Box-Muller: two U(0,1) → two N(0,1) ──────────────────────────────────────
static inline float2 box_muller(thread uint& state) {
    float u1 = max(uniform_f(state), 1e-7f);   // guard log(0)
    float u2 = uniform_f(state);
    float r  = sqrt(-2.0f * log(u1));
    float th = 2.0f * M_PI_F * u2;
    return float2(r * cos(th), r * sin(th));
}

// ── Main kernel ───────────────────────────────────────────────────────────────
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
    const uint n_tg     = tg_sz.x;                                   // 64
    const uint node_idx = t_idx * uint(params.n_strikes) + k_idx;

    // Reconstruct K and T from grid indices (same interpolation as CPU build()).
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

    // Unique per-(node,thread) RNG seed — diversifies across both dimensions.
    uint rng = params.seed_base ^ (node_idx * 1664525u + tid);

    // Per-thread path budget:
    //   n_local = n_paths / n_tg          paths per thread
    //   n_bm    = n_local / 4             Box-Muller calls:
    //                                       /2 because BM yields z.x and z.y
    //                                       /2 because each z used for antithetic pair
    //   Effective samples per thread = 2 * n_bm  (one per BM branch)
    const int n_local = params.n_paths / int(n_tg);
    const int n_bm    = n_local / 4;

    float local_sum = 0.0f, local_sum2 = 0.0f;

    for (int i = 0; i < n_bm; ++i) {
        const float2 z = box_muller(rng);

        // Branch z.x — antithetic pair (z.x, -z.x)
        float sp = params.S * exp(drift + diffusion * z.x);
        float sn = params.S * exp(drift - diffusion * z.x);
        float p  = 0.5f * (max(sp - K, 0.0f) + max(sn - K, 0.0f));
        local_sum  += p;
        local_sum2 += p * p;

        // Branch z.y — antithetic pair (z.y, -z.y)
        sp = params.S * exp(drift + diffusion * z.y);
        sn = params.S * exp(drift - diffusion * z.y);
        p  = 0.5f * (max(sp - K, 0.0f) + max(sn - K, 0.0f));
        local_sum  += p;
        local_sum2 += p * p;
    }

    // ── Threadgroup tree reduction ────────────────────────────────────────────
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

    // ── Thread 0 writes the final discounted price and standard error ─────────
    if (tid == 0) {
        const int   n_eff = 2 * n_bm * int(n_tg);   // total antithetic-pair samples
        const float mean  = n_eff > 0 ? tg_sum[0]  / float(n_eff) : 0.0f;
        const float var   = n_eff > 0 ? max(tg_sum2[0] / float(n_eff) - mean * mean, 0.0f)
                                      : 0.0f;
        prices  [node_idx] = discount * mean;
        std_errs[node_idx] = discount * sqrt(var / float(max(n_eff, 1)));
    }
}
