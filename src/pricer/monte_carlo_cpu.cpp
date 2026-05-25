#include "pricer/monte_carlo_cpu.hpp"
#include <cmath>
#include <algorithm>
#include <tuple>

#ifdef HAVE_OPENMP
#  include <omp.h>
#endif

// ── PCG32 random number generator ────────────────────────────────────────────
// 64-bit state, 32-bit output. ~16 bytes of state — GPU-register-friendly.
struct PCG32 {
    uint64_t state;
    uint64_t inc;   // must be odd

    PCG32(uint64_t seed, uint64_t stream = 1) noexcept
        : state(0), inc((stream << 1u) | 1u) {
        next();
        state += seed;
        next();
    }

    uint32_t next() noexcept {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        uint32_t xsh = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xsh >> rot) | (xsh << ((-rot) & 31u));
    }

    // Uniform double in [0, 1) with 53-bit precision.
    double uniform() noexcept {
        uint64_t bits = (static_cast<uint64_t>(next()) << 21u)
                      | (static_cast<uint64_t>(next()) >> 11u);
        return static_cast<double>(bits) * (1.0 / static_cast<double>(1ULL << 53));
    }
};

// ── Box-Muller transform ─────────────────────────────────────────────────────
// Converts two independent U(0,1) samples to two independent N(0,1) samples.
static inline void box_muller(double u1, double u2,
                               double& z1, double& z2) noexcept {
    u1 = std::max(u1, 1e-300);   // guard against log(0)
    const double r     = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * M_PI * u2;
    z1 = r * std::cos(theta);
    z2 = r * std::sin(theta);
}

// ── Core MC pricing loop ──────────────────────────────────────────────────────
// Returns {discounted_price, std_error}.
// Produces exactly (N_paths/4)*4 effective path evaluations (rounded down).
// Each Box-Muller call yields two (Z, -Z) antithetic pairs, so 4 paths per BM call.
static std::pair<double, double>
price_loop(double S, double K, double drift, double diffusion,
           double discount, int N_paths, uint64_t seed) noexcept {
    PCG32 rng(seed);
    double sum = 0.0, sum_sq = 0.0;
    const int n_bm  = N_paths / 4;   // Box-Muller calls
    const int n_eff = n_bm * 2;       // antithetic pairs (2 per BM call)

    for (int i = 0; i < n_bm; ++i) {
        double z1, z2;
        box_muller(rng.uniform(), rng.uniform(), z1, z2);

        for (double z : {z1, z2}) {
            const double s_pos  = S * std::exp(drift + diffusion * z);
            const double s_neg  = S * std::exp(drift - diffusion * z);
            const double payoff = 0.5 * (std::max(s_pos - K, 0.0)
                                       + std::max(s_neg - K, 0.0));
            sum    += payoff;
            sum_sq += payoff * payoff;
        }
    }

    const double mean     = sum / n_eff;
    const double variance = sum_sq / n_eff - mean * mean;
    const double price    = discount * mean;
    const double std_err  = discount * std::sqrt(std::max(variance, 0.0) / n_eff);
    return {price, std_err};
}

// ── Public API ────────────────────────────────────────────────────────────────
MCResult mc_price_single(float S, float K, float r, float sigma, float T,
                         int N_paths, uint64_t seed,
                         bool compute_greeks) noexcept {
    const double dS     = S;
    const double dK     = K;
    const double dR     = r;
    const double dSigma = sigma;
    const double dT     = T;

    const double discount  = std::exp(-dR * dT);
    const double drift     = (dR - 0.5 * dSigma * dSigma) * dT;
    const double diffusion = dSigma * std::sqrt(dT);

    auto [price, std_err] = price_loop(dS, dK, drift, diffusion, discount, N_paths, seed);

    MCResult res{price, std_err, 0.0, 0.0};

    if (compute_greeks) {
        // Delta: central FD on spot price, ε = 1% of S
        const double eps_S = 0.01 * dS;
        const double drift_hi = drift;   // drift doesn't change with S
        auto [p_sh, _1] = price_loop(dS + eps_S, dK, drift_hi, diffusion, discount, N_paths, seed);
        auto [p_sl, _2] = price_loop(dS - eps_S, dK, drift_hi, diffusion, discount, N_paths, seed);
        res.delta = (p_sh - p_sl) / (2.0 * eps_S);

        // Vega: central FD on volatility, ε = 0.01 (1 vol point)
        const double eps_v   = 0.01;
        const double svu     = dSigma + eps_v;
        const double svd     = dSigma - eps_v;
        const double drift_v = (dR - 0.5 * dSigma * dSigma) * dT; // same drift at centre
        auto [p_vu, _3] = price_loop(dS, dK,
                                     (dR - 0.5 * svu * svu) * dT,
                                     svu * std::sqrt(dT),
                                     discount, N_paths, seed);
        auto [p_vd, _4] = price_loop(dS, dK,
                                     (dR - 0.5 * svd * svd) * dT,
                                     svd * std::sqrt(dT),
                                     discount, N_paths, seed);
        (void)drift_v;
        res.vega = (p_vu - p_vd) / (2.0 * eps_v);
    }

    return res;
}

void mc_price_surface_serial(OptionSurface& surface, int N_paths) {
    for (int i = 0; i < static_cast<int>(surface.points.size()); ++i) {
        auto& pt = surface.points[i];
        auto [price, std_err] = price_loop(
            surface.S, pt.K,
            (surface.r - 0.5 * pt.sigma * pt.sigma) * pt.T,
            pt.sigma * std::sqrt(pt.T),
            std::exp(-surface.r * pt.T),
            N_paths,
            static_cast<uint64_t>(i) * 6364136223846793005ULL);
        pt.price   = static_cast<float>(price);
        pt.std_err = static_cast<float>(std_err);
    }
}

void mc_price_surface_omp(OptionSurface& surface, int N_paths) {
#ifdef HAVE_OPENMP
    const int n = static_cast<int>(surface.points.size());
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; ++i) {
        auto& pt = surface.points[i];
        auto [price, std_err] = price_loop(
            surface.S, pt.K,
            (surface.r - 0.5 * pt.sigma * pt.sigma) * pt.T,
            pt.sigma * std::sqrt(pt.T),
            std::exp(-surface.r * pt.T),
            N_paths,
            static_cast<uint64_t>(i) * 6364136223846793005ULL);
        pt.price   = static_cast<float>(price);
        pt.std_err = static_cast<float>(std_err);
    }
#else
    mc_price_surface_serial(surface, N_paths);
#endif
}
