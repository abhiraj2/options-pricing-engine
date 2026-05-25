#include "pricer/black_scholes.hpp"
#include "pricer/normal_dist.hpp"
#include <cmath>
#include <algorithm>

BSResult black_scholes(const BSParams& p) noexcept {
    BSResult res{};
    const double S = p.S, K = p.K, r = p.r, sigma = p.sigma, T = p.T;
    const bool is_call = (p.type == OptionType::Call);
    const double discount = std::exp(-r * T);

    if (T <= 0.0) {
        res.price = is_call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
        if (is_call)  res.delta = (S > K) ? 1.0 : 0.0;
        else          res.delta = (S < K) ? -1.0 : 0.0;
        return res;
    }

    if (sigma <= 0.0) {
        const double fwd = S * std::exp(r * T);
        if (is_call) {
            res.price = std::max(fwd - K, 0.0) * discount;
            res.delta = (fwd > K) ? 1.0 : 0.0;
        } else {
            res.price = std::max(K - fwd, 0.0) * discount;
            res.delta = (fwd < K) ? -1.0 : 0.0;
        }
        return res;
    }

    const double sqrt_T       = std::sqrt(T);
    const double sigma_sqrt_T = sigma * sqrt_T;
    const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / sigma_sqrt_T;
    const double d2 = d1 - sigma_sqrt_T;

    const double Nd1  = norm_cdf(d1);
    const double Nd2  = norm_cdf(d2);
    const double Nnd1 = 1.0 - Nd1;   // N(-d1)
    const double Nnd2 = 1.0 - Nd2;   // N(-d2)
    const double npd1 = norm_pdf(d1); // N'(d1) — same for calls and puts

    const double Ke_rT = K * discount;

    // Gamma and vega are identical for calls and puts
    res.gamma = npd1 / (S * sigma_sqrt_T);
    res.vega  = S * sqrt_T * npd1;

    if (is_call) {
        res.price = S * Nd1  - Ke_rT * Nd2;
        res.delta = Nd1;
        res.theta = -(S * npd1 * sigma / (2.0 * sqrt_T)) - r * Ke_rT * Nd2;
        res.rho   =  K * T * discount * Nd2;
    } else {
        res.price = Ke_rT * Nnd2 - S * Nnd1;
        res.delta = Nd1 - 1.0;
        res.theta = -(S * npd1 * sigma / (2.0 * sqrt_T)) + r * Ke_rT * Nnd2;
        res.rho   = -K * T * discount * Nnd2;
    }

    return res;
}
