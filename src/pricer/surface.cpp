#include "pricer/surface.hpp"
#include "pricer/black_scholes.hpp"
#include <cmath>

OptionSurface OptionSurface::build(float S, float r, int n_strikes, int n_expiries) {
    OptionSurface surf;
    surf.S          = S;
    surf.r          = r;
    surf.n_strikes  = n_strikes;
    surf.n_expiries = n_expiries;
    surf.points.reserve(n_strikes * n_expiries);

    constexpr float sigma_atm = 0.20f;
    constexpr float skew      = -0.05f;
    constexpr float smile     =  0.10f;

    const float K_min = 0.7f * S;
    const float K_max = 1.3f * S;
    const float T_min = 1.0f / 52.0f;
    const float T_max = 2.0f;

    for (int ti = 0; ti < n_expiries; ++ti) {
        float T = (n_expiries == 1)
                ? T_min
                : T_min + static_cast<float>(ti) / static_cast<float>(n_expiries - 1)
                          * (T_max - T_min);
        for (int ki = 0; ki < n_strikes; ++ki) {
            float K = (n_strikes == 1)
                    ? S
                    : K_min + static_cast<float>(ki) / static_cast<float>(n_strikes - 1)
                              * (K_max - K_min);
            float lm    = std::log(K / S);
            float sigma = sigma_atm + skew * lm + smile * lm * lm;
            if (sigma < 0.01f) sigma = 0.01f;  // floor to avoid degenerate cases
            surf.points.push_back({K, T, sigma, 0.0f, 0.0f, 0.0f, 0.0f});
        }
    }

    return surf;
}

void bs_price_surface(OptionSurface& surface) {
    for (auto& pt : surface.points) {
        BSResult res = black_scholes({
            static_cast<double>(surface.S),
            static_cast<double>(pt.K),
            static_cast<double>(surface.r),
            static_cast<double>(pt.sigma),
            static_cast<double>(pt.T),
            OptionType::Call
        });
        pt.price = static_cast<float>(res.price);
        pt.delta = static_cast<float>(res.delta);
        pt.vega  = static_cast<float>(res.vega);
    }
}
