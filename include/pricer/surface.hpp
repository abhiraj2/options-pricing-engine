#pragma once
#include <vector>
#include <cmath>

struct SurfacePoint {
    float K;
    float T;
    float sigma;
    float price;
    float delta;
    float vega;
    float std_err;   // filled by MC pricers
};

class OptionSurface {
public:
    // Builds an n_strikes × n_expiries grid.
    // Strikes: [0.7S, 1.3S], expiries: [1 week, 2 years].
    // Implied vol follows a quadratic smile: σ = σ_atm + skew·ln(K/S) + smile·ln(K/S)²
    static OptionSurface build(float S, float r,
                               int n_strikes  = 100,
                               int n_expiries = 100);

    std::vector<SurfacePoint> points;  // row-major: [expiry][strike]
    float S          = 0.0f;
    float r          = 0.0f;
    int   n_strikes  = 0;
    int   n_expiries = 0;
};

// Prices every surface point as a European call using closed-form Black-Scholes.
void bs_price_surface(OptionSurface& surface);
