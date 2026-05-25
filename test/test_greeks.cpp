#include <gtest/gtest.h>
#include <cmath>
#include "pricer/monte_carlo_cpu.hpp"
#include "pricer/black_scholes.hpp"

// MC numerical delta should be within 0.005 of analytical delta.
TEST(Greeks, MCDeltaMatchesAnalytical) {
    BSResult bs = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Call});
    MCResult mc = mc_price_single(100, 100, 0.05, 0.20, 1.0, 100'000, 42,
                                  /*compute_greeks=*/true);
    EXPECT_NEAR(mc.delta, bs.delta, 0.005);
}

// MC numerical vega should be within 0.5% of analytical vega.
TEST(Greeks, MCVegaMatchesAnalytical) {
    BSResult bs = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Call});
    MCResult mc = mc_price_single(100, 100, 0.05, 0.20, 1.0, 100'000, 42,
                                  /*compute_greeks=*/true);
    double rel_err = std::abs(mc.vega - bs.vega) / bs.vega;
    EXPECT_LT(rel_err, 0.005);
}

// Analytical gamma = (delta(S+ε) - delta(S-ε)) / 2ε  via BS (already tested in
// test_black_scholes.cpp); here we verify delta consistency across strikes.
TEST(Greeks, AnalyticalDeltaMonotoneInStrike) {
    // Call delta decreases as strike rises (option becomes less likely to be ITM).
    BSResult lo = black_scholes({100, 90,  0.05, 0.20, 1.0, OptionType::Call});
    BSResult at = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Call});
    BSResult hi = black_scholes({100, 110, 0.05, 0.20, 1.0, OptionType::Call});
    EXPECT_GT(lo.delta, at.delta);
    EXPECT_GT(at.delta, hi.delta);
}

// Vega peaks near the forward ATM, and is smaller for deeply ITM or deeply OTM options.
// (Note: vega peaks at K = S·exp((r+σ²/2)T) ≈ 107, not at spot ATM K=S=100;
//  using sufficiently deep strikes to bracket the peak on both sides.)
TEST(Greeks, VegaSmallForDeepITMAndOTM) {
    BSResult deep_itm = black_scholes({100,  70, 0.05, 0.20, 1.0, OptionType::Call});
    BSResult atm      = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Call});
    BSResult deep_otm = black_scholes({100, 130, 0.05, 0.20, 1.0, OptionType::Call});
    EXPECT_GT(atm.vega, deep_itm.vega);
    EXPECT_GT(atm.vega, deep_otm.vega);
}
