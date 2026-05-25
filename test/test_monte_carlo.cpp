#include <gtest/gtest.h>
#include <cmath>
#include "pricer/monte_carlo_cpu.hpp"
#include "pricer/black_scholes.hpp"

static constexpr float  S     = 100.f;
static constexpr float  K     = 100.f;
static constexpr float  R     = 0.05f;
static constexpr float  SIGMA = 0.20f;
static constexpr float  T     = 1.0f;

// MC price should be within 5 standard errors of the closed-form value.
TEST(MonteCarlo, ConvergesToBSAt100kPaths) {
    MCResult mc = mc_price_single(S, K, R, SIGMA, T, 100'000, 42);
    BSResult bs = black_scholes({S, K, R, SIGMA, T, OptionType::Call});
    EXPECT_NEAR(mc.price, bs.price, 5.0 * mc.std_error);
}

// Standard error should decrease at 1/√N rate (slope ≈ -0.5 on log-log scale).
TEST(MonteCarlo, StdErrorConvergenceRate) {
    const uint64_t seed = 99;
    const int N1 =  1'000;
    const int N2 = 10'000;
    const int N3 = 100'000;
    MCResult r1 = mc_price_single(S, K, R, SIGMA, T, N1, seed);
    MCResult r2 = mc_price_single(S, K, R, SIGMA, T, N2, seed);
    MCResult r3 = mc_price_single(S, K, R, SIGMA, T, N3, seed);

    // std_error should decrease monotonically
    EXPECT_LT(r2.std_error, r1.std_error);
    EXPECT_LT(r3.std_error, r2.std_error);

    // Ratio should be ≈ sqrt(10) when N increases 10×
    const double expected = std::sqrt(10.0);
    EXPECT_NEAR(r1.std_error / r2.std_error, expected, expected * 0.30);
    EXPECT_NEAR(r2.std_error / r3.std_error, expected, expected * 0.30);
}

// Antithetic variates should give smaller std_error than the 1/sqrt(N_paths/2) plain MC bound.
TEST(MonteCarlo, AntitheticReducesStdError) {
    MCResult mc = mc_price_single(S, K, R, SIGMA, T, 10'000, 42);
    // ATM call payoff std dev ≈ σ_payoff; typical payoff std dev for ATM ≈ 15–20.
    // Plain MC std_error ≈ sigma_payoff / sqrt(N) ≈ 18 / sqrt(5000) ≈ 0.25
    // Antithetic should be noticeably smaller.
    EXPECT_LT(mc.std_error, 0.20);
    EXPECT_GT(mc.std_error, 1e-6);  // should not be suspiciously zero
}

// Serial surface pricer should give prices close to BS closed-form.
TEST(MonteCarlo, SurfacePricesMatchBS) {
    auto surface = OptionSurface::build(100.0f, 0.05f, 10, 10);  // small grid for speed
    bs_price_surface(surface);  // fill reference prices
    std::vector<float> ref_prices(surface.points.size());
    for (size_t i = 0; i < surface.points.size(); ++i)
        ref_prices[i] = surface.points[i].price;

    mc_price_surface_serial(surface, 50'000);

    // Each MC estimate has a reported std_error; the true price should fall
    // within ~5 standard errors with overwhelming probability.
    int n_checked = 0;
    for (size_t i = 0; i < surface.points.size(); ++i) {
        float ref = ref_prices[i];
        if (ref < 0.10f) continue;  // skip near-zero OTM options
        const float& pt_price   = surface.points[i].price;
        const float& pt_std_err = surface.points[i].std_err;
        float abs_err = std::abs(pt_price - ref);
        EXPECT_LT(abs_err, 5.0f * pt_std_err)
            << "option " << i << " ref=" << ref
            << " mc=" << pt_price << " std_err=" << pt_std_err;
        ++n_checked;
    }
    EXPECT_GT(n_checked, 0);
}
