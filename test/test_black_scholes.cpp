#include <gtest/gtest.h>
#include <cmath>
#include "pricer/black_scholes.hpp"

// ── Hull reference values (Table from Options, Futures, and Other Derivatives)
// Verified ATM cases: S=100, K=100, r=0.05, σ=0.20, T=1.0
TEST(BlackScholes, ATMCall) {
    BSResult r = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Call});
    EXPECT_NEAR(r.price, 10.4506, 1e-3);
    EXPECT_NEAR(r.delta, 0.6368,  1e-3);
    EXPECT_NEAR(r.gamma, 0.0188,  1e-3);
    EXPECT_NEAR(r.vega,  37.524,  1e-2);
}

TEST(BlackScholes, ATMPut) {
    BSResult r = black_scholes({100, 100, 0.05, 0.20, 1.0, OptionType::Put});
    EXPECT_NEAR(r.price, 5.5735,  1e-3);
    EXPECT_NEAR(r.delta, -0.3632, 1e-3);
    EXPECT_NEAR(r.gamma, 0.0188,  1e-3);
    EXPECT_NEAR(r.vega,  37.524,  1e-2);
}

// ── Put-call parity: C - P = S - K·e^(-rT)
TEST(BlackScholes, PutCallParity) {
    const double S = 100, K = 95, r = 0.05, sigma = 0.30, T = 0.75;
    BSResult call = black_scholes({S, K, r, sigma, T, OptionType::Call});
    BSResult put  = black_scholes({S, K, r, sigma, T, OptionType::Put});
    double parity = S - K * std::exp(-r * T);
    EXPECT_NEAR(call.price - put.price, parity, 1e-10);
    // Delta parity: delta_call - delta_put = 1
    EXPECT_NEAR(call.delta - put.delta, 1.0, 1e-10);
    // Gamma and vega must match for call and put on the same underlying
    EXPECT_NEAR(call.gamma, put.gamma, 1e-12);
    EXPECT_NEAR(call.vega,  put.vega,  1e-12);
}

// ── Numerical gamma check: Γ ≈ (Δ(S+ε) - Δ(S-ε)) / (2ε)
TEST(BlackScholes, GammaIsDerivativeOfDelta) {
    const double S = 100, K = 100, r = 0.05, sigma = 0.20, T = 1.0;
    const double eps = 0.01;
    BSResult hi = black_scholes({S + eps, K, r, sigma, T, OptionType::Call});
    BSResult lo = black_scholes({S - eps, K, r, sigma, T, OptionType::Call});
    BSResult at = black_scholes({S,       K, r, sigma, T, OptionType::Call});
    double gamma_fd = (hi.delta - lo.delta) / (2.0 * eps);
    EXPECT_NEAR(at.gamma, gamma_fd, 1e-4);
}

// ── Numerical vega check: ν ≈ (C(σ+ε) - C(σ-ε)) / (2ε)
TEST(BlackScholes, VegaIsDerivativeOfPriceWrtSigma) {
    const double S = 100, K = 100, r = 0.05, sigma = 0.20, T = 1.0;
    const double eps = 1e-4;
    BSResult hi = black_scholes({S, K, r, sigma + eps, T, OptionType::Call});
    BSResult lo = black_scholes({S, K, r, sigma - eps, T, OptionType::Call});
    BSResult at = black_scholes({S, K, r, sigma,       T, OptionType::Call});
    double vega_fd = (hi.price - lo.price) / (2.0 * eps);
    EXPECT_NEAR(at.vega, vega_fd, 5e-4);  // A&S CDF precision limits FD accuracy
}

// ── Edge case: T = 0 → intrinsic value
TEST(BlackScholes, ExpiredCallITM) {
    BSResult r = black_scholes({110, 100, 0.05, 0.20, 0.0, OptionType::Call});
    EXPECT_NEAR(r.price, 10.0, 1e-10);
    EXPECT_NEAR(r.delta, 1.0,  1e-10);
}

TEST(BlackScholes, ExpiredCallOTM) {
    BSResult r = black_scholes({90, 100, 0.05, 0.20, 0.0, OptionType::Call});
    EXPECT_NEAR(r.price, 0.0, 1e-10);
    EXPECT_NEAR(r.delta, 0.0, 1e-10);
}

// ── Edge case: sigma = 0 → deterministic discounted payoff
TEST(BlackScholes, ZeroVolCallITM) {
    const double S = 100, K = 95, r = 0.05, T = 1.0;
    BSResult res = black_scholes({S, K, r, 0.0, T, OptionType::Call});
    double expected = (S * std::exp(r * T) - K) * std::exp(-r * T);  // = S - K·e^(-rT)
    EXPECT_NEAR(res.price, expected, 1e-10);
}

TEST(BlackScholes, ZeroVolCallOTM) {
    BSResult r = black_scholes({100, 110, 0.05, 0.0, 1.0, OptionType::Call});
    EXPECT_NEAR(r.price, 0.0, 1e-10);
}

// ── Deep ITM call: price ≈ S - K·e^(-rT), delta ≈ 1
TEST(BlackScholes, DeepITMCall) {
    BSResult r = black_scholes({200, 100, 0.05, 0.20, 1.0, OptionType::Call});
    double lower_bound = 200.0 - 100.0 * std::exp(-0.05);
    EXPECT_GT(r.price, lower_bound - 0.01);
    EXPECT_NEAR(r.delta, 1.0, 0.01);
}

// ── Deep OTM call: price ≈ 0, delta ≈ 0
TEST(BlackScholes, DeepOTMCall) {
    BSResult r = black_scholes({50, 100, 0.05, 0.20, 1.0, OptionType::Call});
    EXPECT_NEAR(r.price, 0.0, 0.01);
    EXPECT_NEAR(r.delta, 0.0, 0.01);
}
