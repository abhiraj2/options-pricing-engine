#pragma once

enum class OptionType { Call, Put };

struct BSParams {
    double S;      // spot price
    double K;      // strike
    double r;      // risk-free rate (annualised, continuously compounded)
    double sigma;  // implied volatility (annualised)
    double T;      // time to expiry (years)
    OptionType type;
};

struct BSResult {
    double price;
    double delta;
    double gamma;
    double vega;
    double theta;  // per year
    double rho;
};

// Computes price and all five Greeks in a single pass.
BSResult black_scholes(const BSParams& p) noexcept;
