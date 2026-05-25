#pragma once
#include <cmath>

// Abramowitz & Stegun polynomial approximation, max absolute error < 7.5e-8
inline double norm_cdf(double x) noexcept {
    constexpr double a1 =  0.254829592;
    constexpr double a2 = -0.284496736;
    constexpr double a3 =  1.421413741;
    constexpr double a4 = -1.453152027;
    constexpr double a5 =  1.061405429;
    constexpr double p  =  0.3275911;
    int sign = (x < 0) ? -1 : 1;
    double ax = std::abs(x) / std::sqrt(2.0);
    double t  = 1.0 / (1.0 + p * ax);
    double y  = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t * std::exp(-ax*ax);
    return 0.5 * (1.0 + sign * y);
}

inline double norm_pdf(double x) noexcept {
    constexpr double inv_sqrt2pi = 0.3989422804014327;
    return inv_sqrt2pi * std::exp(-0.5 * x * x);
}
