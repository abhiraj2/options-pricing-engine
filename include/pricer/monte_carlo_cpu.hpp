#pragma once
#include "surface.hpp"
#include <cstdint>

struct MCResult {
    double price;
    double std_error;
    double delta;   // finite-difference bump-and-reprice (0 if compute_greeks=false)
    double vega;    // finite-difference bump-and-reprice (0 if compute_greeks=false)
};

// Price a single European call with antithetic variates.
// When compute_greeks=true, delta and vega are computed via central FD (5 MC runs total).
MCResult mc_price_single(float S, float K, float r, float sigma, float T,
                         int N_paths, uint64_t seed = 42,
                         bool compute_greeks = false) noexcept;

// Price all options on the surface (call options, single-threaded).
void mc_price_surface_serial(OptionSurface& surface, int N_paths);

// Price all options on the surface (OpenMP-parallel; falls back to serial if OMP absent).
void mc_price_surface_omp(OptionSurface& surface, int N_paths);
