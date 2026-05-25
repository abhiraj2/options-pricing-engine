#pragma once
#include "pricer/surface.hpp"
#include <memory>

// Parameters struct shared between C++ host and Metal kernel.
// All fields must remain 4-byte scalar types so the layout matches
// the identical struct in kernels.metal.
struct PricerParams {
    float    S;
    float    r;
    float    T_min;
    float    T_max;
    float    K_min;
    float    K_max;
    int      n_strikes;
    int      n_expiries;
    int      n_paths;     // total paths per option (distributed across 64 threads)
    uint32_t seed_base;
};

class MetalPricer {
public:
    MetalPricer();
    ~MetalPricer();
    void price_surface(OptionSurface& surface, int n_paths);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
