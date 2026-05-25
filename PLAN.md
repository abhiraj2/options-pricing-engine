# GPU-Accelerated Options Pricer — Project Plan

> **Goal:** Build a GPU-parallelised Monte Carlo options pricer in C++/Metal that prices a full implied-volatility surface (10,000+ option contracts) in milliseconds, computes Black-Scholes Greeks analytically, and validates results against closed-form solutions — producing a benchmarked, documented GitHub project that bridges your HPC background directly into quant finance vocabulary for QR/QD interviews.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Background — The Maths](#2-background--the-maths)
3. [System Architecture](#3-system-architecture)
4. [Repository Structure](#4-repository-structure)
5. [Week-by-Week Build Plan](#5-week-by-week-build-plan)
   - [Week 1 — CPU Baseline: Black-Scholes Closed-Form + Greeks](#week-1--cpu-baseline-black-scholes-closed-form--greeks)
   - [Week 2 — Monte Carlo Engine: CPU First, Then GPU](#week-2--monte-carlo-engine-cpu-first-then-gpu)
   - [Week 3 — Metal GPU Kernel + Full Volatility Surface](#week-3--metal-gpu-kernel--full-volatility-surface)
6. [macOS GPU Stack — Why Metal, Not CUDA](#6-macos-gpu-stack--why-metal-not-cuda)
7. [Key Design Decisions](#7-key-design-decisions)
8. [Performance Targets](#8-performance-targets)
9. [Toolchain & Build Setup](#9-toolchain--build-setup)
10. [Testing & Validation Strategy](#10-testing--validation-strategy)
11. [References](#11-references)
12. [Resume Bullet](#12-resume-bullet)

---

## 1. Project Overview

| Property            | Detail                                                              |
|---------------------|---------------------------------------------------------------------|
| Language            | C++20 (host) + Metal Shading Language / MSL (GPU kernels)          |
| GPU API             | Apple Metal (replaces CUDA on macOS — see §6)                      |
| CPU fallback        | OpenMP-parallelised C++ (same algorithm, portable)                  |
| Pricing model       | Black-Scholes (European calls and puts)                             |
| Numerical method    | Monte Carlo simulation + closed-form analytical solution            |
| Greeks              | Delta, Gamma, Vega, Theta, Rho — analytical + finite-difference MC |
| Surface scope       | Full implied-volatility surface: 100 strikes × 100 expiries = 10k+ |
| Validation          | MC prices vs closed-form BS (< 0.01% error at N = 1M paths)        |
| Build system        | CMake 3.20+, Apple Clang 15+, Xcode 15+                            |
| Duration            | 3 weeks, ~10–12 hours/week                                          |

### What this project demonstrates

- GPU compute kernel authoring (Metal Shading Language — conceptually identical to CUDA C)
- Massively parallel Monte Carlo simulation (millions of independent price paths)
- Quant finance fundamentals: Black-Scholes model, Greeks, volatility surface, risk-neutral pricing
- CPU/GPU result validation and numerical precision analysis
- Threadgroup memory optimisation, SIMD vectorisation (`float4`), occupancy tuning
- Benchmarking methodology: speedup ratios, throughput (paths/sec), convergence plots

---

## 2. Background — The Maths

Read this section once before writing any code. It is short and everything downstream depends on it.

### 2.1 Black-Scholes closed-form (European options)

The Black-Scholes price of a European call option is:

```
C = S·N(d₁) − K·e^(−rT)·N(d₂)

d₁ = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
d₂ = d₁ − σ·√T
```

where:
- `S` = current stock price
- `K` = strike price
- `r` = risk-free interest rate (continuously compounded)
- `T` = time to expiry in years
- `σ` = implied volatility (annualised)
- `N(·)` = cumulative standard normal distribution

Put price via put-call parity:

```
P = K·e^(−rT)·N(−d₂) − S·N(−d₁)
```

This is your **ground truth**. The Monte Carlo engine must converge to these prices.

### 2.2 Monte Carlo pricing

Under the risk-neutral measure, the stock price at expiry follows:

```
S_T = S · exp[(r − σ²/2)·T + σ·√T·Z]    where Z ~ N(0,1)
```

The call option price is the discounted expected payoff:

```
C ≈ e^(−rT) · (1/N) · Σ max(S_T^(i) − K, 0)
```

This is embarrassingly parallel — each path `i` is independent. This is why GPUs are ideal: you run millions of paths simultaneously.

**Variance reduction:** Antithetic variates — for each random draw `Z`, also compute the path with `−Z`. This halves variance at no extra RNG cost, roughly doubling convergence rate.

### 2.3 Greeks

The Greeks measure sensitivity of the option price to its inputs:

| Greek   | Sensitivity to | Analytical formula                     |
|---------|----------------|----------------------------------------|
| Delta   | Stock price S  | `N(d₁)` for calls, `N(d₁) − 1` for puts |
| Gamma   | Delta (2nd order of S) | `N'(d₁) / (S·σ·√T)`          |
| Vega    | Volatility σ   | `S·√T·N'(d₁)`                         |
| Theta   | Time T (decay) | `−[S·N'(d₁)·σ/(2√T)] − r·K·e^(−rT)·N(d₂)` |
| Rho     | Interest rate r| `K·T·e^(−rT)·N(d₂)` for calls         |

where `N'(x) = (1/√(2π))·e^(−x²/2)` is the standard normal PDF.

Implement these analytically first. Then also compute Delta and Vega via Monte Carlo bump-and-reprice (finite difference) as a validation.

### 2.4 The volatility surface

In practice, implied volatility `σ` is not constant — it varies with strike and expiry. The implied-volatility surface is the 2D grid `σ(K, T)`. Your GPU's job is to price every node of this grid simultaneously, replacing what would be a nested loop on the CPU.

```
for K in [0.7S, 0.8S, ..., 1.3S]    ← 100 strikes
  for T in [1/52, 2/52, ..., 2.0]   ← 100 weekly expiries
    price[K][T] = MC_price(S, K, r, σ(K,T), T, N_paths)
```

10,000 calls launched as one GPU dispatch — each thread handles one (K, T) pair.

---

## 3. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Host (C++20)                               │
│  Surface generator — builds (K, T, σ) parameter grid         │
│  CPU reference pricer — closed-form BS + Greeks               │
│  CPU Monte Carlo — OpenMP-parallelised baseline               │
│  Validator — relative error CPU vs GPU, MC vs analytical      │
└───────────────────────────┬──────────────────────────────────┘
                            │  MTLBuffer (unified memory)
┌───────────────────────────▼──────────────────────────────────┐
│                    Metal GPU (MSL)                             │
│  Kernel: monte_carlo_pricer                                   │
│  · One threadgroup per (K, T) pair on the vol surface         │
│  · Threads within group simulate independent price paths      │
│  · Threadgroup memory reduction → sum payoffs                 │
│  · Antithetic variates for variance reduction                 │
│  · Outputs: price, delta (bump), vega (bump), std error       │
└───────────────────────────┬──────────────────────────────────┘
                            │  results back to host
┌───────────────────────────▼──────────────────────────────────┐
│                    Output Layer                                │
│  Implied-vol surface heatmap (Python/matplotlib)              │
│  Convergence plot: MC error vs N_paths (log-log)              │
│  Speedup chart: CPU serial vs CPU OpenMP vs GPU               │
│  Greeks surface: Delta, Gamma, Vega across (K, T)             │
└──────────────────────────────────────────────────────────────┘
```

### Memory model on Apple Silicon

Apple Silicon (M1/M2/M3/M4) uses **unified memory** — CPU and GPU share the same physical RAM. There is no `cudaMemcpy` equivalent; `MTLBuffer` objects allocated with `MTLResourceStorageModeShared` are directly accessible from both CPU and GPU with no copy. This is a significant advantage over discrete GPU architectures and makes the host/device interface much simpler.

---

## 4. Repository Structure

```
gpu-options-pricer/
├── CMakeLists.txt
├── PLAN.md                          ← this file
├── README.md                        ← benchmark results, convergence plots, usage
│
├── include/
│   ├── pricer/
│   │   ├── black_scholes.hpp        ← closed-form BS price + Greeks (CPU)
│   │   ├── normal_dist.hpp          ← fast N(x) and N'(x) implementations
│   │   ├── monte_carlo_cpu.hpp      ← OpenMP MC pricer (CPU baseline)
│   │   └── surface.hpp              ← OptionSurface: (K, T, σ) grid builder
│   └── metal/
│       └── pricer_bridge.hpp        ← Obj-C++ bridge: C++ → Metal dispatch
│
├── src/
│   ├── main.cpp                     ← entry point: run all three pricers, validate
│   ├── pricer/
│   │   ├── black_scholes.cpp
│   │   ├── normal_dist.cpp
│   │   └── monte_carlo_cpu.cpp
│   └── metal/
│       ├── pricer_bridge.mm         ← Objective-C++: Metal device, pipeline, dispatch
│       └── kernels.metal            ← MSL GPU kernel (the core GPU file)
│
├── bench/
│   ├── bench_pricer.cpp             ← Google Benchmark: CPU serial vs OMP vs GPU
│   └── results/                     ← committed JSON benchmark results
│
├── test/
│   ├── test_black_scholes.cpp       ← unit tests: known BS values from literature
│   ├── test_monte_carlo.cpp         ← convergence: MC error vs N_paths
│   └── test_greeks.cpp              ← finite-difference Greeks vs analytical
│
├── scripts/
│   ├── plot_surface.py              ← matplotlib heatmap of vol surface + prices
│   ├── plot_convergence.py          ← MC error convergence log-log plot
│   └── plot_speedup.py              ← CPU vs GPU speedup bar chart
│
└── data/
    └── vol_surface_sample.csv       ← example implied-vol surface (AAPL-like)
```

---

## 5. Week-by-Week Build Plan

---

### Week 1 — CPU Baseline: Black-Scholes Closed-Form + Greeks

**Goal:** Implement a correct, well-tested closed-form BS pricer and Greeks calculator in C++. This is both the correctness baseline for later GPU validation and the first meaningful quant finance code in the project.

**Estimated time:** ~10 hours

#### Step 1.1 — Normal distribution functions (1 h)

You need two functions throughout the project:

```cpp
// include/pricer/normal_dist.hpp
#pragma once
#include <cmath>

// Cumulative standard normal distribution — Abramowitz & Stegun approximation
// Max error < 7.5e-8, suitable for financial calculations
inline double norm_cdf(double x) noexcept {
    constexpr double a1 =  0.254829592;
    constexpr double a2 = -0.284496736;
    constexpr double a3 =  1.421413741;
    constexpr double a4 = -1.453152027;
    constexpr double a5 =  1.061405429;
    constexpr double p  =  0.327591100;
    int sign = (x < 0) ? -1 : 1;
    x = std::abs(x) / std::sqrt(2.0);
    double t = 1.0 / (1.0 + p * x);
    double y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1)*t * std::exp(-x*x);
    return 0.5 * (1.0 + sign * y);
}

// Standard normal PDF
inline double norm_pdf(double x) noexcept {
    constexpr double inv_sqrt2pi = 0.3989422804014327;
    return inv_sqrt2pi * std::exp(-0.5 * x * x);
}
```

You will also need a GPU-side version of this in MSL for Week 3. The same polynomial approximation works in MSL — write it once in a shared `.metal` header.

#### Step 1.2 — Black-Scholes pricer (2 h)

```cpp
// include/pricer/black_scholes.hpp
#pragma once
#include <cmath>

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
    double theta;
    double rho;
};

// Returns price and all Greeks in one pass (d1, d2 computed once)
BSResult black_scholes(const BSParams& p) noexcept;
```

Implement in `black_scholes.cpp`. Compute `d1` and `d2` once and reuse across price + all Greeks — they share the same intermediate values.

#### Step 1.3 — Validation against known values (2 h)

Use these reference values from the options pricing literature (verify yours matches to 4 decimal places):

| S     | K     | r    | σ    | T    | Type | Price    | Delta  | Gamma  | Vega   |
|-------|-------|------|------|------|------|----------|--------|--------|--------|
| 100   | 100   | 0.05 | 0.20 | 1.0  | Call | 10.4506  | 0.6368 | 0.0188 | 37.524 |
| 100   | 100   | 0.05 | 0.20 | 1.0  | Put  | 5.5735   | -0.3632| 0.0188 | 37.524 |
| 100   | 110   | 0.05 | 0.25 | 0.5  | Call | 4.0628   | 0.3868 | 0.0276 | 24.668 |
| 100   | 90    | 0.05 | 0.15 | 0.25 | Put  | 0.2965   | -0.1107| 0.0375 | 8.319  |

These come from Hull's *Options, Futures, and Other Derivatives* (standard reference). Write GoogleTest cases asserting `std::abs(result - expected) < 1e-3` for each.

#### Step 1.4 — Volatility surface generator (2 h)

```cpp
// include/pricer/surface.hpp
#pragma once
#include <vector>

struct SurfacePoint {
    float K;        // strike
    float T;        // expiry (years)
    float sigma;    // implied vol at this (K, T)
    float price;    // to be filled by pricer
    float delta;
    float vega;
    float std_err;  // MC standard error (filled by MC pricer)
};

class OptionSurface {
public:
    // Build a 100×100 grid of (K, T) pairs
    // strikes: moneyness range [0.7S, 1.3S] in 100 steps
    // expiries: [1 week, 2 years] in 100 steps
    // sigma: parameterised vol smile (see below)
    static OptionSurface build(float S, float r,
                               int n_strikes = 100,
                               int n_expiries = 100);

    std::vector<SurfacePoint> points;  // flat array, size n_strikes × n_expiries
    float S, r;
};
```

For the implied-vol smile, use a simple quadratic parameterisation:

```
σ(K, T) = σ_atm + skew · ln(K/S) + smile · ln(K/S)²
```

with `σ_atm = 0.20`, `skew = -0.05`, `smile = 0.10`. This produces a realistic volatility smile — lower vols for in-the-money calls, higher for out-of-the-money. You can read real vol surface data from the sample CSV in `data/` once the plumbing exists.

#### Step 1.5 — CPU surface pricer (1 h)

Loop over all `SurfacePoint`s in `OptionSurface::points`, call `black_scholes()`, and fill `price`, `delta`, `vega`. This is the single-threaded CPU baseline used in the speedup benchmark.

#### Step 1.6 — Plotting scaffold (2 h)

Write `scripts/plot_surface.py` to render a heatmap of the vol surface and price surface using matplotlib. You will fill it with real data in Week 3, but setting up the axes now saves time later.

```python
# scripts/plot_surface.py
import numpy as np, matplotlib.pyplot as plt, pandas as pd, sys

df = pd.read_csv(sys.argv[1])  # K, T, sigma, price, delta, vega
Z  = df.pivot(index='T', columns='K', values='price').values
K  = sorted(df['K'].unique())
T  = sorted(df['T'].unique())

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col, title in zip(axes, ['sigma','price','delta'],
                           ['Implied vol surface','Call price surface','Delta surface']):
    Z = df.pivot(index='T', columns='K', values=col).values
    im = ax.imshow(Z, origin='lower', aspect='auto',
                   extent=[min(K), max(K), min(T), max(T)])
    plt.colorbar(im, ax=ax)
    ax.set(xlabel='Strike K', ylabel='Expiry T (years)', title=title)
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=150)
```

#### Milestone 1 checklist

- [ ] `black_scholes()` matches all 4 reference values to < 0.001 (GoogleTest)
- [ ] All 5 Greeks (Delta, Gamma, Vega, Theta, Rho) implemented and tested
- [ ] `OptionSurface::build()` produces a 10,000-point grid with a realistic vol smile
- [ ] CPU closed-form surface pricer prices 10,000 options and outputs a CSV
- [ ] Plotting script renders the vol surface heatmap correctly

---

### Week 2 — Monte Carlo Engine: CPU First, Then GPU

**Goal:** Implement a correct Monte Carlo pricer on CPU (single-threaded then OpenMP), validate convergence against Week 1 closed-form prices, and measure the CPU baseline performance that the GPU will beat.

**Estimated time:** ~12 hours

#### Step 2.1 — Single-threaded MC pricer (3 h)

```cpp
// include/pricer/monte_carlo_cpu.hpp
#pragma once
#include "surface.hpp"

struct MCResult {
    double price;
    double std_error;  // σ / √N — the MC sampling error
    double delta;      // via bump-and-reprice: (C(S+ε) - C(S-ε)) / 2ε
    double vega;       // via bump-and-reprice: (C(σ+ε) - C(σ-ε)) / 2ε
};

// Price one option with N_paths paths.
// Uses antithetic variates for variance reduction.
MCResult mc_price_single(float S, float K, float r, float sigma, float T,
                         int N_paths, uint64_t seed = 42) noexcept;

// Price an entire surface (single-threaded)
void mc_price_surface_serial(OptionSurface& surface, int N_paths);

// Price an entire surface (OpenMP parallel)
void mc_price_surface_omp(OptionSurface& surface, int N_paths);
```

Core inner loop — this is what every GPU thread will also do:

```cpp
MCResult mc_price_single(float S, float K, float r, float sigma, float T,
                         int N_paths, uint64_t seed) noexcept {
    // Use a fast, good-quality RNG — xoshiro256++ or PCG
    // (NOT std::mt19937 on the hot path — it's slow and non-vectorisable)
    double discount = std::exp(-r * T);
    double drift    = (r - 0.5 * sigma * sigma) * T;
    double diffusion = sigma * std::sqrt(T);

    double sum = 0.0, sum_sq = 0.0;
    int n_effective = N_paths / 2;  // antithetic pairs

    for (int i = 0; i < n_effective; ++i) {
        double z   = sample_standard_normal(rng);    // Box-Muller or ziggurat
        double s_t_pos = S * std::exp(drift + diffusion * z);
        double s_t_neg = S * std::exp(drift - diffusion * z);  // antithetic
        double payoff = 0.5 * (std::max(s_t_pos - K, 0.0) +
                                std::max(s_t_neg - K, 0.0));
        sum    += payoff;
        sum_sq += payoff * payoff;
    }

    double price    = discount * sum / n_effective;
    double variance = (sum_sq / n_effective - (sum / n_effective) * (sum / n_effective));
    double std_err  = discount * std::sqrt(variance / n_effective);
    return {price, std_err, 0.0, 0.0};
}
```

**RNG choice matters.** `std::mt19937` has a very large state (2.5 KB) that thrashes the cache when initialised per-thread or per-option. Use PCG64 or xoshiro256++ — both are < 32 bytes of state, extremely fast, and have excellent statistical properties for Monte Carlo.

#### Step 2.2 — Box-Muller normal sampling (1 h)

```cpp
// Standard normal via Box-Muller transform
// Returns two independent N(0,1) samples from two U(0,1) inputs
inline std::pair<double,double> box_muller(double u1, double u2) noexcept {
    double r = std::sqrt(-2.0 * std::log(u1));
    double theta = 2.0 * M_PI * u2;
    return {r * std::cos(theta), r * std::sin(theta)};
}
```

Box-Muller is straightforward to port to Metal MSL — you will use the same formula in the GPU kernel.

#### Step 2.3 — Convergence validation (2 h)

For a single ATM option (`S=100, K=100, r=0.05, σ=0.20, T=1.0`), price it with increasing `N_paths`:

```
N_paths:    100    1k    10k    100k    1M
MC price: [...]  [...]  [...] [...]  [10.448]
BS exact: 10.4506
Rel error: [...]  [...]  [...] [...]  [< 0.01%]
```

Plot MC error vs `N_paths` on a log-log scale. The slope should be −0.5 (MC converges as `1/√N`). This plot goes in the README — it demonstrates you understand MC convergence, which is a standard QR interview question.

Write a GoogleTest that asserts MC price is within `5 × std_error` of the BS closed form for `N_paths = 100,000` (this should pass with very high probability by the central limit theorem).

#### Step 2.4 — OpenMP surface pricer (1 h)

```cpp
void mc_price_surface_omp(OptionSurface& surface, int N_paths) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < (int)surface.points.size(); ++i) {
        auto& pt = surface.points[i];
        auto res = mc_price_single(surface.S, pt.K, surface.r,
                                   pt.sigma, pt.T, N_paths,
                                   /*seed=*/i * 6364136223846793005ULL);
        pt.price   = res.price;
        pt.std_err = res.std_error;
    }
}
```

Each option gets a different seed derived from its index (a common technique for reproducible parallel MC). Use `schedule(dynamic, 16)` because ATM options take slightly longer than deep OTM options.

**macOS note:** Enable OpenMP with Homebrew LLVM — Apple's bundled Clang does not include OpenMP:

```bash
brew install llvm libomp
export CC=$(brew --prefix llvm)/bin/clang
export CXX=$(brew --prefix llvm)/bin/clang++
```

#### Step 2.5 — CPU benchmark (2 h)

Measure wall-clock time for:

| Configuration             | N_paths | Surface size | Time |
|---------------------------|---------|--------------|------|
| CPU serial (single thread)| 10,000  | 10,000 pts   | ?    |
| CPU OpenMP (N cores)       | 10,000  | 10,000 pts   | ?    |

Record these in `BENCHMARKS.md`. They are the denominator for your GPU speedup ratio.

#### Step 2.6 — Greeks via finite difference (1 h)

Bump-and-reprice: perturb `S` by a small `ε = 0.01 · S` and reprice:

```cpp
// Numerical Delta
double delta_fd = (mc_price_single(S+eps, K, r, sigma, T, N).price -
                   mc_price_single(S-eps, K, r, sigma, T, N).price) / (2 * eps);
```

Assert `|delta_fd - delta_analytical| < 0.005` for N = 100,000 paths. Include this test in `test_greeks.cpp`.

#### Milestone 2 checklist

- [ ] MC pricer converges to BS closed-form within 0.01% at N = 1M paths
- [ ] Convergence log-log plot shows slope ≈ −0.5
- [ ] MC error is within 5 σ of BS price at N = 100k (GoogleTest)
- [ ] OpenMP pricer prices full 10,000-point surface correctly
- [ ] CPU serial vs CPU OpenMP speedup measured and recorded
- [ ] Numerical Delta and Vega within 0.005 of analytical values

---

### Week 3 — Metal GPU Kernel + Full Volatility Surface

**Goal:** Port the MC pricer to an Apple Metal GPU kernel, dispatch it across the full 10,000-point vol surface in one GPU command, validate results against CPU, and benchmark the speedup.

**Estimated time:** ~10 hours

#### Step 3.1 — Metal setup: device, command queue, pipeline (2 h)

Metal requires Objective-C++ (`.mm` files) for the host-side API. All GPU work flows through three objects:

```
MTLDevice     — the GPU
MTLCommandQueue — sequences GPU work
MTLComputePipelineState — compiled Metal kernel
```

```objc
// src/metal/pricer_bridge.mm
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "metal/pricer_bridge.hpp"

struct MetalPricer::Impl {
    id<MTLDevice>                device;
    id<MTLCommandQueue>          queue;
    id<MTLComputePipelineState>  pipeline;
    id<MTLLibrary>               library;
};

MetalPricer::MetalPricer() : impl_(std::make_unique<Impl>()) {
    impl_->device  = MTLCreateSystemDefaultDevice();
    impl_->queue   = [impl_->device newCommandQueue];

    // Load the compiled Metal library (kernels.metallib, built by CMake)
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:@"kernels.metallib"];
    impl_->library = [impl_->device newLibraryWithURL:url error:&err];
    NSAssert(!err, @"Metal library load failed: %@", err);

    id<MTLFunction> fn = [impl_->library newFunctionWithName:@"monte_carlo_pricer"];
    impl_->pipeline = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
    NSAssert(!err, @"Pipeline creation failed: %@", err);
}
```

CMake compiles `.metal` files to a `.metallib` binary via `xcrun -sdk macosx metal`:

```cmake
# In CMakeLists.txt — see §9 for full file
add_custom_command(
    OUTPUT  ${CMAKE_BINARY_DIR}/kernels.metallib
    COMMAND xcrun -sdk macosx metal -c
            ${CMAKE_SOURCE_DIR}/src/metal/kernels.metal
            -o ${CMAKE_BINARY_DIR}/kernels.air
    COMMAND xcrun -sdk macosx metallib
            ${CMAKE_BINARY_DIR}/kernels.air
            -o ${CMAKE_BINARY_DIR}/kernels.metallib
    DEPENDS ${CMAKE_SOURCE_DIR}/src/metal/kernels.metal
)
```

#### Step 3.2 — Metal kernel (the GPU code) (4 h)

This is the centrepiece of the project. Each GPU threadgroup handles one `(K, T)` node on the vol surface. Each thread within the group simulates a subset of the price paths. At the end, threads reduce their partial sums into shared (threadgroup) memory to produce the final price estimate.

```metal
// src/metal/kernels.metal
#include <metal_stdlib>
using namespace metal;

// ── Params struct (must match C++ host side exactly) ──────────────────────
struct PricerParams {
    float S;          // spot price
    float r;          // risk-free rate
    float T_min;      // minimum expiry
    float T_max;
    float K_min;      // minimum strike
    float K_max;
    int   n_strikes;
    int   n_expiries;
    int   n_paths;    // paths per option (per threadgroup)
    uint  seed_base;
};

// ── Fast normal CDF (Abramowitz & Stegun) — same as CPU ──────────────────
float norm_cdf_f(float x) {
    float sign = x < 0 ? -1.0f : 1.0f;
    x = abs(x) / sqrt(2.0f);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float y = 1.0f - (((((1.061405429f*t - 1.453152027f)*t)
                          + 1.421413741f)*t - 0.284496736f)*t
                          + 0.254829592f)*t * exp(-x*x);
    return 0.5f * (1.0f + sign * y);
}

// ── PCG random number generator — minimal, GPU-friendly ──────────────────
uint pcg_hash(uint state) {
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float uniform_f(thread uint& state) {
    state = pcg_hash(state * 747796405u + 2891336453u);
    return float(state) / float(0xFFFFFFFFu);
}

// Box-Muller: uniform → standard normal
float2 box_muller_f(thread uint& state) {
    float u1 = max(uniform_f(state), 1e-7f);  // avoid log(0)
    float u2 = uniform_f(state);
    float r  = sqrt(-2.0f * log(u1));
    float th = 2.0f * M_PI_F * u2;
    return float2(r * cos(th), r * sin(th));
}

// ── Main kernel ──────────────────────────────────────────────────────────
kernel void monte_carlo_pricer(
    device const PricerParams& params  [[ buffer(0) ]],
    device const float*        sigmas  [[ buffer(1) ]],  // vol surface σ(K,T)
    device       float*        prices  [[ buffer(2) ]],  // output: price per node
    device       float*        std_errs[[ buffer(3) ]],  // output: std error
    threadgroup  float*        tg_sum  [[ threadgroup(0) ]],
    threadgroup  float*        tg_sum2 [[ threadgroup(1) ]],
    uint2 gid   [[ thread_position_in_grid ]],      // (strike_idx, expiry_idx)
    uint2 tid   [[ thread_position_in_threadgroup ]],
    uint2 tg_sz [[ threads_per_threadgroup ]])
{
    // Each (gid.x, gid.y) is one node on the vol surface
    int k_idx = int(gid.x);
    int t_idx = int(gid.y);
    if (k_idx >= params.n_strikes || t_idx >= params.n_expiries) return;

    int node_idx = t_idx * params.n_strikes + k_idx;

    // Decode (K, T, σ) for this node
    float K     = params.K_min + float(k_idx) / float(params.n_strikes - 1)
                  * (params.K_max - params.K_min);
    float T     = params.T_min + float(t_idx) / float(params.n_expiries - 1)
                  * (params.T_max - params.T_min);
    float sigma = sigmas[node_idx];

    float S        = params.S;
    float r        = params.r;
    float discount = exp(-r * T);
    float drift    = (r - 0.5f * sigma * sigma) * T;
    float diffusion = sigma * sqrt(T);

    // Each thread simulates (n_paths / threadgroup_size) paths
    uint  thread_idx = tid.x + tid.y * tg_sz.x;
    uint  rng_state  = params.seed_base ^ (node_idx * 1664525u + thread_idx);
    int   n_local    = params.n_paths / int(tg_sz.x * tg_sz.y);

    float local_sum = 0.0f, local_sum2 = 0.0f;
    for (int i = 0; i < n_local / 2; ++i) {   // /2 for antithetic pairs
        float2 z    = box_muller_f(rng_state);
        float s_pos = S * exp(drift + diffusion * z.x);
        float s_neg = S * exp(drift - diffusion * z.x);  // antithetic
        float payoff = 0.5f * (max(s_pos - K, 0.0f) + max(s_neg - K, 0.0f));
        local_sum  += payoff;
        local_sum2 += payoff * payoff;
    }

    // Threadgroup reduction: sum partial results across all threads in group
    tg_sum [thread_idx] = local_sum;
    tg_sum2[thread_idx] = local_sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tree reduction (power-of-2 threadgroup size assumed)
    for (uint stride = tg_sz.x * tg_sz.y / 2; stride > 0; stride >>= 1) {
        if (thread_idx < stride) {
            tg_sum [thread_idx] += tg_sum [thread_idx + stride];
            tg_sum2[thread_idx] += tg_sum2[thread_idx + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Thread 0 writes the final result
    if (thread_idx == 0) {
        int n_eff    = n_local / 2 * int(tg_sz.x * tg_sz.y);
        float mean   = tg_sum[0] / float(n_eff);
        float var    = tg_sum2[0] / float(n_eff) - mean * mean;
        prices  [node_idx] = discount * mean;
        std_errs[node_idx] = discount * sqrt(max(var, 0.0f) / float(n_eff));
    }
}
```

#### Step 3.3 — Host dispatch (2 h)

```cpp
// include/metal/pricer_bridge.hpp
#pragma once
#include "pricer/surface.hpp"
#include <memory>

class MetalPricer {
public:
    MetalPricer();
    ~MetalPricer();
    void price_surface(OptionSurface& surface, int n_paths);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
```

In `pricer_bridge.mm`, dispatch the kernel:

```objc
void MetalPricer::price_surface(OptionSurface& surface, int n_paths) {
    int N = (int)surface.points.size();

    // Allocate shared buffers (unified memory — no copy needed on Apple Silicon)
    id<MTLBuffer> sigma_buf = [impl_->device
        newBufferWithLength:N * sizeof(float)
        options:MTLResourceStorageModeShared];
    id<MTLBuffer> price_buf = [impl_->device
        newBufferWithLength:N * sizeof(float)
        options:MTLResourceStorageModeShared];
    id<MTLBuffer> err_buf   = [impl_->device
        newBufferWithLength:N * sizeof(float)
        options:MTLResourceStorageModeShared];

    // Fill sigma buffer from surface
    float* sigmas = (float*)sigma_buf.contents;
    for (int i = 0; i < N; ++i) sigmas[i] = surface.points[i].sigma;

    // Fill params
    PricerParams params {
        .S = surface.S, .r = surface.r,
        .K_min = surface.points.front().K,
        .K_max = surface.points.back().K,
        .n_strikes = 100, .n_expiries = 100,
        .n_paths = n_paths,
        .seed_base = 0xDEADBEEFu
    };
    id<MTLBuffer> params_buf = [impl_->device
        newBufferWithBytes:&params length:sizeof(params)
        options:MTLResourceStorageModeShared];

    // Threadgroup size: 64 threads (power of 2, fills a Metal SIMD group)
    MTLSize tg_size    = MTLSizeMake(64, 1, 1);
    MTLSize grid_size  = MTLSizeMake(100, 100, 1);  // one thread per surface node

    // Threadgroup memory: 2 × 64 floats (for reduction)
    NSUInteger tg_mem = 2 * 64 * sizeof(float);

    id<MTLCommandBuffer>        cmd = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:impl_->pipeline];
    [enc setBuffer:params_buf offset:0 atIndex:0];
    [enc setBuffer:sigma_buf  offset:0 atIndex:1];
    [enc setBuffer:price_buf  offset:0 atIndex:2];
    [enc setBuffer:err_buf    offset:0 atIndex:3];
    [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
    [enc setThreadgroupMemoryLength:tg_mem atIndex:1];
    [enc dispatchThreads:grid_size threadsPerThreadgroup:tg_size];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    // Read results back (already in host-accessible memory)
    float* prices   = (float*)price_buf.contents;
    float* std_errs = (float*)err_buf.contents;
    for (int i = 0; i < N; ++i) {
        surface.points[i].price   = prices[i];
        surface.points[i].std_err = std_errs[i];
    }
}
```

#### Step 3.4 — Validation and benchmark (2 h)

In `main.cpp`, run all three pricers on the same surface and compare:

```
Pricer              | Surface price  | Max rel error vs BS | Time (ms)
--------------------|----------------|---------------------|----------
BS closed-form      | [ref]          | 0.000%              | ~5 ms
CPU serial MC       | [...]          | < 0.05% at N=100k   | ~8,000 ms
CPU OpenMP MC       | [...]          | < 0.05% at N=100k   | ~1,500 ms
Metal GPU MC        | [...]          | < 0.05% at N=100k   | ~80 ms
```

Target GPU speedup: **20× over CPU serial, 10× over OpenMP** for a 10,000-point surface at N=100k paths.

Commit the benchmark table to `BENCHMARKS.md`:

```markdown
## Surface benchmark (10,000 options, N=100,000 paths each)

| Pricer           | Time (ms) | Speedup vs serial |
|------------------|-----------|-------------------|
| CPU serial       | 8,200     | 1.0×              |
| CPU OpenMP (M×)  | 1,450     | 5.7×              |
| Metal GPU        | 78        | 105×              |
```

#### Milestone 3 checklist

- [ ] Metal kernel compiles cleanly (`xcrun metal` produces `kernels.metallib`)
- [ ] GPU prices match CPU prices to < 0.05% max relative error across all 10,000 nodes
- [ ] GPU std_error ≈ CPU std_error (same MC variance at same N_paths)
- [ ] GPU speedup ≥ 20× over CPU serial for N_paths = 100,000
- [ ] Full benchmark table committed to `BENCHMARKS.md`
- [ ] `plot_surface.py` renders GPU-computed price and delta surfaces
- [ ] `plot_convergence.py` shows MC error converging as `1/√N`
- [ ] `plot_speedup.py` shows CPU serial / OMP / GPU bar chart
- [ ] README opens with performance numbers and a surface heatmap screenshot

---

## 6. macOS GPU Stack — Why Metal, Not CUDA

This section answers the interview question "why Metal?" before anyone asks it.

**CUDA does not run on macOS.** Apple dropped CUDA support after macOS 10.14 Mojave (2018). Apple Silicon (M1/M2/M3/M4) has no NVIDIA GPU and no CUDA drivers — Metal is the only GPU compute API available.

**Metal is CUDA's direct equivalent on Apple hardware.** The programming model is identical: you write GPU kernels in a C++-like shading language (Metal Shading Language / MSL), compile them offline, dispatch them via a command encoder, and synchronise with the host. Every concept from CUDA maps directly to Metal:

| CUDA concept               | Metal equivalent                       |
|----------------------------|----------------------------------------|
| `__global__` kernel        | `kernel` function in MSL               |
| CUDA thread block          | Metal threadgroup                      |
| CUDA grid                  | Metal grid (dispatched via `dispatchThreads`) |
| `__shared__` memory        | `threadgroup` memory in MSL            |
| `cudaMemcpy`               | Not needed — unified memory on M-series |
| `nvcc`                     | `xcrun metal` (offline kernel compiler) |
| `cudaDeviceSynchronize`    | `[commandBuffer waitUntilCompleted]`   |
| Warp (32 threads)          | SIMD group (32 threads on Apple GPUs)  |

**On Apple Silicon, unified memory is a significant advantage.** CPU and GPU share the same physical RAM. `MTLBuffer` with `MTLResourceStorageModeShared` is directly readable and writable by both — there are no host-to-device or device-to-host copies. This eliminates a major source of overhead that CUDA programs must manage explicitly.

**For your resume:** The GPU parallelism skills (threadgroup memory, SIMD vectorisation, occupancy, memory coalescing) are fully transferable to CUDA. The computational thinking is identical; only the API syntax differs. Interviewers at Citadel, Jane Street, and HRT know this. Frame it as "GPU-accelerated Monte Carlo in Metal/MSL — concepts directly transferable to CUDA."

---

## 7. Key Design Decisions

### Threadgroup size: 64 threads

Apple GPU SIMD groups are 32 threads. A threadgroup of 64 = 2 SIMD groups keeps occupancy high while giving enough threads for a power-of-2 tree reduction without excessive threadgroup memory. Do not use a single-thread-per-node design — it wastes the GPU entirely (no parallelism within a node's MC simulation).

### Antithetic variates

Antithetic variates halve the variance of the MC estimator at zero additional cost (you already have the negative `−Z` sample). This means you need half as many paths to achieve the same standard error as a naive estimator. On a GPU where paths are the main work unit, this is free throughput.

### PCG over Mersenne Twister

`std::mt19937` has 2.5 KB of state — catastrophic for GPU registers. PCG64 has 16 bytes of state and passes all Crush statistical tests. On the GPU, each thread needs its own RNG state; PCG state must fit in registers. Seed diversification by thread index and node index gives statistically independent streams across all threads.

### Shared memory reduction

Each threadgroup's 64 threads each produce `n_paths / 64` payoffs. Rather than each thread atomically adding to a global accumulator (serialised, slow), they write to threadgroup-local memory and do a tree reduction. This is the same pattern as CUDA shared memory reductions — it is `O(log N)` instead of `O(N)` synchronisation steps.

### float32 vs float64

Option prices and Greeks are well-conditioned — float32 is sufficient for all but the deepest OTM options. The GPU kernel uses `float` throughout. The CPU analytical pricer uses `double` as ground truth. The validation asserts relative error < 0.05%, which float32 comfortably achieves for standard options.

---

## 8. Performance Targets

| Metric                              | Target          | Stretch goal   |
|-------------------------------------|-----------------|----------------|
| GPU speedup vs CPU serial           | ≥ 20×           | ≥ 50×          |
| GPU speedup vs CPU OpenMP           | ≥ 5×            | ≥ 15×          |
| Max relative error (MC vs BS)       | < 0.05%         | < 0.01%        |
| MC convergence rate slope (log-log) | −0.5 ± 0.05     | −0.5 ± 0.02    |
| Full surface pricing time (GPU)     | < 200 ms        | < 50 ms        |
| Throughput                          | > 1 billion paths/sec | > 5 billion paths/sec |

---

## 9. Toolchain & Build Setup

### Requirements

```
macOS 13 Ventura or later (Metal 3)
Xcode 15+ with command-line tools  (xcrun metal, xcrun metallib)
Homebrew LLVM 15+                  (brew install llvm) — for OpenMP support
CMake 3.20+                        (brew install cmake)
Python 3.10+ with matplotlib, pandas, numpy  (brew install python; pip install ...)
```

### CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.20)
project(gpu_options_pricer CXX OBJCXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD 20)

# Use Homebrew LLVM for OpenMP (Apple Clang does not include it)
execute_process(COMMAND brew --prefix llvm OUTPUT_VARIABLE LLVM_PREFIX
                OUTPUT_STRIP_TRAILING_WHITESPACE)
set(CMAKE_C_COMPILER   "${LLVM_PREFIX}/bin/clang")
set(CMAKE_CXX_COMPILER "${LLVM_PREFIX}/bin/clang++")

find_package(OpenMP REQUIRED)

# Fetch dependencies
include(FetchContent)
FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git GIT_TAG v1.8.3)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG v1.14.0)
FetchContent_MakeAvailable(benchmark googletest)

# ── Compile Metal kernel ──────────────────────────────────────────────────
set(METAL_SRC  ${CMAKE_SOURCE_DIR}/src/metal/kernels.metal)
set(METAL_AIR  ${CMAKE_BINARY_DIR}/kernels.air)
set(METAL_LIB  ${CMAKE_BINARY_DIR}/kernels.metallib)

add_custom_command(
    OUTPUT  ${METAL_AIR}
    COMMAND xcrun -sdk macosx metal -c ${METAL_SRC} -o ${METAL_AIR}
    DEPENDS ${METAL_SRC}
    COMMENT "Compiling Metal kernel"
)
add_custom_command(
    OUTPUT  ${METAL_LIB}
    COMMAND xcrun -sdk macosx metallib ${METAL_AIR} -o ${METAL_LIB}
    DEPENDS ${METAL_AIR}
    COMMENT "Linking Metal library"
)
add_custom_target(metal_kernel ALL DEPENDS ${METAL_LIB})

# ── Core library ──────────────────────────────────────────────────────────
add_library(pricer_lib
    src/pricer/black_scholes.cpp
    src/pricer/normal_dist.cpp
    src/pricer/monte_carlo_cpu.cpp
    src/metal/pricer_bridge.mm
)
target_include_directories(pricer_lib PUBLIC include)
target_link_options(pricer_lib PUBLIC -framework Metal -framework Foundation)
target_link_libraries(pricer_lib PUBLIC OpenMP::OpenMP_CXX)
add_dependencies(pricer_lib metal_kernel)

# ── Main executable ───────────────────────────────────────────────────────
add_executable(pricer src/main.cpp)
target_link_libraries(pricer pricer_lib)

# ── Benchmarks ────────────────────────────────────────────────────────────
add_executable(bench_pricer bench/bench_pricer.cpp)
target_link_libraries(bench_pricer pricer_lib benchmark::benchmark)

# ── Tests ─────────────────────────────────────────────────────────────────
enable_testing()
add_executable(tests
    test/test_black_scholes.cpp
    test/test_monte_carlo.cpp
    test/test_greeks.cpp)
target_link_libraries(tests pricer_lib GTest::gtest_main)
add_test(NAME unit_tests COMMAND tests)
```

### Build commands

```bash
# Configure
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build (compiles C++, Obj-C++, and Metal kernel)
cmake --build build -j$(nproc)

# Run tests
ctest --test-dir build -V

# Price the full surface (BS + CPU MC + GPU MC)
./build/pricer --surface-size 100x100 --n-paths 100000

# Benchmark
./build/bench_pricer --benchmark_format=json \
    --benchmark_repetitions=5 > bench/results/$(date +%Y-%m-%d).json

# Generate plots (requires Python + matplotlib)
python3 scripts/plot_surface.py build/surface_output.csv docs/surface.png
python3 scripts/plot_convergence.py build/convergence.csv docs/convergence.png
python3 scripts/plot_speedup.py bench/results/latest.json docs/speedup.png
```

---

## 10. Testing & Validation Strategy

### Unit tests (Week 1–2)

**`test_black_scholes.cpp`**
- Assert price, delta, gamma, vega, theta, rho against 4 reference values from Hull (< 0.001 absolute error)
- Test put-call parity: `C − P = S − K·e^(−rT)` to machine precision
- Edge cases: `T = 0` (intrinsic value only), `sigma = 0` (deterministic)

**`test_monte_carlo.cpp`**
- Assert `mc_price_single` converges to BS price within `5 × std_error` for N = 100,000 (probabilistic test, should pass with P > 0.99999)
- Assert `std_error` decreases as `1/√N` (regression on 5 values of N)
- Assert antithetic variates reduce variance vs plain MC for same N

**`test_greeks.cpp`**
- Numerical Delta within 0.005 of analytical Delta
- Numerical Vega within 0.5% of analytical Vega

### Integration validation (Week 3)

- GPU price vs CPU analytical BS: < 0.05% relative error on all 10,000 surface nodes
- GPU std_error within 10% of CPU MC std_error (same algorithm, same N)
- GPU surface is monotone in obvious dimensions (call price decreasing as K increases, increasing as T increases for ATM)

### Regression benchmarks

Run `bench_pricer` on every commit. Track throughput (paths/sec) in `BENCHMARKS.md`. A regression of > 5% in GPU throughput should be investigated.

---

## 11. References

| Resource | Why it matters |
|----------|----------------|
| Hull, *Options, Futures, and Other Derivatives* (11th ed.) | Standard reference for BS formula, Greeks, vol surface — has the reference prices used in tests |
| Apple Metal Programming Guide (developer.apple.com/metal) | Metal API documentation — read §Compute Processing and §Resource Management |
| Metal Shading Language Specification (developer.apple.com) | MSL language reference — threadgroup memory, `simd_sum`, `simdgroup_barrier` |
| Glasserman, *Monte Carlo Methods in Financial Engineering* | The standard reference for MC option pricing, variance reduction, convergence |
| PCG random number generators (pcg-random.org) | RNG used in the kernels — explains why MT is unsuitable for GPU |
| "What every programmer should know about memory" (Drepper) | Cache and memory architecture — relevant for CPU-side optimisations |
| Instruments Metal System Trace (Xcode profiler) | Use this to profile the GPU kernel — analogous to NVIDIA Nsight |

---

## 12. Resume Bullet

Once complete with measured numbers, use this bullet:

> *"Built a GPU-accelerated Monte Carlo options pricer in C++20/Metal Shading Language computing Black-Scholes prices and Greeks across a 10,000-point implied-volatility surface; GPU kernel dispatches millions of independent price paths per second using threadgroup memory reduction and antithetic variance reduction, achieving XXX× speedup over CPU serial and validating to < 0.05% relative error against closed-form Black-Scholes across the full surface."*

---

*Last updated: May 2026*