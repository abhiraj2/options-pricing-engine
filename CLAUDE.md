# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GPU-accelerated Monte Carlo options pricer in C++20 + Apple Metal Shading Language (MSL). Prices a full implied-volatility surface (10,000+ options) in milliseconds. Validates Monte Carlo results against closed-form Black-Scholes prices. Target platform: macOS on Apple Silicon.

## Build Commands

```bash
# Dependencies (one-time setup)
brew install llvm cmake python
pip install matplotlib pandas numpy

# Configure
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build (compiles C++, Obj-C++, and Metal kernel via xcrun)
cmake --build build -j$(nproc)

# Run all tests
ctest --test-dir build -V

# Run a single test binary directly
./build/tests --gtest_filter=BlackScholes.*

# Run the pricer
./build/pricer --surface-size 100x100 --n-paths 100000

# Benchmark
./build/bench_pricer --benchmark_format=json --benchmark_repetitions=5 > bench/results/$(date +%Y-%m-%d).json

# Visualise results
python3 scripts/plot_surface.py build/surface_output.csv docs/surface.png
python3 scripts/plot_convergence.py build/convergence.csv docs/convergence.png
python3 scripts/plot_speedup.py bench/results/latest.json docs/speedup.png
```

**OpenMP requires Homebrew LLVM** — Apple's bundled Clang does not ship OpenMP. CMakeLists.txt auto-detects the Homebrew prefix; if CMake cannot find it, run:
```bash
export CC=$(brew --prefix llvm)/bin/clang
export CXX=$(brew --prefix llvm)/bin/clang++
```

**Metal kernel compilation** is handled by CMake via `xcrun -sdk macosx metal` → `.air` → `.metallib`. The kernel at `src/metal/kernels.metal` is compiled to `build/kernels.metallib` as part of the normal build.

## Repository Structure

```
include/
  pricer/          ← CPU-side headers (black_scholes, normal_dist, monte_carlo_cpu, surface)
  metal/           ← Obj-C++ bridge header (pricer_bridge.hpp)
src/
  pricer/          ← CPU pricer implementations (.cpp)
  metal/
    pricer_bridge.mm   ← Objective-C++: Metal device/queue/pipeline/dispatch
    kernels.metal      ← MSL GPU kernel (monte_carlo_pricer)
  main.cpp         ← Runs all three pricers, validates, prints benchmark table
bench/             ← Google Benchmark runner + committed JSON results
test/              ← GoogleTest: black_scholes, monte_carlo convergence, greeks
scripts/           ← Python plotting scripts (matplotlib)
data/              ← Sample implied-vol surface CSV
```

## Architecture

Three layers price the same vol surface and are validated against each other:

1. **CPU closed-form** (`black_scholes.cpp`) — exact analytical Black-Scholes + all 5 Greeks (Delta, Gamma, Vega, Theta, Rho). This is ground truth.
2. **CPU Monte Carlo** (`monte_carlo_cpu.cpp`) — serial and OpenMP-parallelised MC with antithetic variates and PCG RNG.
3. **Metal GPU MC** (`kernels.metal` + `pricer_bridge.mm`) — one threadgroup per `(K, T)` node; threads within the group simulate price paths in parallel; threadgroup memory tree-reduction accumulates payoffs.

`OptionSurface` (`surface.hpp`) builds the 100×100 `(K, T, σ)` parameter grid with a quadratic vol smile (`σ(K,T) = σ_atm + skew·ln(K/S) + smile·ln(K/S)²`).

**Unified memory:** Apple Silicon has no `cudaMemcpy` equivalent. `MTLBuffer` with `MTLResourceStorageModeShared` is directly accessible from both CPU and GPU — fill it on the CPU, dispatch the GPU kernel, read it back with no copies.

## Key Design Decisions

- **PCG64 RNG, not `std::mt19937`**: MT has 2.5 KB state — catastrophic for GPU registers. PCG fits in 16 bytes and passes all statistical tests. Each GPU thread seeds with `seed_base ^ (node_idx * constant + thread_idx)` for independent streams.
- **Threadgroup size = 64** (2 Apple SIMD groups of 32). Power-of-2 enables tree reduction; 64 threads fills SIMD lanes without over-subscribing threadgroup memory.
- **Antithetic variates**: for each random draw `Z`, also simulate path with `−Z`. Halves variance at zero extra RNG cost — every other path is free.
- **`float` in GPU kernel, `double` on CPU**: float32 is sufficient for option prices (< 0.05% relative error). CPU analytical pricer uses double as the reference.
- **Box-Muller in MSL**: same formula as CPU (`sqrt(-2·log(u1))·cos(2π·u2)`); guard `u1` with `max(u1, 1e-7f)` to avoid `log(0)`.

## Validation Reference Values

Tests in `test/test_black_scholes.cpp` assert against these Hull reference values (tolerance < 0.001):

| S   | K   | r    | σ    | T   | Type | Price   | Delta   |
|-----|-----|------|------|-----|------|---------|---------|
| 100 | 100 | 0.05 | 0.20 | 1.0 | Call | 10.4506 | 0.6368  |
| 100 | 100 | 0.05 | 0.20 | 1.0 | Put  | 5.5735  | −0.3632 |
| 100 | 110 | 0.05 | 0.25 | 0.5 | Call | 4.0628  | 0.3868  |
| 100 | 90  | 0.05 | 0.15 | 0.25| Put  | 0.2965  | −0.1107 |

MC convergence test: at N=100,000 paths, price must fall within `5 × std_error` of closed-form BS.

## Performance Targets

| Metric | Target |
|--------|--------|
| GPU speedup vs CPU serial | ≥ 20× |
| GPU speedup vs CPU OpenMP | ≥ 5× |
| Max MC vs BS relative error | < 0.05% |
| Full surface time (GPU) | < 200 ms |
