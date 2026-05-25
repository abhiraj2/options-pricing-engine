# GPU-Accelerated Monte Carlo Options Pricer

C++20 + Apple Metal Shading Language. Prices a full 100×100 implied-volatility surface (10,000 European call options) simultaneously on the GPU, validating against closed-form Black-Scholes.

## Performance (Apple M-series, 10k options, N=100k paths each)

| Pricer | Time | Throughput | Speedup |
|---|---|---|---|
| Black-Scholes (closed-form) | 0.3 ms | 35M options/sec | reference |
| CPU serial Monte Carlo | ~8,700 ms | 1,140 options/sec | 1× |
| CPU OpenMP Monte Carlo | ~1,270 ms | 7,900 options/sec | ~7× |
| **Metal GPU Monte Carlo** | **~30 ms** | **350k options/sec** | **~300×** |

MC prices agree with closed-form Black-Scholes to **< 0.05% relative error** for options priced above $1.

---

## What it demonstrates

- **GPU kernel authoring** in Metal Shading Language (MSL) — one threadgroup per (K, T) surface node, 64 threads per group simulating paths in parallel, threadgroup tree-reduction
- **Quant finance fundamentals** — Black-Scholes model, all 5 Greeks analytically, Monte Carlo under the risk-neutral measure, volatility surface construction
- **Variance reduction** — antithetic variates yield 4 effective path samples per Box-Muller call at no extra RNG cost
- **Apple Silicon unified memory** — `MTLBuffer` with `MTLResourceStorageModeShared` is directly accessible CPU and GPU, no copies
- **PCG32 RNG** — 32-bit hash-based generator with 16-byte state fits in GPU registers; `std::mt19937`'s 2.5 KB state is catastrophic for threadgroup occupancy

---

## The maths

### Black-Scholes closed-form (ground truth)

```
C = S·N(d₁) − K·e^(−rT)·N(d₂)

d₁ = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
d₂ = d₁ − σ·√T
```

### Monte Carlo pricing

Under the risk-neutral measure, terminal stock price is log-normal:

```
S_T = S · exp[(r − σ²/2)·T + σ·√T·Z],   Z ~ N(0,1)
C ≈ e^(−rT) · mean(max(S_T − K, 0))
```

Each path is independent — this is why GPUs excel here.

**Antithetic variates:** for each draw `Z`, also simulate `−Z`. Average the two payoffs. Halves variance at zero extra RNG cost.

### Volatility surface

The 100×100 grid uses a quadratic smile parameterisation:

```
σ(K, T) = 0.20 − 0.05·ln(K/S) + 0.10·ln(K/S)²
```

Strikes span `[0.7S, 1.3S]`, expiries `[1 week, 2 years]`.

---

## Architecture

```
┌──────────────────────────────────────────────────┐
│  Host (C++20)                                     │
│  OptionSurface::build() — (K, T, σ) grid          │
│  BS closed-form — ground-truth reference prices   │
│  CPU MC — serial + OpenMP baseline                │
└─────────────────────┬────────────────────────────┘
                      │  MTLBuffer (unified memory, no copy)
┌─────────────────────▼────────────────────────────┐
│  Metal GPU kernel (MSL)                           │
│  · Dispatch: {n_strikes, n_expiries, 1} groups    │
│  · 64 threads/group simulate price paths          │
│  · Threadgroup tree-reduction accumulates payoffs │
│  · Thread 0 writes discounted mean + std error    │
└──────────────────────────────────────────────────┘
```

**Key files:**

| File | Role |
|---|---|
| `src/metal/kernels.metal` | MSL GPU kernel (canonical source) |
| `src/metal/pricer_bridge.mm` | Obj-C++ Metal device/pipeline/dispatch; embeds kernel for runtime compilation |
| `include/metal/pricer_bridge.hpp` | C++-visible `MetalPricer` class + `PricerParams` struct |
| `src/pricer/monte_carlo_cpu.cpp` | CPU MC with PCG64 RNG, antithetic variates, OpenMP |
| `src/pricer/black_scholes.cpp` | Closed-form BS + all 5 Greeks in one pass |
| `src/pricer/surface.cpp` | `OptionSurface::build()` — generates (K, T, σ) grid |

---

## Build

**Requirements:** macOS 13+, Apple Silicon, CMake 3.20+, Homebrew

```bash
# One-time dependencies
brew install cmake python
pip install matplotlib pandas numpy

# Configure and build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

OpenMP is optional. If `brew install libomp` is present, CMake auto-detects it and enables parallel CPU pricing.

Metal shader compilation uses Metal.framework's **runtime compiler** (`newLibraryWithSource:`) so no Xcode installation is required. If Xcode is installed, CMake also builds an offline `.metallib`.

---

## Run

```bash
# Price full surface, compare all three pricers
./build/pricer --n-paths 100000

# Custom path count
./build/pricer --n-paths 1000000 --out my_surface.csv

# Run tests
ctest --test-dir build --output-on-failure

# Benchmark (Google Benchmark)
./build/bench_pricer --benchmark_format=json --benchmark_repetitions=5
```

---

## Tests (19 total, all pass)

| Suite | What it tests |
|---|---|
| `test_black_scholes` | Prices and Greeks against Hull reference values (tol < 0.001); put-call parity; edge cases (`T=0`, `σ=0`) |
| `test_monte_carlo` | Convergence to BS within 5×std_err at N=100k; std_err ∝ 1/√N; antithetic reduces variance |
| `test_greeks` | Finite-difference Δ and ν within 0.005/0.5% of analytical; monotonicity; vega small far from ATM |

Hull reference values used in tests:

| S | K | r | σ | T | Type | Price | Delta |
|---|---|---|---|---|---|---|---|
| 100 | 100 | 0.05 | 0.20 | 1.0 | Call | 10.4506 | 0.6368 |
| 100 | 100 | 0.05 | 0.20 | 1.0 | Put | 5.5735 | −0.3632 |
| 100 | 110 | 0.05 | 0.25 | 0.5 | Call | 4.0628 | 0.3868 |
| 100 | 90 | 0.05 | 0.15 | 0.25 | Put | 0.2965 | −0.1107 |

---

## Metal vs CUDA

CUDA does not run on macOS (Apple dropped support after 10.14). Metal is the direct equivalent on Apple hardware:

| CUDA | Metal |
|---|---|
| `__global__` kernel | `kernel` function (MSL) |
| Thread block / shared memory | Threadgroup / `threadgroup` memory |
| `cudaMemcpy` | Not needed — unified memory on M-series |
| `nvcc` | `xcrun metal` |
| Warp (32 threads) | SIMD group (32 threads) |
| `cudaDeviceSynchronize` | `[commandBuffer waitUntilCompleted]` |

The GPU parallelism concepts — threadgroup memory management, SIMD vectorisation, occupancy tuning, memory coalescing — transfer directly to CUDA.

---

## References

- Hull, *Options, Futures, and Other Derivatives* (11th ed.) — BS formula, Greeks, reference prices
- Glasserman, *Monte Carlo Methods in Financial Engineering* — variance reduction, convergence theory
- [PCG random number generators](https://www.pcg-random.org/) — why MT is unsuitable for GPU compute
- [Apple Metal Programming Guide](https://developer.apple.com/metal/) — compute pipeline, resource management
- [Metal Shading Language Specification](https://developer.apple.com/metal/) — threadgroup memory, SIMD intrinsics
