#include <benchmark/benchmark.h>
#include "pricer/surface.hpp"
#include "pricer/black_scholes.hpp"
#include "pricer/monte_carlo_cpu.hpp"

static auto make_surface() {
    return OptionSurface::build(100.0f, 0.05f, 100, 100);
}

static void BM_BSSurface(benchmark::State& state) {
    auto surface = make_surface();
    for (auto _ : state) {
        bs_price_surface(surface);
        benchmark::DoNotOptimize(surface.points.data());
    }
    state.SetItemsProcessed(state.iterations() * (int64_t)surface.points.size());
}
BENCHMARK(BM_BSSurface);

static void BM_MCSerial(benchmark::State& state) {
    auto surface = make_surface();
    const int N = (int)state.range(0);
    for (auto _ : state) {
        mc_price_surface_serial(surface, N);
        benchmark::DoNotOptimize(surface.points.data());
    }
    state.SetItemsProcessed(state.iterations() * (int64_t)surface.points.size());
}
BENCHMARK(BM_MCSerial)->Arg(1'000)->Arg(10'000)->Unit(benchmark::kMillisecond);

static void BM_MCOpenMP(benchmark::State& state) {
    auto surface = make_surface();
    const int N = (int)state.range(0);
    for (auto _ : state) {
        mc_price_surface_omp(surface, N);
        benchmark::DoNotOptimize(surface.points.data());
    }
    state.SetItemsProcessed(state.iterations() * (int64_t)surface.points.size());
}
BENCHMARK(BM_MCOpenMP)->Arg(1'000)->Arg(10'000)->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
