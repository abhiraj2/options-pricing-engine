#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "pricer/surface.hpp"
#include "pricer/monte_carlo_cpu.hpp"
#ifdef HAVE_METAL
#  include "metal/pricer_bridge.hpp"
#endif

static double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}

static double max_rel_err(const OptionSurface& surface,
                          const std::vector<float>& ref,
                          float price_floor = 1.0f) {
    double worst = 0.0;
    for (size_t i = 0; i < surface.points.size(); ++i) {
        if (ref[i] < price_floor) continue;
        double re = std::abs(surface.points[i].price - ref[i]) / ref[i];
        if (re > worst) worst = re;
    }
    return worst;
}

int main(int argc, char* argv[]) {
    int  N_paths  = 10'000;
    const char* out_path = "surface_output.csv";

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n-paths") == 0 && i + 1 < argc)
            N_paths = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc)
            out_path = argv[++i];
    }

    auto surface = OptionSurface::build(100.0f, 0.05f, 100, 100);
    const int n_options = static_cast<int>(surface.points.size());

    std::printf("Surface: %d options,  N_paths = %d per option\n\n",
                n_options, N_paths);
    std::printf("%-24s  %9s  %13s  %s\n",
                "Pricer", "Time(ms)", "Options/sec", "Max rel err (price>$1)");
    std::printf("%s\n",
                "---------------------------------------------------------------------");

    // ── Black-Scholes closed-form ─────────────────────────────────────────────
    auto t0 = std::chrono::steady_clock::now();
    bs_price_surface(surface);
    double bs_ms = elapsed_ms(t0);
    std::printf("%-24s  %9.2f  %13.0f  (reference)\n",
                "BS closed-form", bs_ms, n_options / bs_ms * 1e3);

    std::vector<float> bs_prices(n_options);
    for (int i = 0; i < n_options; ++i) bs_prices[i] = surface.points[i].price;

    // Write CSV (BS prices as baseline)
    if (FILE* fp = std::fopen(out_path, "w")) {
        std::fprintf(fp, "K,T,sigma,price,delta,vega\n");
        for (const auto& pt : surface.points)
            std::fprintf(fp, "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                         pt.K, pt.T, pt.sigma, pt.price, pt.delta, pt.vega);
        std::fclose(fp);
    }

    // ── CPU serial MC ─────────────────────────────────────────────────────────
    t0 = std::chrono::steady_clock::now();
    mc_price_surface_serial(surface, N_paths);
    double serial_ms = elapsed_ms(t0);
    std::printf("%-24s  %9.2f  %13.0f  %.4f%%\n",
                "CPU serial MC", serial_ms, n_options / serial_ms * 1e3,
                max_rel_err(surface, bs_prices) * 100.0);

    // ── CPU OpenMP MC ─────────────────────────────────────────────────────────
    t0 = std::chrono::steady_clock::now();
    mc_price_surface_omp(surface, N_paths);
    double omp_ms = elapsed_ms(t0);
#ifdef HAVE_OPENMP
    std::printf("%-24s  %9.2f  %13.0f  %.4f%%  (%.1fx vs serial)\n",
                "CPU OpenMP MC", omp_ms, n_options / omp_ms * 1e3,
                max_rel_err(surface, bs_prices) * 100.0,
                serial_ms / omp_ms);
#else
    std::printf("%-24s  %9.2f  [OpenMP not available]\n", "CPU OpenMP MC", omp_ms);
#endif

    // ── Metal GPU MC ──────────────────────────────────────────────────────────
#ifdef HAVE_METAL
    try {
        MetalPricer gpu;

        // First call includes shader compilation (~100–300 ms); time separately.
        double compile_ms_approx = 0.0;
        {
            auto tc = std::chrono::steady_clock::now();
            // Warm-up: price a single small surface to trigger compilation.
            auto tiny = OptionSurface::build(100.0f, 0.05f, 4, 4);
            gpu.price_surface(tiny, 1000);
            compile_ms_approx = elapsed_ms(tc);
        }

        t0 = std::chrono::steady_clock::now();
        gpu.price_surface(surface, N_paths);
        double gpu_ms = elapsed_ms(t0);

        std::printf("%-24s  %9.2f  %13.0f  %.4f%%  (%.1fx vs serial, %.1fx vs OMP)"
                    "  [compile ~%.0fms]\n",
                    "Metal GPU MC", gpu_ms, n_options / gpu_ms * 1e3,
                    max_rel_err(surface, bs_prices) * 100.0,
                    serial_ms / gpu_ms,
                    omp_ms   / gpu_ms,
                    compile_ms_approx);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Metal GPU unavailable: %s\n", ex.what());
    }
#endif

    std::printf("\nBS output → %s\n", out_path);
    return 0;
}
