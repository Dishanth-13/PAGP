// selftest_reduction.cpp - correctness tests and benchmarks for the sum
// reduction, using only the public C API (pcl_api.h).
#include "pcl_api.h"
#include "selftest_common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace selftest {
namespace {

const int kModes[] = {PCL_MODE_SEQUENTIAL, PCL_MODE_OPENMP,
                      PCL_MODE_CUDA_BASIC, PCL_MODE_CUDA_OPTIMIZED};

const char* label(int mode) {
    switch (mode) {
        case PCL_MODE_SEQUENTIAL:     return "sequential";
        case PCL_MODE_OPENMP:         return "openmp";
        case PCL_MODE_CUDA_BASIC:     return "cuda_basic";
        case PCL_MODE_CUDA_OPTIMIZED: return "cuda_optimized";
        default:                      return "unknown";
    }
}

bool is_cuda(int mode) { return mode == PCL_MODE_CUDA_BASIC || mode == PCL_MODE_CUDA_OPTIMIZED; }

std::vector<double> random_input(int64_t n, unsigned long long seed) {
    std::vector<double> x(static_cast<size_t>(n));
    pcl_fill_uniform_f64(x.data(), n, seed);
    return x;
}

// Exact sum for generator output: every value is k * 2^-23 with integer k,
// so the sum can be formed exactly with 64-bit integers (independent of any
// floating-point summation order). Returns false if an input is not of that
// form.
bool exact_fixed_point_sum(const std::vector<double>& x, double* out) {
    const double scale = 8388608.0;   // 2^23
    long long acc = 0;
    for (double v : x) {
        const double s = v * scale;
        const double r = std::nearbyint(s);
        if (r != s) return false;
        acc += static_cast<long long>(r);
    }
    *out = static_cast<double>(acc) / scale;   // exact while |acc| < 2^53
    return true;
}

struct Case {
    std::string         name;
    std::vector<double> x;
    bool                has_exact = false;
    double              exact = 0.0;
    // True when every partial sum of ANY summation order is exactly
    // representable (values are multiples of 2^-23 with sum|x| < 2^30, or
    // integers with sum < 2^53). Then every mode must return `exact`
    // bit-for-bit - this catches even a single dropped tiny element, which a
    // tolerance could miss.
    bool                exact_any_order = false;
};

std::vector<Case> build_cases(unsigned long long seed) {
    std::vector<Case> cases;
    // Required sizes, random values in [-1, 1) (positive and negative).
    const int64_t sizes[] = {1, 2, 7, 100, 1000, 10000, 100000, 1000000, 10000000};
    for (int64_t n : sizes) {
        Case c;
        c.name = "random n=" + std::to_string(n);
        c.x = random_input(n, seed);
        c.has_exact = exact_fixed_point_sum(c.x, &c.exact);
        c.exact_any_order = c.has_exact;
        cases.push_back(std::move(c));
    }
    // Non-power-of-two lengths around block / pass boundaries:
    // 255/257 straddle one 256-thread block, 65537 = 256^2 + 1 forces three
    // basic passes, 1000003 is prime.
    for (int64_t n : {255LL, 257LL, 65537LL, 1000003LL}) {
        Case c;
        c.name = "random n=" + std::to_string(n) + " (non-pow2)";
        c.x = random_input(n, seed + 7);
        c.has_exact = exact_fixed_point_sum(c.x, &c.exact);
        c.exact_any_order = c.has_exact;
        cases.push_back(std::move(c));
    }
    {
        Case c;
        c.name = "all zeros n=1000003";
        c.x.assign(1000003, 0.0);
        c.has_exact = true;
        c.exact = 0.0;
        c.exact_any_order = true;
        cases.push_back(std::move(c));
    }
    {
        Case c;   // 0.1 is not representable: order-dependent rounding
        c.name = "repeated 0.1 n=1000000";
        c.x.assign(1000000, 0.1);
        cases.push_back(std::move(c));
    }
    {
        Case c;   // repeated exactly representable value
        c.name = "repeated 3.0 n=777777";
        c.x.assign(777777, 3.0);
        c.has_exact = true;
        c.exact = 3.0 * 777777.0;
        c.exact_any_order = true;
        cases.push_back(std::move(c));
    }
    {
        Case c;   // integers 0..n-1: closed form n(n-1)/2, exact in double
        const int64_t n = 1000001;
        c.name = "integers 0..n-1 n=1000001";
        c.x.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) c.x[static_cast<size_t>(i)] = static_cast<double>(i);
        c.has_exact = true;
        c.exact = static_cast<double>(n) * static_cast<double>(n - 1) / 2.0;
        c.exact_any_order = true;
        cases.push_back(std::move(c));
    }
    {
        Case c;   // +v, -v pairs with zeros in between: exact total 0
        const int64_t n = 300001;
        c.name = "cancelling +/- pairs + zeros n=300001";
        std::vector<double> r = random_input(n, seed + 3);
        c.x.assign(static_cast<size_t>(n), 0.0);
        for (int64_t i = 0; i + 2 < n; i += 3) {
            c.x[static_cast<size_t>(i)] = r[static_cast<size_t>(i)] * 1e6;
            c.x[static_cast<size_t>(i + 1)] = -r[static_cast<size_t>(i)] * 1e6;
        }
        c.has_exact = true;
        c.exact = 0.0;
        cases.push_back(std::move(c));
    }
    {
        Case c;   // large magnitudes + tiny values: stresses rounding
        const int64_t n = 500000;
        c.name = "mixed magnitudes (1e8 and 1e-8) n=500000";
        std::vector<double> r = random_input(n, seed + 5);
        c.x.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
            c.x[static_cast<size_t>(i)] = r[static_cast<size_t>(i)] * ((i % 2) ? 1e8 : 1e-8);
        cases.push_back(std::move(c));
    }
    return cases;
}

}  // namespace

void run_reduction_correctness(const Options& o, bool cuda_ok) {
    std::printf("\n=== Reduction: correctness tests (seed %llu) ===\n", o.seed);
    std::printf("Tolerance: |sum - ref| <= (gamma_{n-1} + 2u + n*u^2) * sum|x_i|, u = 2^-53\n");
    std::printf("           (worst-case bound for any summation order + reference error)\n");
    std::printf("Cases whose partial sums are exactly representable in ANY order must be bit-exact.\n");
    std::printf("%-44s %-15s %-6s %-12s %-12s %s\n", "case", "mode", "result", "abs_err", "tolerance", "sum");

    for (const Case& c : build_cases(o.seed)) {
        const int64_t n = static_cast<int64_t>(c.x.size());

        // 1) The reference itself, checked against an exact result if known.
        double ref = 0.0, ref_abs = 0.0;
        int32_t st = pcl_reduce_reference(c.x.data(), n, &ref, &ref_abs);
        expect(st == PCL_OK, c.name + ": reference failed");
        if (c.has_exact) {
            const bool ok = (ref == c.exact);
            std::printf("%-44s %-15s %-6s %-12.3e %-12s %.17g\n", c.name.c_str(), "ref vs exact",
                        yesno(ok), std::fabs(ref - c.exact), "0 (exact)", ref);
            expect(ok, c.name + ": compensated reference differs from the exact sum");
        }

        // 2) Every mode against the reference.
        double basic_sum = 0.0, opt_sum = 0.0, tol = 0.0;
        bool have_basic = false, have_opt = false;
        for (int mode : kModes) {
            if (is_cuda(mode) && !cuda_ok) {
                std::printf("%-44s %-15s %-6s\n", c.name.c_str(), label(mode), "N/A");
                continue;
            }
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.num_threads = o.threads;
            cfg.validate = 1;
            PclReduceResult r{};
            st = pcl_reduce_benchmark(mode, c.x.data(), n, &cfg, &ref, &r);
            bool ok = (st == PCL_OK && r.validated && r.valid);
            if (ok && c.exact_any_order && r.sum != c.exact) {
                ok = false;
                expect(false, c.name + " " + label(mode) +
                                  ": not bit-exact although every partial sum is representable");
            }
            std::printf("%-44s %-15s %-6s %-12.3e %-12.3e %.17g\n", c.name.c_str(), label(mode),
                        yesno(ok), r.abs_error, r.tolerance, r.sum);
            expect(ok, c.name + " " + label(mode) + ": " + pcl_status_string(st) + " - " + r.message);
            tol = r.tolerance;
            if (mode == PCL_MODE_CUDA_BASIC && ok)     { basic_sum = r.sum; have_basic = true; }
            if (mode == PCL_MODE_CUDA_OPTIMIZED && ok) { opt_sum = r.sum; have_opt = true; }
        }
        if (have_basic && have_opt) {
            // Each is within tol of the reference, so they must agree within 2*tol.
            const bool agree = std::fabs(basic_sum - opt_sum) <= 2.0 * tol;
            expect(agree, c.name + ": cuda_basic and cuda_optimized disagree");
        }
    }

    // 3) Thread-count sweep for OpenMP.
    std::printf("\n=== Reduction: OpenMP thread counts (n=1000003) ===\n");
    {
        const std::vector<double> x = random_input(1000003, o.seed);
        for (int t : {1, 2, 3, 4, 6, 8, 12, 16}) {
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.num_threads = t;
            cfg.validate = 1;
            PclReduceResult r{};
            const int32_t st = pcl_reduce_benchmark(PCL_MODE_OPENMP, x.data(), 1000003, &cfg, nullptr, &r);
            const bool ok = (st == PCL_OK && r.valid && r.threads_used == t);
            std::printf("threads=%-3d used=%-3d %s  abs_err=%.3e\n", t, r.threads_used, yesno(ok), r.abs_error);
            expect(ok, "OpenMP reduction with " + std::to_string(t) + " threads: " + r.message);
        }
    }

    // 4) Negative tests: invalid input must be rejected, wrong results detected.
    std::printf("\n=== Reduction: negative tests ===\n");
    const std::vector<double> x = random_input(1000, o.seed);
    PclBenchConfig cfg{};
    cfg.repetitions = 1;
    cfg.validate = 1;
    auto check = [](const char* what, bool ok, const char* detail) {
        std::printf("%-48s %s (%s)\n", what, yesno(ok), detail);
        expect(ok, what);
    };
    {
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(PCL_MODE_SEQUENTIAL, nullptr, 1000, &cfg, nullptr, &r);
        check("null input pointer is rejected", st == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int64_t bad_n : {0LL, -5LL}) {
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(PCL_MODE_OPENMP, x.data(), bad_n, &cfg, nullptr, &r);
        check(bad_n == 0 ? "n = 0 is rejected" : "negative n is rejected", st == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_mode : {-1, 4, 42}) {
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(bad_mode, x.data(), 1000, &cfg, nullptr, &r);
        check(("unsupported mode " + std::to_string(bad_mode) + " is rejected").c_str(),
              st == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(PCL_MODE_SEQUENTIAL, x.data(), 1000, nullptr, nullptr, &r);
        check("null config is rejected", st == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclBenchConfig bad = cfg;
        bad.repetitions = 0;
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(PCL_MODE_SEQUENTIAL, x.data(), 1000, &bad, nullptr, &r);
        check("repetitions = 0 is rejected", st == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        char msg[PCL_MESSAGE_LEN] = {0};
        const int32_t st = pcl_reduce_compute(PCL_MODE_SEQUENTIAL, x.data(), 1000, 0, nullptr, msg, sizeof(msg));
        check("null output pointer is rejected", st == PCL_ERR_INVALID_ARGUMENT, msg);
    }
    {
        const int32_t st = pcl_reduce_reference(nullptr, 10, nullptr, nullptr);
        check("reference rejects null input", st == PCL_ERR_INVALID_ARGUMENT, "-");
    }
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) continue;
        double ref = 0.0;
        pcl_reduce_reference(x.data(), 1000, &ref, nullptr);
        const double wrong = ref + 1e-6;   // far above the ~1e-13 tolerance
        PclReduceResult r{};
        const int32_t st = pcl_reduce_benchmark(mode, x.data(), 1000, &cfg, &wrong, &r);
        check((std::string("incorrect result detected (") + label(mode) + ")").c_str(),
              st == PCL_ERR_VALIDATION_FAILED && r.validated && !r.valid, r.message);
    }
}

void run_reduction_benchmarks(const Options& o, bool cuda_ok) {
    std::printf("\n=== Reduction: benchmarks (repetitions=%d, median, ms) ===\n", o.reps);
    std::printf("CPU time = summation only; GPU kern = all reduction launches (CUDA events);\n");
    std::printf("GPU e2e = H2D(input) + kernels + D2H(8-byte result). Speedup uses e2e.\n");
    std::printf("GB/s = n*8 bytes / compute median. Efficiency (OpenMP only) = speedup / threads.\n");

    for (int64_t n : o.reduce_sizes) {
        if (n <= 0) continue;
        const std::vector<double> x = random_input(n, o.seed);
        double ref = 0.0;
        pcl_reduce_reference(x.data(), n, &ref, nullptr);

        std::printf("\n--- n = %lld  (%.1f MB) ---\n", static_cast<long long>(n), n * 8.0 / 1e6);
        std::printf("%-15s %7s %10s %9s %9s %9s %9s %10s %9s %8s %8s %4s %6s %s\n", "mode", "threads",
                    "median", "min", "stddev", "H2D", "D2H", "e2e", "speedup", "effic.", "GB/s",
                    "lnch", "valid", "notes");
        double t_seq = 0.0;
        for (int mode : kModes) {
            const bool gpu = is_cuda(mode);
            if (gpu && !cuda_ok) {
                std::printf("%-15s CUDA unavailable - not run\n", label(mode));
                continue;
            }
            PclBenchConfig cfg{};
            cfg.repetitions = o.reps;
            cfg.warmup_runs = gpu ? 2 : 1;
            cfg.num_threads = o.threads;
            cfg.validate = 1;
            PclReduceResult r{};
            const int32_t st = pcl_reduce_benchmark(mode, x.data(), n, &cfg, &ref, &r);
            if (st != PCL_OK) {
                std::printf("%-15s ERROR %s: %s\n", label(mode), pcl_status_string(st), r.message);
                ++failures();
                continue;
            }
            if (mode == PCL_MODE_SEQUENTIAL) t_seq = r.compute.median_ms;
            const double speedup = (t_seq > 0 && r.end_to_end.median_ms > 0) ? t_seq / r.end_to_end.median_ms : 0.0;
            char thr[16], eff[16] = "-", h2d[16] = "-", d2h[16] = "-", lnch[8] = "-", notes[96] = "";
            if (gpu) std::snprintf(thr, sizeof(thr), "gpu");
            else     std::snprintf(thr, sizeof(thr), "%d", r.threads_used);
            if (mode == PCL_MODE_OPENMP && r.threads_used > 0)
                std::snprintf(eff, sizeof(eff), "%.1f%%", 100.0 * speedup / r.threads_used);
            if (gpu) {
                std::snprintf(h2d, sizeof(h2d), "%.3f", r.h2d.median_ms);
                std::snprintf(d2h, sizeof(d2h), "%.3f", r.d2h.median_ms);
                std::snprintf(lnch, sizeof(lnch), "%d", r.kernel_launches);
                std::snprintf(notes, sizeof(notes), "kernel-only speedup %.1fx, grid %d x %d",
                              t_seq / r.compute.median_ms, r.grid_size, r.block_size);
            }
            std::printf("%-15s %7s %10.4f %9.4f %9.4f %9s %9s %10.4f %8.2fx %8s %8.1f %4s %6s %s\n",
                        label(mode), thr, r.compute.median_ms, r.compute.min_ms, r.compute.stddev_ms,
                        h2d, d2h, r.end_to_end.median_ms, speedup, eff, r.throughput_gbs, lnch,
                        r.valid ? "yes" : "NO", notes);
        }
    }
}

}  // namespace selftest
