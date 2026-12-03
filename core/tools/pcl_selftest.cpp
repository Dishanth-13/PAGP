// pcl_selftest.cpp - correctness tests and benchmarks for pcl_core.dll.
//
// The self-test links against the shared library and uses ONLY the public C
// API (pcl_api.h), i.e. it exercises exactly what Python will call later.
//
// Usage:
//   pcl_selftest [--only all|matmul|reduction|histogram|sorting|monte_carlo|popeval] [--no-bench]
//                [--bench-sizes 512,1024,2048]
//                [--reduce-sizes 1000,10000,100000,1000000,10000000]
//                [--hist-sizes 10000,100000,1000000,10000000] [--hist-bins 16,256]
//                [--sort-sizes 1000,10000,100000,1000000,10000000]
//                [--mc-sizes 100000,1000000,10000000,100000000]
//                [--reps N] [--threads T] [--seed S]
//
// The matrix-multiplication tests live in this file, the reduction tests in
// selftest_reduction.cpp, the histogram tests in selftest_histogram.cpp, the
// sorting tests in selftest_sorting.cpp and the Monte Carlo tests in
// selftest_monte_carlo.cpp and the Workload 6 tests in selftest_popeval.cpp.
//
// Exit code: 0 = all tests passed, 1 = at least one test failed,
//            2 = CUDA unavailable (CUDA tests could not run).
#include "pcl_api.h"
#include "selftest_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace selftest;

namespace {

struct Case {
    const char* label;
    int m, n, k;
};

const int kModes[] = {PCL_MODE_SEQUENTIAL, PCL_MODE_OPENMP,
                      PCL_MODE_CUDA_GLOBAL, PCL_MODE_CUDA_TILED};

std::vector<int> parse_list(const char* s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

std::vector<int64_t> parse_list64(const char* s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::strtoll(item.c_str(), nullptr, 10));
    }
    return out;
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(64); }
            return argv[++i];
        };
        if (a == "--no-bench")          o.bench = false;
        else if (a == "--only")         o.only = need("--only");
        else if (a == "--bench-sizes")  o.bench_sizes = parse_list(need("--bench-sizes"));
        else if (a == "--reduce-sizes") o.reduce_sizes = parse_list64(need("--reduce-sizes"));
        else if (a == "--hist-sizes")   o.hist_sizes = parse_list64(need("--hist-sizes"));
        else if (a == "--hist-bins")    o.hist_bins = parse_list(need("--hist-bins"));
        else if (a == "--sort-sizes")   o.sort_sizes = parse_list64(need("--sort-sizes"));
        else if (a == "--mc-sizes")     o.mc_sizes = parse_list64(need("--mc-sizes"));
        else if (a == "--reps")        o.reps = std::max(1, std::atoi(need("--reps")));
        else if (a == "--threads")     o.threads = std::atoi(need("--threads"));
        else if (a == "--seed")        o.seed = std::strtoull(need("--seed"), nullptr, 10);
        else if (a == "-h" || a == "--help") {
            std::printf("usage: pcl_selftest [--only all|matmul|reduction|histogram|sorting|monte_carlo|popeval] [--no-bench] "
                        "[--bench-sizes 512,1024] [--reduce-sizes 1000,1000000] "
                        "[--hist-sizes 10000,1000000] [--hist-bins 16,256] [--sort-sizes 1000,1000000] [--mc-sizes 100000,100000000] "
                        "[--reps N] [--threads T] [--seed S]\n");
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            std::exit(64);
        }
    }
    if (o.only != "all" && o.only != "matmul" && o.only != "reduction" && o.only != "histogram" &&
        o.only != "sorting" && o.only != "monte_carlo" && o.only != "popeval") {
        std::fprintf(stderr, "--only must be all, matmul, reduction, histogram, sorting, monte_carlo or popeval\n");
        std::exit(64);
    }
    return true;
}

// Independent reference: different loop order (i-j-p via transposed B) and
// double-precision accumulation. Used to verify the sequential float result,
// which in turn is the reference for the parallel modes.
void reference_double(const std::vector<float>& a, const std::vector<float>& b,
                      std::vector<float>& c, int m, int n, int k) {
    std::vector<float> bt(static_cast<size_t>(k) * n);
    for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j) bt[static_cast<size_t>(j) * k + p] = b[static_cast<size_t>(p) * n + j];
    for (int i = 0; i < m; ++i) {
        const float* ar = &a[static_cast<size_t>(i) * k];
        for (int j = 0; j < n; ++j) {
            const float* br = &bt[static_cast<size_t>(j) * k];
            double acc = 0.0;
            for (int p = 0; p < k; ++p) acc += static_cast<double>(ar[p]) * br[p];
            c[static_cast<size_t>(i) * n + j] = static_cast<float>(acc);
        }
    }
}

void make_inputs(int m, int n, int k, unsigned long long seed,
                 std::vector<float>& a, std::vector<float>& b) {
    a.assign(static_cast<size_t>(m) * k, 0.0f);
    b.assign(static_cast<size_t>(k) * n, 0.0f);
    pcl_fill_uniform(a.data(), static_cast<int64_t>(a.size()), seed);
    pcl_fill_uniform(b.data(), static_cast<int64_t>(b.size()), seed + 1);
}

// -------------------------------------------------------------- correctness
void run_correctness(const Options& o, bool cuda_ok) {
    const Case cases[] = {
        {"32x32x32",              32,   32,   32},
        {"128x128x128",           128,  128,  128},
        {"256x256x256",           256,  256,  256},
        {"512x512x512",           512,  512,  512},
        {"1024x1024x1024",        1024, 1024, 1024},
        {"non-square 256x512*512x128 (m=256,k=512,n=128)", 256, 128, 512},
        {"non-tile-multiple m=333,k=277,n=509",             333, 509, 277},
        {"degenerate 1x1*1x1",    1,    1,    1},
        {"row vector m=1,k=1000,n=17", 1, 17, 1000},
    };

    std::printf("\n=== Matrix multiplication: correctness tests (seed %llu) ===\n", o.seed);
    std::printf("Tolerance: |x - ref| <= abs_tol + rel_tol*|ref|, rel_tol = 1e-4, abs_tol = 1e-4*sqrt(k)\n");
    std::printf("%-50s %-12s %-6s %-12s %-12s\n", "case", "mode", "result", "max_abs_err", "max_rel_err");

    for (const Case& cs : cases) {
        std::vector<float> a, b;
        make_inputs(cs.m, cs.n, cs.k, o.seed, a, b);
        const size_t cn = static_cast<size_t>(cs.m) * cs.n;

        // 1) Sequential reference, checked against an independent
        //    double-precision implementation.
        std::vector<float> ref(cn), dref(cn);
        char msg[PCL_MESSAGE_LEN] = {0};
        int32_t st = pcl_matmul_compute(PCL_MODE_SEQUENTIAL, a.data(), b.data(), ref.data(),
                                        cs.m, cs.n, cs.k, 0, msg, sizeof(msg));
        expect(st == PCL_OK, std::string("sequential compute: ") + msg);
        reference_double(a, b, dref, cs.m, cs.n, cs.k);

        PclBenchConfig vcfg{};
        vcfg.repetitions = 1;
        vcfg.validate = 1;
        PclMatmulResult rr{};
        st = pcl_matmul_benchmark(PCL_MODE_SEQUENTIAL, a.data(), b.data(), nullptr,
                                  cs.m, cs.n, cs.k, &vcfg, dref.data(), &rr);
        std::printf("%-50s %-12s %-6s %-12.3e %-12.3e\n", cs.label, "seq vs fp64",
                    yesno(st == PCL_OK && rr.valid), rr.max_abs_error, rr.max_rel_error);
        expect(st == PCL_OK && rr.valid, std::string(cs.label) + " sequential vs fp64: " + rr.message);

        // 2) Every mode against the sequential reference.
        for (int mode : kModes) {
            if (!cuda_ok && (mode == PCL_MODE_CUDA_GLOBAL || mode == PCL_MODE_CUDA_TILED)) {
                std::printf("%-50s %-12s %-6s\n", cs.label, pcl_mode_string(mode), "N/A");
                continue;
            }
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.warmup_runs = 0;
            cfg.num_threads = o.threads;
            cfg.validate = 1;
            std::vector<float> out(cn, std::nanf(""));   // poison: unwritten cells fail
            PclMatmulResult r{};
            st = pcl_matmul_benchmark(mode, a.data(), b.data(), out.data(),
                                      cs.m, cs.n, cs.k, &cfg, ref.data(), &r);
            const bool ok = (st == PCL_OK && r.validated && r.valid);
            std::printf("%-50s %-12s %-6s %-12.3e %-12.3e\n", cs.label, pcl_mode_string(mode),
                        yesno(ok), r.max_abs_error, r.max_rel_error);
            expect(ok, std::string(cs.label) + " " + pcl_mode_string(mode) + ": " +
                           pcl_status_string(st) + " - " + r.message);
        }
    }

    // 3) The validator must actually detect wrong results.
    std::printf("\n=== Matrix multiplication: negative tests ===\n");
    {
        const int m = 64, n = 48, k = 40;
        std::vector<float> a, b;
        make_inputs(m, n, k, o.seed, a, b);
        std::vector<float> ref(static_cast<size_t>(m) * n);
        pcl_matmul_compute(PCL_MODE_SEQUENTIAL, a.data(), b.data(), ref.data(), m, n, k, 0, nullptr, 0);
        ref[777] += 0.01f;   // corrupt one element of the reference
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.validate = 1;
        PclMatmulResult r{};
        const int32_t st = pcl_matmul_benchmark(PCL_MODE_OPENMP, a.data(), b.data(), nullptr,
                                                m, n, k, &cfg, ref.data(), &r);
        const bool ok = (st == PCL_ERR_VALIDATION_FAILED && r.mismatches == 1);
        std::printf("corrupted reference is detected ............ %s (%s)\n", yesno(ok), r.message);
        expect(ok, "validator did not detect a corrupted element");
    }
    {
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        PclMatmulResult r{};
        float dummy = 0.0f;
        const int32_t st = pcl_matmul_benchmark(PCL_MODE_SEQUENTIAL, &dummy, &dummy, nullptr,
                                                0, 4, 4, &cfg, nullptr, &r);
        const bool ok = (st == PCL_ERR_INVALID_ARGUMENT);
        std::printf("zero dimension is rejected .................. %s (%s)\n", yesno(ok), r.message);
        expect(ok, "invalid dimension not rejected");
    }
    {
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        PclMatmulResult r{};
        float dummy = 0.0f;
        const int32_t st = pcl_matmul_benchmark(42, &dummy, &dummy, nullptr, 1, 1, 1, &cfg, nullptr, &r);
        const bool ok = (st == PCL_ERR_INVALID_ARGUMENT);
        std::printf("unknown mode is rejected .................... %s (%s)\n", yesno(ok), r.message);
        expect(ok, "invalid mode not rejected");
    }
}

// ---------------------------------------------------------------- benchmark
void run_benchmarks(const Options& o, bool cuda_ok) {
    std::printf("\n=== Matrix multiplication: benchmarks (repetitions=%d, median reported, all times in ms) ===\n", o.reps);
    std::printf("CPU time  = computation only (inputs/outputs already allocated)\n");
    std::printf("GPU kern  = kernel only (CUDA events); GPU e2e = H2D + kernel + D2H\n");
    std::printf("Speedup   = T_seq(median) / T_mode(median); GPU speedup uses END-TO-END time\n");
    std::printf("Efficiency (OpenMP only) = speedup / threads_used\n");

    for (int size : o.bench_sizes) {
        const int m = size, n = size, k = size;
        std::vector<float> a, b;
        make_inputs(m, n, k, o.seed, a, b);
        std::vector<float> ref(static_cast<size_t>(m) * n);
        pcl_matmul_compute(PCL_MODE_SEQUENTIAL, a.data(), b.data(), ref.data(), m, n, k, 0, nullptr, 0);

        std::printf("\n--- %d x %d x %d  (%.2f GFLOP per multiply) ---\n", m, k, n,
                    2.0 * m * double(n) * k / 1e9);
        std::printf("%-12s %8s %10s %9s %9s %9s %9s %10s %9s %9s %8s %7s %s\n",
                    "mode", "threads", "median", "min", "stddev", "H2D", "D2H", "e2e", "speedup",
                    "effic.", "GFLOPS", "valid", "notes");

        double t_seq = 0.0;
        for (int mode : kModes) {
            const bool is_cuda = (mode == PCL_MODE_CUDA_GLOBAL || mode == PCL_MODE_CUDA_TILED);
            if (is_cuda && !cuda_ok) {
                std::printf("%-12s  CUDA unavailable - not run\n", pcl_mode_string(mode));
                continue;
            }
            PclBenchConfig cfg{};
            cfg.repetitions = o.reps;
            cfg.warmup_runs = is_cuda ? 2 : 1;
            cfg.num_threads = o.threads;
            cfg.validate = 1;
            PclMatmulResult r{};
            const int32_t st = pcl_matmul_benchmark(mode, a.data(), b.data(), nullptr,
                                                    m, n, k, &cfg, ref.data(), &r);
            if (st != PCL_OK) {
                std::printf("%-12s ERROR %s: %s\n", pcl_mode_string(mode), pcl_status_string(st), r.message);
                ++failures();
                continue;
            }
            if (mode == PCL_MODE_SEQUENTIAL) t_seq = r.compute.median_ms;
            const double t_cmp   = r.end_to_end.median_ms;   // CPU: == compute
            const double speedup = (t_seq > 0 && t_cmp > 0) ? t_seq / t_cmp : 0.0;

            char eff[16] = "-";
            if (mode == PCL_MODE_OPENMP && r.threads_used > 0)
                std::snprintf(eff, sizeof(eff), "%.1f%%", 100.0 * speedup / r.threads_used);
            char thr[16];
            if (is_cuda) std::snprintf(thr, sizeof(thr), "gpu");
            else         std::snprintf(thr, sizeof(thr), "%d", r.threads_used);
            char h2d[16] = "-", d2h[16] = "-", notes[96] = "";
            if (is_cuda) {
                std::snprintf(h2d, sizeof(h2d), "%.3f", r.h2d.median_ms);
                std::snprintf(d2h, sizeof(d2h), "%.3f", r.d2h.median_ms);
                std::snprintf(notes, sizeof(notes), "kernel-only speedup %.1fx, alloc %.2f ms, grid %dx%d",
                              t_seq / r.compute.median_ms, r.setup_ms, r.grid_x, r.grid_y);
            }
            std::printf("%-12s %8s %10.3f %9.3f %9.3f %9s %9s %10.3f %8.2fx %9s %8.1f %7s %s\n",
                        pcl_mode_string(mode), thr, r.compute.median_ms, r.compute.min_ms,
                        r.compute.stddev_ms, h2d, d2h, r.end_to_end.median_ms, speedup, eff,
                        r.gflops, r.valid ? "yes" : "NO", notes);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) return 0;

    std::printf("Parallel Computing Laboratory - native self-test\n");
    std::printf("API version      : %d\n", pcl_api_version());
    const int omp = pcl_openmp_version();
    std::printf("OpenMP           : %s (_OPENMP=%d), max threads = %d, requested = %s\n",
                omp ? "enabled" : "NOT AVAILABLE", omp, pcl_openmp_max_threads(),
                o.threads > 0 ? std::to_string(o.threads).c_str() : "default");

    PclDeviceInfo dev{};
    const int32_t cst = pcl_cuda_probe(&dev);
    const bool cuda_ok = (cst == PCL_OK && dev.available == 1);
    if (cuda_ok) {
        std::printf("CUDA device      : %s, sm_%d%d, %d SMs, %.0f MiB total / %.0f MiB free\n",
                    dev.name, dev.cc_major, dev.cc_minor, dev.multiprocessors,
                    dev.total_mem_mb, dev.free_mem_mb);
        std::printf("CUDA runtime/drv : %d / %d  (%s)\n", dev.runtime_version, dev.driver_version, dev.message);
    } else {
        std::printf("CUDA             : UNAVAILABLE - %s: %s\n", pcl_status_string(cst), dev.message);
    }

    if (o.run_matmul()) {
        run_correctness(o, cuda_ok);
        if (o.bench) run_benchmarks(o, cuda_ok);
    }
    if (o.run_reduction()) {
        run_reduction_correctness(o, cuda_ok);
        if (o.bench) run_reduction_benchmarks(o, cuda_ok);
    }
    if (o.run_histogram()) {
        run_histogram_correctness(o, cuda_ok);
        if (o.bench) run_histogram_benchmarks(o, cuda_ok);
    }
    if (o.run_sorting()) {
        run_sorting_correctness(o, cuda_ok);
        if (o.bench) run_sorting_benchmarks(o, cuda_ok);
    }
    if (o.run_monte_carlo()) {
        run_monte_carlo_correctness(o, cuda_ok);
        if (o.bench) run_monte_carlo_benchmarks(o, cuda_ok);
    }
    if (o.run_popeval()) {
        run_popeval_correctness(o, cuda_ok);   // no benchmarks yet (Phase 1)
    }

    std::printf("\n=== Summary ===\n");
    if (failures() == 0) std::printf("All executed tests PASSED.\n");
    else                 std::printf("%d test(s) FAILED.\n", failures());
    if (!cuda_ok) {
        std::printf("CUDA tests were NOT executed (CUDA unavailable).\n");
        return failures() ? 1 : 2;
    }
    return failures() ? 1 : 0;
}
