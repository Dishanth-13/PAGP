// selftest_sorting.cpp - correctness tests and benchmarks for sorting, using
// only the public C API (pcl_api.h).
#include "pcl_api.h"
#include "selftest_common.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <string>
#include <vector>

namespace selftest {
namespace {

const int kModes[] = {PCL_MODE_SEQUENTIAL, PCL_MODE_OPENMP,
                      PCL_MODE_CUDA_BASIC, PCL_MODE_CUDA_OPTIMIZED};
const int kDists[] = {PCL_SORT_UNIFORM, PCL_SORT_SORTED, PCL_SORT_REVERSE,
                      PCL_SORT_NEARLY_SORTED, PCL_SORT_DUPLICATES, PCL_SORT_MIXED_SIGN};

const char* label(int mode) {
    switch (mode) {
        case PCL_MODE_SEQUENTIAL:     return "sequential";
        case PCL_MODE_OPENMP:         return "openmp";
        case PCL_MODE_CUDA_BASIC:     return "cuda_radix_basic";
        case PCL_MODE_CUDA_OPTIMIZED: return "cuda_radix_optimized";
        default:                      return "unknown";
    }
}
const char* dist_name(int d) {
    switch (d) {
        case PCL_SORT_UNIFORM:       return "uniform";
        case PCL_SORT_SORTED:        return "sorted";
        case PCL_SORT_REVERSE:       return "reverse";
        case PCL_SORT_NEARLY_SORTED: return "nearly_sorted";
        case PCL_SORT_DUPLICATES:    return "duplicates";
        case PCL_SORT_MIXED_SIGN:    return "mixed_sign";
        default:                     return "invalid";
    }
}
bool is_cuda(int mode) { return mode == PCL_MODE_CUDA_BASIC || mode == PCL_MODE_CUDA_OPTIMIZED; }

std::vector<int32_t> generate(int64_t n, int dist, unsigned long long seed) {
    std::vector<int32_t> x(static_cast<size_t>(n));
    expect(pcl_sort_generate(x.data(), n, dist, seed) == PCL_OK, "pcl_sort_generate failed");
    return x;
}

// Independent reference: CPU LSD radix sort, 8-bit digits, counting sort per
// pass, sign bit flipped - a different algorithm from std::sort (library
// sequential mode) and from the GPU kernels (1-bit / 4-bit).
std::vector<int32_t> radix_reference(const std::vector<int32_t>& x) {
    std::vector<uint32_t> a(x.size()), b(x.size());
    for (size_t i = 0; i < x.size(); ++i) a[i] = static_cast<uint32_t>(x[i]) ^ 0x80000000u;
    for (int shift = 0; shift < 32; shift += 8) {
        size_t count[257] = {0};
        for (uint32_t v : a) ++count[((v >> shift) & 0xFFu) + 1];
        for (int d = 0; d < 256; ++d) count[d + 1] += count[d];
        for (uint32_t v : a) b[count[(v >> shift) & 0xFFu]++] = v;
        a.swap(b);
    }
    std::vector<int32_t> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<int32_t>(a[i] ^ 0x80000000u);
    return out;
}

// Runs every mode on x and checks: output == independent reference, sorted,
// permutation (library flags) - and that the input was not modified.
bool check_case(const std::string& name, const std::vector<int32_t>& x, bool cuda_ok, int threads,
                bool print = true) {
    const int64_t n = static_cast<int64_t>(x.size());
    const std::vector<int32_t> ref = radix_reference(x);
    const std::vector<int32_t> original = x;
    std::string line;
    bool all_ok = true;
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) { line += std::string(" ") + label(mode) + "=N/A"; continue; }
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.num_threads = threads;
        cfg.validate = 1;
        std::vector<int32_t> out(x.size(), 0x5A5A5A5A);   // poison
        PclSortResult r{};
        const int32_t st = pcl_sort_benchmark(mode, x.data(), n, &cfg, ref.data(),
                                              out.empty() ? nullptr : out.data(), &r);
        const bool ok = st == PCL_OK && r.valid && r.matches_reference && r.is_sorted &&
                        r.is_permutation && out == ref && x == original;
        line += std::string(" ") + label(mode) + "=" + (ok ? "ok" : "FAIL");
        if (!ok) {
            all_ok = false;
            expect(false, name + " " + label(mode) + ": " + pcl_status_string(st) + " - " + r.message);
        }
    }
    if (print || !all_ok)
        std::printf("%-46s %-4s%s\n", name.c_str(), all_ok ? "PASS" : "FAIL", line.c_str());
    return all_ok;
}

}  // namespace

void run_sorting_correctness(const Options& o, bool cuda_ok) {
    std::printf("\n=== Sorting: correctness tests (seed %llu) ===\n", o.seed);
    std::printf("Every mode must equal an INDEPENDENT reference (CPU 8-bit LSD radix sort) element by\n");
    std::printf("element, be non-decreasing, be a permutation of the input, and leave the input unchanged.\n\n");

    // 1) Generator reproducibility and properties.
    {
        bool ok = true;
        for (int d : kDists) {
            const auto a = generate(10007, d, o.seed);
            const auto b = generate(10007, d, o.seed);
            ok &= (a == b);
        }
        const auto s = generate(10007, PCL_SORT_SORTED, o.seed);
        const auto r = generate(10007, PCL_SORT_REVERSE, o.seed);
        const auto dup = generate(10007, PCL_SORT_DUPLICATES, o.seed);
        const auto mix = generate(10007, PCL_SORT_MIXED_SIGN, o.seed);
        std::vector<int32_t> dup_sorted = dup;
        std::sort(dup_sorted.begin(), dup_sorted.end());
        const auto distinct = std::unique(dup_sorted.begin(), dup_sorted.end()) - dup_sorted.begin();
        ok &= std::is_sorted(s.begin(), s.end()) && std::is_sorted(r.rbegin(), r.rend()) && distinct <= 16;
        ok &= *std::min_element(mix.begin(), mix.end()) < 0 && *std::max_element(mix.begin(), mix.end()) > 0;
        ok &= generate(10007, PCL_SORT_UNIFORM, o.seed) != generate(10007, PCL_SORT_UNIFORM, o.seed + 1);
        std::printf("%-46s %s\n", "generator: reproducible, sorted/reverse/dup/mixed ok", yesno(ok));
        expect(ok, "sorting generator properties");
    }

    // 2) Grid: every distribution x odd / non-power-of-two / tile-boundary sizes.
    std::printf("\n-- distribution x size --\n");
    int cases = 0, passed = 0;
    for (int d : kDists) {
        for (int64_t n : {1LL, 2LL, 3LL, 7LL, 255LL, 1000LL, 1023LL, 1024LL, 1025LL, 4097LL,
                          10007LL, 100000LL, 1000000LL}) {
            ++cases;
            if (check_case(std::string(dist_name(d)) + " n=" + std::to_string(n),
                           generate(n, d, o.seed + static_cast<unsigned>(n)), cuda_ok, o.threads, false))
                ++passed;
        }
    }
    std::printf("%-46s %s (%d/%d cases, 4 modes each)\n", "grid: 6 distributions x 13 sizes",
                yesno(passed == cases), passed, cases);

    std::printf("\n-- large inputs (n = 10,000,000) --\n");
    for (int d : kDists)
        check_case(std::string(dist_name(d)) + " n=10000000", generate(10000000, d, o.seed), cuda_ok, o.threads);

    // 3) Special values and shapes.
    std::printf("\n-- special cases --\n");
    check_case("single element INT32_MIN", {INT32_MIN}, cuda_ok, o.threads);
    check_case("two elements [INT32_MAX, INT32_MIN]", {INT32_MAX, INT32_MIN}, cuda_ok, o.threads);
    check_case("extremes and neighbours, repeated", {INT32_MAX, 0, INT32_MIN, -1, 1, INT32_MIN + 1,
                                                      INT32_MAX - 1, INT32_MIN, INT32_MAX, 0, -1},
               cuda_ok, o.threads);
    check_case("all equal (n=100003, value -5)", std::vector<int32_t>(100003, -5), cuda_ok, o.threads);
    {
        std::vector<int32_t> alt(100001);
        for (size_t i = 0; i < alt.size(); ++i) alt[i] = (i % 2) ? INT32_MAX : INT32_MIN;
        check_case("alternating INT32_MIN / INT32_MAX", alt, cuda_ok, o.threads);
        std::vector<int32_t> neg(65537);
        for (size_t i = 0; i < neg.size(); ++i) neg[i] = -static_cast<int32_t>((i * 2654435761u) % 1000000) - 1;
        check_case("only negative values (n=65537)", neg, cuda_ok, o.threads);
    }
    check_case("n=3 with 16 OpenMP threads (n < threads)", {3, -2, 1}, cuda_ok, 16);

    // 4) n == 0 is valid: empty input is already sorted.
    {
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.validate = 1;
        bool ok = true;
        for (int mode : kModes) {
            PclSortResult r{};
            ok &= pcl_sort_benchmark(mode, nullptr, 0, &cfg, nullptr, nullptr, &r) == PCL_OK && r.valid &&
                  r.compute.samples == 0;
            ok &= pcl_sort_compute(mode, nullptr, nullptr, 0, 0, nullptr, 0) == PCL_OK;
        }
        std::printf("%-46s %s\n", "empty input (n=0): OK, nothing executed", yesno(ok));
        expect(ok, "empty input handling");
    }

    // 5) OpenMP thread counts (uneven chunks).
    std::printf("\n-- OpenMP thread counts (uniform, n=1000003) --\n");
    {
        const auto x = generate(1000003, PCL_SORT_UNIFORM, o.seed);
        const auto ref = radix_reference(x);
        for (int t : {1, 2, 3, 5, 7, 8, 12, 16}) {
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.num_threads = t;
            cfg.validate = 1;
            PclSortResult r{};
            const int32_t st = pcl_sort_benchmark(PCL_MODE_OPENMP, x.data(), 1000003, &cfg, ref.data(), nullptr, &r);
            const bool ok = st == PCL_OK && r.valid && r.threads_used == t && r.chunks == t;
            std::printf("threads=%-3d used=%-3d chunks=%-3d merge rounds=%d %s\n", t, r.threads_used, r.chunks,
                        r.merge_rounds, yesno(ok));
            expect(ok, "OpenMP sort with " + std::to_string(t) + " threads: " + r.message);
        }
    }

    // 6) Negative tests.
    std::printf("\n=== Sorting: negative tests ===\n");
    const auto x = generate(1000, PCL_SORT_UNIFORM, o.seed);
    PclBenchConfig cfg{};
    cfg.repetitions = 1;
    cfg.validate = 1;
    auto check = [](const std::string& what, bool ok, const char* detail) {
        std::printf("%-52s %s (%s)\n", what.c_str(), yesno(ok), detail);
        expect(ok, what);
    };
    {
        PclSortResult r{};
        check("null input with n > 0 is rejected",
              pcl_sort_benchmark(PCL_MODE_SEQUENTIAL, nullptr, 1000, &cfg, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int64_t bad_n : {-1LL, PCL_SORT_MAX_N + 1}) {
        PclSortResult r{};
        check("n = " + std::to_string(bad_n) + " is rejected",
              pcl_sort_benchmark(PCL_MODE_OPENMP, x.data(), bad_n, &cfg, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_mode : {-1, 4, 42}) {
        PclSortResult r{};
        check("unsupported mode " + std::to_string(bad_mode) + " is rejected",
              pcl_sort_benchmark(bad_mode, x.data(), 1000, &cfg, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclSortResult r{};
        check("null config is rejected",
              pcl_sort_benchmark(PCL_MODE_SEQUENTIAL, x.data(), 1000, nullptr, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
        PclBenchConfig bad = cfg;
        bad.repetitions = 0;
        check("repetitions = 0 is rejected",
              pcl_sort_benchmark(PCL_MODE_SEQUENTIAL, x.data(), 1000, &bad, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
        bad = cfg;
        bad.warmup_runs = -1;
        check("warmup_runs = -1 is rejected",
              pcl_sort_benchmark(PCL_MODE_SEQUENTIAL, x.data(), 1000, &bad, nullptr, nullptr, &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
        std::vector<int32_t> alias = x;
        check("benchmark rejects out aliasing in",
              pcl_sort_benchmark(PCL_MODE_SEQUENTIAL, alias.data(), 1000, &cfg, nullptr, alias.data(), &r) ==
                  PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        char msg[PCL_MESSAGE_LEN] = {0};
        check("compute rejects null output",
              pcl_sort_compute(PCL_MODE_SEQUENTIAL, x.data(), nullptr, 1000, 0, msg, sizeof(msg)) ==
                  PCL_ERR_INVALID_ARGUMENT, msg);
        std::vector<int32_t> buf(10);
        check("generate rejects distribution 6",
              pcl_sort_generate(buf.data(), 10, 6, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("generate rejects distribution -1",
              pcl_sort_generate(buf.data(), 10, -1, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("generate rejects null output",
              pcl_sort_generate(nullptr, 10, PCL_SORT_UNIFORM, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
    }
    {   // compute in place (in == out) is allowed
        bool ok = true;
        for (int mode : kModes) {
            if (is_cuda(mode) && !cuda_ok) continue;
            std::vector<int32_t> y = x;
            ok &= pcl_sort_compute(mode, y.data(), y.data(), 1000, 0, nullptr, 0) == PCL_OK &&
                  y == radix_reference(x);
        }
        check("compute in place (in == out) sorts correctly", ok, "all modes");
    }
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) continue;
        auto ref = radix_reference(x);
        std::swap(ref[100], ref[900]);   // wrong (unsorted) reference
        PclSortResult r{};
        const int32_t st = pcl_sort_benchmark(mode, x.data(), 1000, &cfg, ref.data(), nullptr, &r);
        check(std::string("incorrect reference detected (") + label(mode) + ")",
              st == PCL_ERR_VALIDATION_FAILED && !r.valid && !r.matches_reference && r.mismatches == 2 &&
                  r.is_sorted && r.is_permutation, r.message);
    }
}

void run_sorting_benchmarks(const Options& o, bool cuda_ok) {
    std::printf("\n=== Sorting: benchmarks (repetitions=%d, median, ms) ===\n", o.reps);
    std::printf("CPU time = sort only (input restored untimed before each run);\n");
    std::printf("GPU kern = all sort kernels (CUDA events); GPU e2e = H2D(keys) + kern + D2H(keys).\n");
    std::printf("Speedup uses e2e. Mkeys/s = n / compute median. Efficiency (OpenMP only) = speedup / threads.\n");

    for (int d : kDists) {
        for (int64_t n : o.sort_sizes) {
            if (n <= 0) continue;
            const auto x = generate(n, d, o.seed);
            std::vector<int32_t> ref = x;
            std::sort(ref.begin(), ref.end());
            std::printf("\n--- %s, n = %lld ---\n", dist_name(d), static_cast<long long>(n));
            std::printf("%-21s %7s %10s %9s %9s %9s %9s %10s %9s %8s %9s %6s %s\n", "mode", "threads", "median",
                        "min", "stddev", "H2D", "D2H", "e2e", "speedup", "effic.", "Mkeys/s", "valid", "notes");
            double t_seq = 0.0;
            for (int mode : kModes) {
                const bool gpu = is_cuda(mode);
                if (gpu && !cuda_ok) {
                    std::printf("%-21s CUDA unavailable - not run\n", label(mode));
                    continue;
                }
                PclBenchConfig cfg{};
                cfg.repetitions = o.reps;
                cfg.warmup_runs = gpu ? 2 : 1;
                cfg.num_threads = o.threads;
                cfg.validate = 1;
                PclSortResult r{};
                const int32_t st = pcl_sort_benchmark(mode, x.data(), n, &cfg, ref.data(), nullptr, &r);
                if (st != PCL_OK) {
                    std::printf("%-21s ERROR %s: %s\n", label(mode), pcl_status_string(st), r.message);
                    ++failures();
                    continue;
                }
                if (mode == PCL_MODE_SEQUENTIAL) t_seq = r.compute.median_ms;
                const double sp = (t_seq > 0 && r.end_to_end.median_ms > 0) ? t_seq / r.end_to_end.median_ms : 0.0;
                char thr[16], eff[16] = "-", h2d[16] = "-", d2h[16] = "-", notes[120] = "";
                if (gpu) std::snprintf(thr, sizeof(thr), "gpu");
                else     std::snprintf(thr, sizeof(thr), "%d", r.threads_used);
                if (mode == PCL_MODE_OPENMP && r.threads_used > 0) {
                    std::snprintf(eff, sizeof(eff), "%.1f%%", 100.0 * sp / r.threads_used);
                    std::snprintf(notes, sizeof(notes), "%d chunks, %d merge rounds", r.chunks, r.merge_rounds);
                }
                if (gpu) {
                    std::snprintf(h2d, sizeof(h2d), "%.3f", r.h2d.median_ms);
                    std::snprintf(d2h, sizeof(d2h), "%.3f", r.d2h.median_ms);
                    std::snprintf(notes, sizeof(notes), "kern-only %.2fx, %d passes x %d bit, %d launches",
                                  t_seq / r.compute.median_ms, r.passes, r.bits_per_pass, r.kernel_launches);
                }
                std::printf("%-21s %7s %10.4f %9.4f %9.4f %9s %9s %10.4f %8.2fx %8s %9.1f %6s %s\n", label(mode),
                            thr, r.compute.median_ms, r.compute.min_ms, r.compute.stddev_ms, h2d, d2h,
                            r.end_to_end.median_ms, sp, eff, r.throughput_melems, r.valid ? "yes" : "NO", notes);
            }
        }
    }
}

}  // namespace selftest
