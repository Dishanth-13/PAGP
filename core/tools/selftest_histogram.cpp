// selftest_histogram.cpp - correctness tests and benchmarks for the
// histogram, using only the public C API (pcl_api.h).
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
const int kDists[] = {PCL_DIST_UNIFORM, PCL_DIST_NORMAL, PCL_DIST_SKEWED, PCL_DIST_CONCENTRATED};
constexpr int32_t kMin = 0;
constexpr int32_t kMax = (1 << 20) - 1;   // default value range [0, 2^20 - 1]

const char* label(int mode) {
    switch (mode) {
        case PCL_MODE_SEQUENTIAL:     return "sequential";
        case PCL_MODE_OPENMP:         return "openmp";
        case PCL_MODE_CUDA_BASIC:     return "cuda_global_atomic";
        case PCL_MODE_CUDA_OPTIMIZED: return "cuda_shared";
        default:                      return "unknown";
    }
}
const char* dist_name(int d) {
    switch (d) {
        case PCL_DIST_UNIFORM:      return "uniform";
        case PCL_DIST_NORMAL:       return "normal";
        case PCL_DIST_SKEWED:       return "skewed";
        case PCL_DIST_CONCENTRATED: return "concentrated";
        default:                    return "invalid";
    }
}
bool is_cuda(int mode) { return mode == PCL_MODE_CUDA_BASIC || mode == PCL_MODE_CUDA_OPTIMIZED; }

std::vector<int32_t> generate(int64_t n, int dist, int32_t lo, int32_t hi, unsigned long long seed) {
    std::vector<int32_t> x(static_cast<size_t>(n));
    const int32_t st = pcl_hist_generate(x.data(), n, dist, lo, hi, seed);
    expect(st == PCL_OK, "pcl_hist_generate failed");
    return x;
}

// Independent reference: bin b starts at edge[b] = min + ceil(b*W/B). Each
// value is placed by binary search over the edges - no division formula,
// different code path from the library.
struct IndepResult {
    std::vector<uint64_t> hist;
    int64_t out_of_range = 0;
};
IndepResult independent_histogram(const std::vector<int32_t>& x, const PclHistSpec& s) {
    const int64_t W = static_cast<int64_t>(s.max_value) - s.min_value + 1;
    std::vector<int64_t> edges(static_cast<size_t>(s.bins));
    for (int b = 0; b < s.bins; ++b) {
        const long long num = static_cast<long long>(b) * W;   // <= 2^16 * 2^32
        edges[static_cast<size_t>(b)] = s.min_value + (num + s.bins - 1) / s.bins;
    }
    IndepResult r;
    r.hist.assign(static_cast<size_t>(s.bins), 0u);
    for (int32_t v : x) {
        if (v < s.min_value || v > s.max_value) { ++r.out_of_range; continue; }
        const auto it = std::upper_bound(edges.begin(), edges.end(), static_cast<int64_t>(v));
        ++r.hist[static_cast<size_t>(it - edges.begin() - 1)];
    }
    return r;
}

// Runs every mode on x, checks it against the independent reference, and
// prints one line. Returns true if everything matched.
bool check_case(const std::string& name, const std::vector<int32_t>& x, const PclHistSpec& spec,
                bool cuda_ok, int threads, bool print = true) {
    const int64_t n = static_cast<int64_t>(x.size());
    const IndepResult ind = independent_histogram(x, spec);
    std::string line;
    bool all_ok = true;
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) { line += std::string(" ") + label(mode) + "=N/A"; continue; }
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.num_threads = threads;
        cfg.validate = 1;
        std::vector<uint64_t> out(static_cast<size_t>(spec.bins), 0xDEADBEEFull);   // poison
        PclHistResult r{};
        const int32_t st = pcl_hist_benchmark(mode, x.data(), n, &spec, &cfg, ind.hist.data(), out.data(), &r);
        const bool ok = st == PCL_OK && r.valid && out == ind.hist && r.out_of_range == ind.out_of_range &&
                        r.total_count + r.out_of_range == n;
        line += std::string(" ") + label(mode) + "=" + (ok ? "ok" : "FAIL");
        if (!ok) {
            all_ok = false;
            expect(false, name + " " + label(mode) + ": " + pcl_status_string(st) + " - " + r.message);
        }
    }
    if (print || !all_ok)
        std::printf("%-58s %-4s%s\n", name.c_str(), all_ok ? "PASS" : "FAIL", line.c_str());
    return all_ok;
}

PclHistSpec make_spec(int bins, int32_t lo = kMin, int32_t hi = kMax) {
    PclHistSpec s{};
    s.bins = bins;
    s.min_value = lo;
    s.max_value = hi;
    return s;
}

// Values exactly on, just below and just above every bin edge, plus the
// range extremes and out-of-range neighbours.
std::vector<int32_t> boundary_values(const PclHistSpec& s) {
    const int64_t W = static_cast<int64_t>(s.max_value) - s.min_value + 1;
    std::vector<int32_t> v;
    auto push = [&](int64_t val) {
        if (val >= INT32_MIN && val <= INT32_MAX) v.push_back(static_cast<int32_t>(val));
    };
    for (int b = 0; b <= s.bins; ++b) {
        const int64_t edge = s.min_value + (static_cast<long long>(b) * W + s.bins - 1) / s.bins;
        push(edge - 1);
        push(edge);
        push(edge + 1);
    }
    push(s.min_value); push(s.max_value);
    push(static_cast<int64_t>(s.min_value) - 1); push(static_cast<int64_t>(s.max_value) + 1);
    push(INT32_MIN); push(INT32_MAX);
    return v;
}

}  // namespace

void run_histogram_correctness(const Options& o, bool cuda_ok) {
    std::printf("\n=== Histogram: correctness tests (seed %llu) ===\n", o.seed);
    std::printf("Bin rule: bin(x) = floor((x - min) * bins / (max - min + 1)), exact integer math;\n");
    std::printf("max falls in the last bin; values outside [min, max] go to out_of_range.\n");
    std::printf("Every mode must match an INDEPENDENT reference (edge table + binary search) exactly,\n");
    std::printf("and sum(bins) + out_of_range must equal n.\n\n");

    // 1) Reproducibility of the generator.
    {
        const auto a = generate(100000, PCL_DIST_NORMAL, kMin, kMax, o.seed);
        const auto b = generate(100000, PCL_DIST_NORMAL, kMin, kMax, o.seed);
        const auto c = generate(100000, PCL_DIST_NORMAL, kMin, kMax, o.seed + 1);
        bool in_range = true;
        for (int d : kDists)
            for (int32_t v : generate(100000, d, -50, 49, o.seed)) in_range &= (v >= -50 && v <= 49);
        const bool ok = a == b && a != c && in_range;
        std::printf("%-58s %s\n", "generator: same seed identical, new seed differs, in range", yesno(ok));
        expect(ok, "generator reproducibility / range");
    }

    // 2) Full grid: distribution x bins x size (default range [0, 2^20-1]).
    std::printf("\n-- distribution x bins x size (range [0, 1048575]) --\n");
    int grid_cases = 0, grid_pass = 0;
    for (int d : kDists) {
        for (int bins : {16, 64, 256, 1024}) {
            for (int64_t n : {1LL, 7LL, 1000LL, 100003LL, 1000000LL}) {
                const auto x = generate(n, d, kMin, kMax, o.seed + static_cast<unsigned>(bins));
                const std::string name = std::string(dist_name(d)) + " bins=" + std::to_string(bins) +
                                         " n=" + std::to_string(n);
                ++grid_cases;
                if (check_case(name, x, make_spec(bins), cuda_ok, o.threads, /*print=*/false)) ++grid_pass;
            }
        }
    }
    std::printf("%-58s %s (%d/%d cases, 4 modes each)\n", "grid: 4 distributions x 4 bin counts x 5 sizes",
                yesno(grid_pass == grid_cases), grid_pass, grid_cases);

    // 3) Large inputs.
    std::printf("\n-- large inputs (n = 10,000,000) --\n");
    for (int d : kDists)
        for (int bins : {16, 1024}) {
            const auto x = generate(10000000, d, kMin, kMax, o.seed);
            check_case(std::string(dist_name(d)) + " bins=" + std::to_string(bins) + " n=10000000",
                       x, make_spec(bins), cuda_ok, o.threads);
        }

    // 4) Boundaries, extremes, empty bins, out-of-range values, large bin counts.
    std::printf("\n-- boundaries and special cases --\n");
    {
        const PclHistSpec s = make_spec(64, 0, 999);   // W = 1000 not divisible by 64
        check_case("edges +/-1, W=1000 not divisible by bins=64", boundary_values(s), s, cuda_ok, o.threads);
    }
    {
        const PclHistSpec s = make_spec(16, -1000, 999);
        check_case("negative range [-1000, 999], bins=16, edges +/-1", boundary_values(s), s, cuda_ok, o.threads);
    }
    {
        const PclHistSpec s = make_spec(1024, INT32_MIN, INT32_MAX);   // W = 2^32, 64-bit path
        auto x = boundary_values(s);
        const auto r = generate(100003, PCL_DIST_UNIFORM, INT32_MIN, INT32_MAX, o.seed);
        x.insert(x.end(), r.begin(), r.end());
        check_case("full int32 range, bins=1024 (64-bit bin math)", x, s, cuda_ok, o.threads);
    }
    {
        const PclHistSpec s = make_spec(1, INT32_MIN, INT32_MAX);      // W = 2^32, B = 1
        check_case("full int32 range, bins=1", boundary_values(s), s, cuda_ok, o.threads);
    }
    {
        const PclHistSpec s = make_spec(256, 10, 265);                 // bins == W: one value per bin
        std::vector<int32_t> x;
        for (int rep = 0; rep < 3; ++rep)
            for (int32_t v = 10; v <= 265; ++v) x.push_back(v);
        check_case("bins == range width (256 values, 1 per bin)", x, s, cuda_ok, o.threads);
    }
    {
        const PclHistSpec s = make_spec(256);
        std::vector<int32_t> x(100001, kMax);                          // all at the maximum
        check_case("all values == max (only last bin non-empty)", x, s, cuda_ok, o.threads);
        std::vector<int32_t> y(100001, kMin);
        check_case("all values == min (only bin 0 non-empty)", y, s, cuda_ok, o.threads);
        std::vector<int32_t> one(1, kMax);
        check_case("single element n=1 at the maximum", one, s, cuda_ok, o.threads);
    }
    {
        // Mostly out-of-range: full-int32 uniform values against [0, 2^20-1].
        const auto x = generate(1000003, PCL_DIST_UNIFORM, INT32_MIN, INT32_MAX, o.seed);
        check_case("out-of-range values (99.97%) counted separately", x, make_spec(256), cuda_ok, o.threads);
    }
    {
        // Concentrated input with many bins -> mostly empty bins.
        const auto x = generate(1000003, PCL_DIST_CONCENTRATED, kMin, kMax, o.seed);
        check_case("concentrated, bins=1024 (most bins empty)", x, make_spec(1024), cuda_ok, o.threads);
    }
    for (int bins : {2048, 4096, 8192, 8193, 65536}) {
        // Shared-memory kernel: replicas 4/2/1 and 1/2/8 bin windows.
        const auto x = generate(1000003, PCL_DIST_SKEWED, kMin, kMax, o.seed);
        check_case("large bin count bins=" + std::to_string(bins) + " (shared windows/replicas)",
                   x, make_spec(bins), cuda_ok, o.threads);
    }

    // 5) OpenMP thread counts.
    std::printf("\n-- OpenMP thread counts (concentrated, bins=256, n=1000003) --\n");
    {
        const auto x = generate(1000003, PCL_DIST_CONCENTRATED, kMin, kMax, o.seed);
        const PclHistSpec s = make_spec(256);
        const IndepResult ind = independent_histogram(x, s);
        for (int t : {1, 2, 3, 5, 8, 12, 16}) {
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.num_threads = t;
            cfg.validate = 1;
            PclHistResult r{};
            const int32_t st = pcl_hist_benchmark(PCL_MODE_OPENMP, x.data(), 1000003, &s, &cfg,
                                                  ind.hist.data(), nullptr, &r);
            const bool ok = st == PCL_OK && r.valid && r.threads_used == t;
            std::printf("threads=%-3d used=%-3d %s\n", t, r.threads_used, yesno(ok));
            expect(ok, "OpenMP histogram with " + std::to_string(t) + " threads: " + r.message);
        }
    }

    // 6) Negative tests.
    std::printf("\n=== Histogram: negative tests ===\n");
    const auto x = generate(1000, PCL_DIST_UNIFORM, kMin, kMax, o.seed);
    PclBenchConfig cfg{};
    cfg.repetitions = 1;
    cfg.validate = 1;
    auto check = [](const std::string& what, bool ok, const char* detail) {
        std::printf("%-52s %s (%s)\n", what.c_str(), yesno(ok), detail);
        expect(ok, what);
    };
    auto bench = [&](int mode, const int32_t* data, int64_t n, const PclHistSpec* s,
                     const PclBenchConfig* c, const uint64_t* ref, PclHistResult& r) {
        return pcl_hist_benchmark(mode, data, n, s, c, ref, nullptr, &r);
    };
    const PclHistSpec good = make_spec(256);
    {
        PclHistResult r{};
        check("null input pointer is rejected",
              bench(PCL_MODE_SEQUENTIAL, nullptr, 1000, &good, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclHistResult r{};
        check("null spec is rejected",
              bench(PCL_MODE_SEQUENTIAL, x.data(), 1000, nullptr, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclHistResult r{};
        check("null config is rejected",
              bench(PCL_MODE_SEQUENTIAL, x.data(), 1000, &good, nullptr, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int64_t bad_n : {0LL, -3LL}) {
        PclHistResult r{};
        check("n = " + std::to_string(bad_n) + " is rejected",
              bench(PCL_MODE_OPENMP, x.data(), bad_n, &good, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_bins : {0, -1, PCL_HIST_MAX_BINS + 1}) {
        PclHistResult r{};
        const PclHistSpec s = make_spec(bad_bins);
        check("bins = " + std::to_string(bad_bins) + " is rejected",
              bench(PCL_MODE_SEQUENTIAL, x.data(), 1000, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclHistResult r{};
        const PclHistSpec s = make_spec(101, 0, 99);   // more bins than values
        check("bins > range width is rejected",
              bench(PCL_MODE_SEQUENTIAL, x.data(), 1000, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclHistResult r{};
        const PclHistSpec s = make_spec(16, 10, 9);
        check("min > max is rejected",
              bench(PCL_MODE_SEQUENTIAL, x.data(), 1000, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_mode : {-1, 4, 42}) {
        PclHistResult r{};
        check("unsupported mode " + std::to_string(bad_mode) + " is rejected",
              bench(bad_mode, x.data(), 1000, &good, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        std::vector<int32_t> buf(10);
        check("invalid distribution 4 is rejected",
              pcl_hist_generate(buf.data(), 10, 4, 0, 99, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("invalid distribution -1 is rejected",
              pcl_hist_generate(buf.data(), 10, -1, 0, 99, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("generate rejects min > max",
              pcl_hist_generate(buf.data(), 10, PCL_DIST_UNIFORM, 5, 4, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("generate rejects null output",
              pcl_hist_generate(nullptr, 10, PCL_DIST_UNIFORM, 0, 9, 1) == PCL_ERR_INVALID_ARGUMENT, "-");
    }
    {
        char msg[PCL_MESSAGE_LEN] = {0};
        check("compute rejects null histogram output",
              pcl_hist_compute(PCL_MODE_SEQUENTIAL, x.data(), 1000, &good, 0, nullptr, nullptr, msg,
                               sizeof(msg)) == PCL_ERR_INVALID_ARGUMENT, msg);
    }
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) continue;
        std::vector<uint64_t> ref(256);
        int64_t oor = 0;
        pcl_hist_compute(PCL_MODE_SEQUENTIAL, x.data(), 1000, &good, 0, ref.data(), &oor, nullptr, 0);
        ref[17] += 1;   // one count moved: totals now inconsistent with the data
        ref[18] -= (ref[18] > 0 ? 1 : 0);
        PclHistResult r{};
        const int32_t st = bench(mode, x.data(), 1000, &good, &cfg, ref.data(), r);
        check(std::string("incorrect reference detected (") + label(mode) + ")",
              st == PCL_ERR_VALIDATION_FAILED && r.validated && !r.valid && r.mismatched_bins >= 1, r.message);
    }
}

void run_histogram_benchmarks(const Options& o, bool cuda_ok) {
    std::printf("\n=== Histogram: benchmarks (repetitions=%d, median, ms, range [0, 1048575]) ===\n", o.reps);
    std::printf("CPU time = histogram only; GPU kern = counter reset + histogram kernel(s) (CUDA events);\n");
    std::printf("GPU e2e = H2D(int32 input) + kern + D2H(counters). Speedup uses e2e.\n");
    std::printf("Melem/s = n / compute median. Efficiency (OpenMP only) = speedup / threads.\n");
    std::printf("max bin = share of all elements in the fullest bin (contention indicator).\n");

    for (int d : kDists) {
        for (int bins : o.hist_bins) {
            for (int64_t n : o.hist_sizes) {
                if (n <= 0) continue;
                const auto x = generate(n, d, kMin, kMax, o.seed);
                const PclHistSpec s = make_spec(bins);
                std::vector<uint64_t> ref(static_cast<size_t>(bins));
                pcl_hist_compute(PCL_MODE_SEQUENTIAL, x.data(), n, &s, 0, ref.data(), nullptr, nullptr, 0);

                std::printf("\n--- %s, n = %lld, bins = %d ---\n", dist_name(d), static_cast<long long>(n), bins);
                std::printf("%-19s %7s %10s %9s %9s %9s %9s %10s %9s %8s %9s %8s %6s %s\n", "mode", "threads",
                            "median", "min", "stddev", "H2D", "D2H", "e2e", "speedup", "effic.", "Melem/s",
                            "max bin", "valid", "notes");
                double t_seq = 0.0;
                for (int mode : kModes) {
                    const bool gpu = is_cuda(mode);
                    if (gpu && !cuda_ok) {
                        std::printf("%-19s CUDA unavailable - not run\n", label(mode));
                        continue;
                    }
                    PclBenchConfig cfg{};
                    cfg.repetitions = o.reps;
                    cfg.warmup_runs = gpu ? 2 : 1;
                    cfg.num_threads = o.threads;
                    cfg.validate = 1;
                    PclHistResult r{};
                    const int32_t st = pcl_hist_benchmark(mode, x.data(), n, &s, &cfg, ref.data(), nullptr, &r);
                    if (st != PCL_OK) {
                        std::printf("%-19s ERROR %s: %s\n", label(mode), pcl_status_string(st), r.message);
                        ++failures();
                        continue;
                    }
                    if (mode == PCL_MODE_SEQUENTIAL) t_seq = r.compute.median_ms;
                    const double sp = (t_seq > 0 && r.end_to_end.median_ms > 0) ? t_seq / r.end_to_end.median_ms : 0.0;
                    char thr[16], eff[16] = "-", h2d[16] = "-", d2h[16] = "-", notes[120] = "";
                    if (gpu) std::snprintf(thr, sizeof(thr), "gpu");
                    else     std::snprintf(thr, sizeof(thr), "%d", r.threads_used);
                    if (mode == PCL_MODE_OPENMP && r.threads_used > 0)
                        std::snprintf(eff, sizeof(eff), "%.1f%%", 100.0 * sp / r.threads_used);
                    if (gpu) {
                        std::snprintf(h2d, sizeof(h2d), "%.3f", r.h2d.median_ms);
                        std::snprintf(d2h, sizeof(d2h), "%.3f", r.d2h.median_ms);
                        if (mode == PCL_MODE_CUDA_OPTIMIZED)
                            std::snprintf(notes, sizeof(notes), "kern-only %.1fx, grid %d, %d replicas, %d B smem",
                                          t_seq / r.compute.median_ms, r.grid_size, r.replicas, r.shared_mem_bytes);
                        else
                            std::snprintf(notes, sizeof(notes), "kern-only %.1fx, grid %d",
                                          t_seq / r.compute.median_ms, r.grid_size);
                    }
                    std::printf("%-19s %7s %10.4f %9.4f %9.4f %9s %9s %10.4f %8.2fx %8s %9.1f %7.1f%% %6s %s\n",
                                label(mode), thr, r.compute.median_ms, r.compute.min_ms, r.compute.stddev_ms,
                                h2d, d2h, r.end_to_end.median_ms, sp, eff, r.throughput_melems,
                                100.0 * static_cast<double>(r.max_bin_count) / static_cast<double>(n),
                                r.valid ? "yes" : "NO", notes);
                }
            }
        }
    }
}

}  // namespace selftest
