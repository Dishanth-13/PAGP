// selftest_monte_carlo.cpp - correctness tests and benchmarks for Monte
// Carlo pi estimation, using only the public C API (pcl_api.h).
#include "pcl_api.h"
#include "selftest_common.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace selftest {
namespace {

const int kModes[] = {PCL_MODE_SEQUENTIAL, PCL_MODE_OPENMP, PCL_MODE_CUDA_BASIC};
constexpr double kPi = 3.14159265358979323846;

const char* label(int mode) {
    switch (mode) {
        case PCL_MODE_SEQUENTIAL: return "sequential";
        case PCL_MODE_OPENMP:     return "openmp";
        case PCL_MODE_CUDA_BASIC: return "cuda";
        default:                  return "unknown";
    }
}
bool is_cuda(int mode) { return mode == PCL_MODE_CUDA_BASIC; }

// ---- independent re-implementation of the documented generator ----------
uint64_t ref_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
struct RefSample { uint32_t x, y; bool inside; };
RefSample ref_sample(uint64_t seed, uint64_t i) {
    const uint64_t s0 = ref_mix(seed);
    RefSample r;
    r.x = static_cast<uint32_t>(ref_mix(s0 ^ (2 * i)) >> 33);
    r.y = static_cast<uint32_t>(ref_mix(s0 ^ (2 * i + 1)) >> 33);
    // (x^2 + y^2 <= 2^62) evaluated in long double-free exact form:
    // compare x^2 <= 2^62 - y^2 (no overflow because y^2 < 2^62)
    const uint64_t xx = static_cast<uint64_t>(r.x) * r.x;
    const uint64_t yy = static_cast<uint64_t>(r.y) * r.y;
    r.inside = xx <= (1ull << 62) - yy;
    return r;
}
int64_t ref_count(uint64_t seed, int64_t n) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) c += ref_sample(seed, static_cast<uint64_t>(i)).inside ? 1 : 0;
    return c;
}

PclMcSpec make_spec(int64_t n, uint64_t seed, int block = 0, int grid = 0) {
    PclMcSpec s{};
    s.samples = n;
    s.seed = seed;
    s.cuda_block_size = block;
    s.cuda_grid_size = grid;
    return s;
}

// All modes must reproduce `expected` exactly.
bool check_counts(const std::string& name, int64_t n, uint64_t seed, int64_t expected, bool cuda_ok,
                  int threads, bool print) {
    std::string line;
    bool all_ok = true;
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) { line += " cuda=N/A"; continue; }
        const PclMcSpec spec = make_spec(n, seed);
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.num_threads = threads;
        cfg.validate = 1;
        PclMcResult r{};
        const int32_t st = pcl_mc_benchmark(mode, &spec, &cfg, &expected, &r);
        const bool ok = st == PCL_OK && r.valid && r.inside == expected && r.inside <= n &&
                        std::isfinite(r.pi_estimate) && r.pi_estimate >= 0.0;
        line += std::string(" ") + label(mode) + "=" + (ok ? "ok" : "FAIL");
        if (!ok) {
            all_ok = false;
            expect(false, name + " " + label(mode) + ": " + pcl_status_string(st) + " - " + r.message);
        }
    }
    if (print || !all_ok)
        std::printf("%-48s %-4s%s (inside=%lld)\n", name.c_str(), all_ok ? "PASS" : "FAIL", line.c_str(),
                    static_cast<long long>(expected));
    return all_ok;
}

}  // namespace

void run_monte_carlo_correctness(const Options& o, bool cuda_ok) {
    std::printf("\n=== Monte Carlo pi: correctness tests ===\n");
    std::printf("Sample i: x,y = splitmix64(splitmix64(seed) ^ (2i | 2i+1)) >> 33 in [0, 2^31);\n");
    std::printf("inside <=> x^2 + y^2 <= 2^62. Every mode must reproduce an INDEPENDENT count EXACTLY.\n\n");

    // 1) The library generator equals the independent re-implementation.
    {
        bool ok = true;
        for (uint64_t seed : {0ull, 1ull, 42ull, 0xFFFFFFFFFFFFFFFFull, static_cast<unsigned long long>(o.seed)}) {
            for (int64_t i : {0LL, 1LL, 2LL, 1000LL, 123456789LL, (1LL << 40) + 3, PCL_MC_MAX_SAMPLES - 1}) {
                uint32_t x = 0, y = 0;
                int32_t in = -1;
                ok &= pcl_mc_sample(seed, i, &x, &y, &in) == PCL_OK;
                const RefSample r = ref_sample(seed, static_cast<uint64_t>(i));
                ok &= x == r.x && y == r.y && (in == 1) == r.inside && x < (1u << 31) && y < (1u << 31);
            }
        }
        std::printf("%-48s %s\n", "generator == independent re-implementation", yesno(ok));
        expect(ok, "pcl_mc_sample differs from the documented generator");
    }

    // 2) Exact counts for many sizes and seeds (independent reference).
    std::printf("\n-- sample counts x seeds (reference: independent C++ loop) --\n");
    int cases = 0, passed = 0;
    for (uint64_t seed : {0ull, 1ull, static_cast<unsigned long long>(o.seed)}) {
        for (int64_t n : {1LL, 2LL, 3LL, 7LL, 31LL, 32LL, 33LL, 255LL, 256LL, 257LL, 1000LL, 1023LL, 4097LL,
                          100003LL, 1000000LL}) {
            ++cases;
            if (check_counts("seed=" + std::to_string(seed) + " n=" + std::to_string(n), n, seed,
                             ref_count(seed, n), cuda_ok, o.threads, false))
                ++passed;
        }
    }
    std::printf("%-48s %s (%d/%d cases, 3 modes each)\n", "grid: 3 seeds x 15 sample counts",
                yesno(passed == cases), passed, cases);
    check_counts("n=10000019 (prime), seed=" + std::to_string(o.seed), 10000019, o.seed,
                 ref_count(o.seed, 10000019), cuda_ok, o.threads, true);
    {
        // 10^8: reference = sequential mode (the independent loop agrees on all smaller n)
        const PclMcSpec spec = make_spec(100000000, o.seed);
        int64_t seq = -1;
        pcl_mc_compute(PCL_MODE_SEQUENTIAL, &spec, 0, &seq, nullptr, 0);
        check_counts("n=100000000, seed=" + std::to_string(o.seed), 100000000, o.seed, seq, cuda_ok, o.threads, true);
    }

    // 3) Reproducibility and seed sensitivity.
    {
        const PclMcSpec a = make_spec(1000000, 1), b = make_spec(1000000, 2);
        int64_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        bool ok = true;
        for (int mode : kModes) {
            if (is_cuda(mode) && !cuda_ok) continue;
            ok &= pcl_mc_compute(mode, &a, 0, &c1, nullptr, 0) == PCL_OK;
            ok &= pcl_mc_compute(mode, &a, 0, &c2, nullptr, 0) == PCL_OK;
            ok &= pcl_mc_compute(mode, &b, 0, &c3, nullptr, 0) == PCL_OK;
            ok &= c1 == c2;
            if (c4 == 0) c4 = c1;
            ok &= c1 == c4;   // every mode identical
        }
        ok &= c1 != c3;   // different seeds give different counts here
        std::printf("%-48s %s (seed 1: %lld, seed 2: %lld)\n", "same seed repeatable, other seed differs",
                    yesno(ok), static_cast<long long>(c1), static_cast<long long>(c3));
        expect(ok, "Monte Carlo reproducibility / seed sensitivity");
    }

    // 4) OpenMP thread counts.
    std::printf("\n-- OpenMP thread counts (n=10000019) --\n");
    {
        const int64_t expected = ref_count(o.seed, 10000019);
        for (int t : {1, 2, 3, 5, 7, 8, 12, 16}) {
            const PclMcSpec spec = make_spec(10000019, o.seed);
            PclBenchConfig cfg{};
            cfg.repetitions = 1;
            cfg.num_threads = t;
            cfg.validate = 1;
            PclMcResult r{};
            const int32_t st = pcl_mc_benchmark(PCL_MODE_OPENMP, &spec, &cfg, &expected, &r);
            const bool ok = st == PCL_OK && r.valid && r.threads_used == t;
            std::printf("threads=%-3d used=%-3d %s\n", t, r.threads_used, yesno(ok));
            expect(ok, "OpenMP Monte Carlo with " + std::to_string(t) + " threads: " + r.message);
        }
    }

    // 5) CUDA launch configurations: the count must not depend on them.
    if (cuda_ok) {
        std::printf("\n-- CUDA block x grid configurations (n=1000003) --\n");
        const int64_t expected = ref_count(o.seed, 1000003);
        int cfgs = 0, good = 0;
        for (int block : {32, 64, 128, 256, 512, 1024}) {
            for (int grid : {1, 7, 160, 4096, 0}) {
                const PclMcSpec spec = make_spec(1000003, o.seed, block, grid);
                int64_t c = -1;
                const int32_t st = pcl_mc_compute(PCL_MODE_CUDA_BASIC, &spec, 0, &c, nullptr, 0);
                ++cfgs;
                if (st == PCL_OK && c == expected) ++good;
                else expect(false, "CUDA block=" + std::to_string(block) + " grid=" + std::to_string(grid));
            }
        }
        std::printf("%-48s %s (%d/%d configurations)\n", "6 block sizes x 5 grid sizes", yesno(good == cfgs),
                    good, cfgs);
    }

    // 6) Statistical sanity (about the ESTIMATOR, identical for all modes).
    std::printf("\n-- statistics of the estimate (same for every mode) --\n");
    for (int64_t n : {1000000LL, 10000000LL, 100000000LL}) {
        const PclMcSpec spec = make_spec(n, o.seed);
        PclBenchConfig cfg{};
        cfg.repetitions = 1;
        cfg.validate = 0;
        PclMcResult r{};
        const int32_t st = pcl_mc_benchmark(PCL_MODE_OPENMP, &spec, &cfg, nullptr, &r);
        const bool ok = st == PCL_OK && r.abs_error <= 5.0 * r.std_error;   // 5-sigma sanity bound
        std::printf("n=%-10lld pi~%.8f |err|=%.2e  SE=%.2e  |err|/SE=%.2f  %s\n", static_cast<long long>(n),
                    r.pi_estimate, r.abs_error, r.std_error, r.abs_error / r.std_error, yesno(ok));
        expect(ok, "estimate outside 5 standard errors for n=" + std::to_string(n));
    }
    {
        const PclMcSpec spec = make_spec(1, o.seed);
        int64_t c = -1;
        pcl_mc_compute(PCL_MODE_SEQUENTIAL, &spec, 0, &c, nullptr, 0);
        const bool ok = c == 0 || c == 1;
        std::printf("%-48s %s (estimate %.1f)\n", "n=1: estimate is 0 or 4", yesno(ok), 4.0 * static_cast<double>(c));
        expect(ok, "n=1 count");
    }

    // 7) Negative tests.
    std::printf("\n=== Monte Carlo pi: negative tests ===\n");
    PclBenchConfig cfg{};
    cfg.repetitions = 1;
    cfg.validate = 1;
    auto check = [](const std::string& what, bool ok, const char* detail) {
        std::printf("%-52s %s (%s)\n", what.c_str(), yesno(ok), detail);
        expect(ok, what);
    };
    auto bench = [&](int mode, const PclMcSpec* s, const PclBenchConfig* c, const int64_t* ref, PclMcResult& r) {
        return pcl_mc_benchmark(mode, s, c, ref, &r);
    };
    {
        PclMcResult r{};
        check("null spec is rejected", bench(PCL_MODE_SEQUENTIAL, nullptr, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
        const PclMcSpec ok_spec = make_spec(1000, 1);
        check("null config is rejected", bench(PCL_MODE_SEQUENTIAL, &ok_spec, nullptr, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
        PclBenchConfig bad = cfg;
        bad.repetitions = 0;
        check("repetitions = 0 is rejected", bench(PCL_MODE_SEQUENTIAL, &ok_spec, &bad, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
        bad = cfg;
        bad.warmup_runs = -2;
        check("warmup_runs < 0 is rejected", bench(PCL_MODE_SEQUENTIAL, &ok_spec, &bad, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int64_t bad_n : {0LL, -5LL, PCL_MC_MAX_SAMPLES + 1}) {
        PclMcResult r{};
        const PclMcSpec s = make_spec(bad_n, 1);
        check("samples = " + std::to_string(bad_n) + " is rejected",
              bench(PCL_MODE_OPENMP, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_block : {16, 33, 2048, -32}) {
        PclMcResult r{};
        const PclMcSpec s = make_spec(1000, 1, bad_block, 0);
        check("cuda_block_size = " + std::to_string(bad_block) + " is rejected",
              bench(PCL_MODE_CUDA_BASIC, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        PclMcResult r{};
        const PclMcSpec s = make_spec(1000, 1, 0, -1);
        check("cuda_grid_size = -1 is rejected", bench(PCL_MODE_CUDA_BASIC, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    for (int bad_mode : {-1, 3, 4, 42}) {
        PclMcResult r{};
        const PclMcSpec s = make_spec(1000, 1);
        check("mode " + std::to_string(bad_mode) + " is rejected",
              bench(bad_mode, &s, &cfg, nullptr, r) == PCL_ERR_INVALID_ARGUMENT, r.message);
    }
    {
        char msg[PCL_MESSAGE_LEN] = {0};
        const PclMcSpec s = make_spec(1000, 1);
        check("compute rejects null output",
              pcl_mc_compute(PCL_MODE_SEQUENTIAL, &s, 0, nullptr, msg, sizeof(msg)) == PCL_ERR_INVALID_ARGUMENT, msg);
        check("sample rejects index -1", pcl_mc_sample(1, -1, nullptr, nullptr, nullptr) == PCL_ERR_INVALID_ARGUMENT, "-");
        check("sample rejects index 2^62", pcl_mc_sample(1, PCL_MC_MAX_SAMPLES, nullptr, nullptr, nullptr) == PCL_ERR_INVALID_ARGUMENT, "-");
    }
    for (int mode : kModes) {
        if (is_cuda(mode) && !cuda_ok) continue;
        const PclMcSpec s = make_spec(10000, 1);
        const int64_t wrong = ref_count(1, 10000) + 1;
        PclMcResult r{};
        const int32_t st = bench(mode, &s, &cfg, &wrong, r);
        check(std::string("incorrect reference count detected (") + label(mode) + ")",
              st == PCL_ERR_VALIDATION_FAILED && r.validated && !r.valid && r.compute.samples == 1, r.message);
    }
}

void run_monte_carlo_benchmarks(const Options& o, bool cuda_ok) {
    std::printf("\n=== Monte Carlo pi: benchmarks (repetitions=%d, median, ms, seed %llu) ===\n", o.reps, o.seed);
    std::printf("CPU time = generate + test + count; GPU kern = counter reset + kernel (CUDA events);\n");
    std::printf("GPU e2e = kern + D2H(8 bytes); there is NO input transfer. Speedup uses e2e.\n");
    std::printf("Msamples/s = n / compute median. Efficiency (OpenMP only) = speedup / threads.\n");
    std::printf("pi estimate, |error| and SE describe the ESTIMATOR - identical for every mode.\n");

    for (int64_t n : o.mc_sizes) {
        if (n <= 0) continue;
        const PclMcSpec spec = make_spec(n, o.seed);
        int64_t ref = 0;
        pcl_mc_compute(PCL_MODE_SEQUENTIAL, &spec, 0, &ref, nullptr, 0);
        const double est = 4.0 * static_cast<double>(ref) / static_cast<double>(n);
        const double se = 4.0 * std::sqrt((kPi / 4) * (1 - kPi / 4) / static_cast<double>(n));
        std::printf("\n--- n = %lld samples: inside = %lld, pi ~ %.8f, |error| = %.2e, SE = %.2e ---\n",
                    static_cast<long long>(n), static_cast<long long>(ref), est, std::fabs(est - kPi), se);
        std::printf("%-12s %7s %10s %9s %9s %9s %10s %9s %8s %11s %6s %s\n", "mode", "threads", "median", "min",
                    "stddev", "D2H", "e2e", "speedup", "effic.", "Msamples/s", "valid", "notes");
        double t_seq = 0.0;
        for (int mode : kModes) {
            const bool gpu = is_cuda(mode);
            if (gpu && !cuda_ok) {
                std::printf("%-12s CUDA unavailable - not run\n", label(mode));
                continue;
            }
            PclBenchConfig cfg{};
            cfg.repetitions = o.reps;
            cfg.warmup_runs = gpu ? 2 : 1;
            cfg.num_threads = o.threads;
            cfg.validate = 1;
            PclMcResult r{};
            const int32_t st = pcl_mc_benchmark(mode, &spec, &cfg, &ref, &r);
            if (st != PCL_OK) {
                std::printf("%-12s ERROR %s: %s\n", label(mode), pcl_status_string(st), r.message);
                ++failures();
                continue;
            }
            if (mode == PCL_MODE_SEQUENTIAL) t_seq = r.compute.median_ms;
            const double sp = (t_seq > 0 && r.end_to_end.median_ms > 0) ? t_seq / r.end_to_end.median_ms : 0.0;
            char thr[16], eff[16] = "-", d2h[16] = "-", notes[96] = "";
            if (gpu) std::snprintf(thr, sizeof(thr), "gpu");
            else     std::snprintf(thr, sizeof(thr), "%d", r.threads_used);
            if (mode == PCL_MODE_OPENMP && r.threads_used > 0)
                std::snprintf(eff, sizeof(eff), "%.1f%%", 100.0 * sp / r.threads_used);
            if (gpu) {
                std::snprintf(d2h, sizeof(d2h), "%.4f", r.d2h.median_ms);
                std::snprintf(notes, sizeof(notes), "kern-only %.1fx, grid %d x %d", t_seq / r.compute.median_ms,
                              r.grid_size, r.block_size);
            }
            std::printf("%-12s %7s %10.4f %9.4f %9.4f %9s %10.4f %8.2fx %8s %11.1f %6s %s\n", label(mode), thr,
                        r.compute.median_ms, r.compute.min_ms, r.compute.stddev_ms, d2h, r.end_to_end.median_ms, sp,
                        eff, r.throughput_msamples, r.valid ? "yes" : "NO", notes);
        }
    }
}

}  // namespace selftest
