// common.h - internal (non-exported) helpers shared by all algorithm modules.
// Nothing in this header crosses the C API boundary.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pcl_api.h"

namespace pcl {

// ---------------------------------------------------------------- random.cpp
// Stateless, index-based generator (SplitMix64 finaliser). value(seed, i) is
// independent of thread count or execution order -> reproducible inputs.
uint64_t splitmix64(uint64_t x);
float    uniform_pm1(uint64_t seed, uint64_t index);   // in [-1, 1)
void     fill_uniform(float* out, std::size_t count, uint64_t seed);
// Same values as fill_uniform (float -> double is exact), stored as double.
void     fill_uniform(double* out, std::size_t count, uint64_t seed);
// Uniform double in [0, 1) with 53 random bits, for draw `draw` of element i.
double   uniform01(uint64_t seed, uint64_t index, uint32_t draw);
// Integer inputs in [min_value, max_value] following a PclDistribution
// (see pcl_api.h). Counter-based: value i depends only on (seed, i), so the
// result is identical for any thread count. Returns PCL_ERR_INVALID_ARGUMENT
// for an unknown distribution or min_value > max_value.
PclStatus fill_distribution(int32_t* out, std::size_t count, int32_t distribution,
                            int32_t min_value, int32_t max_value, uint64_t seed);
// Sorting inputs following a PclSortDistribution (see pcl_api.h).
// Deterministic for a given (count, distribution, seed).
PclStatus fill_sort_input(int32_t* out, std::size_t count, int32_t distribution, uint64_t seed);

// ------------------------------------------------------------- benchmark.cpp
using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Median / min / max / mean / sample stddev of the given samples (ms).
PclTimingStats compute_stats(const std::vector<double>& samples_ms);
PclTimingStats empty_stats();

// First / third quartile and IQR of the samples, by linear interpolation
// between order statistics (NumPy's default "linear" method):
//   q(p) = v[floor(h)] + (h - floor(h)) * (v[floor(h)+1] - v[floor(h)]),
//   h = (n - 1) * p, v sorted ascending.
// valid = 1 only when there are at least kMinQuartileSamples samples; with
// fewer samples the values are still computed but flagged as not meaningful.
constexpr int kMinQuartileSamples = 8;
PclTimingQuartiles compute_quartiles(const std::vector<double>& samples_ms);

// ----------------------------------------------------------- host_memory.cpp
// Currently available physical memory in bytes, or -1 if it cannot be queried.
int64_t host_available_bytes();

// Times `warmup + reps` calls of `fn` (which returns PclStatus) with
// steady_clock; only the last `reps` durations are appended to `samples_ms`.
// Stops at the first non-OK status and returns it.
template <class Fn>
PclStatus time_cpu_runs(int warmup, int reps, std::vector<double>& samples_ms, Fn&& fn) {
    samples_ms.clear();
    samples_ms.reserve(static_cast<std::size_t>(reps > 0 ? reps : 0));
    for (int r = 0; r < warmup + reps; ++r) {
        const auto t0 = Clock::now();
        const PclStatus s = fn();
        const auto t1 = Clock::now();
        if (s != PCL_OK) return s;
        if (r >= warmup) samples_ms.push_back(elapsed_ms(t0, t1));
    }
    return PCL_OK;
}

// Like time_cpu_runs, but calls `setup()` (UNTIMED) before every run - e.g.
// to restore an unsorted input before an in-place sort.
template <class Setup, class Fn>
PclStatus time_cpu_runs_with_setup(int warmup, int reps, std::vector<double>& samples_ms,
                                   Setup&& setup, Fn&& fn) {
    samples_ms.clear();
    samples_ms.reserve(static_cast<std::size_t>(reps > 0 ? reps : 0));
    for (int r = 0; r < warmup + reps; ++r) {
        setup();
        const auto t0 = Clock::now();
        const PclStatus s = fn();
        const auto t1 = Clock::now();
        if (s != PCL_OK) return s;
        if (r >= warmup) samples_ms.push_back(elapsed_ms(t0, t1));
    }
    return PCL_OK;
}

// Per-run GPU timings measured with CUDA events (milliseconds).
struct GpuRunTimes {
    float h2d_ms        = 0.0f;   // host -> device copies
    float kernel_ms     = 0.0f;   // all kernel launches of one execution
    float d2h_ms        = 0.0f;   // device -> host copies
    float end_to_end_ms = 0.0f;   // H2D + kernels + D2H
};

// Statistics of one field of GpuRunTimes over all runs.
PclTimingStats gpu_stats(const std::vector<GpuRunTimes>& runs, float GpuRunTimes::*field);

// ------------------------------------------------------------ validation.cpp
struct ValidationReport {
    bool        valid         = false;
    int64_t     mismatches    = 0;
    double      max_abs_error = 0.0;
    double      max_rel_error = 0.0;
    int64_t     first_bad     = -1;   // index of first element out of tolerance
};

// Element-wise check: |x - ref| <= abs_tol + rel_tol * |ref|.
// NaN / Inf in `x` (but not in `ref`) always counts as a mismatch.
ValidationReport compare_arrays(const float* x, const float* ref,
                                std::size_t count,
                                double rel_tol, double abs_tol);

// Tolerances for float32 matrix multiplication with inner dimension K.
double default_matmul_rel_tol();
double default_matmul_abs_tol(int k);

// Accurate reference sum using Neumaier's compensated summation (an improved
// Kahan algorithm), plus sum(|x_i|), which scales the error bound below.
struct ReferenceSum {
    double sum     = 0.0;
    double sum_abs = 0.0;
};
ReferenceSum compensated_sum(const double* x, std::size_t n);

// Worst-case error bound valid for ANY order of n-term double summation
// (Higham, "Accuracy and Stability of Numerical Algorithms", Ch. 4):
//   |computed - exact| <= gamma_{n-1} * sum|x_i|,  gamma_m = m*u / (1 - m*u),
// with u = 2^-53. Because results are compared with the compensated reference
// (not the exact sum), its own error (2u + n*u^2) * sum|x_i| is added.
// Used as the default reduction tolerance.
double reduction_error_bound(std::size_t n, double sum_abs);

// ------------------------------------------------------------------ helpers
void copy_message(char* dst, std::size_t dst_len, const std::string& src);

}  // namespace pcl
