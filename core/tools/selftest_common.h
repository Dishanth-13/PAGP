// selftest_common.h - shared state and helpers of the pcl_selftest program.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace selftest {

struct Options {
    bool             bench = true;
    std::string      only = "all";   // all | matmul | reduction | histogram | sorting | monte_carlo | popeval
    std::vector<int> bench_sizes = {512, 1024, 2048};             // matmul n
    std::vector<int64_t> reduce_sizes = {1000, 10000, 100000, 1000000, 10000000};
    std::vector<int64_t> hist_sizes = {10000, 100000, 1000000, 10000000};
    std::vector<int>     hist_bins = {256};
    std::vector<int64_t> sort_sizes = {1000, 10000, 100000, 1000000, 10000000};
    std::vector<int64_t> mc_sizes = {100000, 1000000, 10000000, 100000000};
    int              reps = 5;
    int              threads = 0;   // 0 -> OpenMP default (all logical CPUs)
    unsigned long long seed = 20251201ull;

    bool run_matmul() const    { return only == "all" || only == "matmul"; }
    bool run_reduction() const { return only == "all" || only == "reduction"; }
    bool run_histogram() const { return only == "all" || only == "histogram"; }
    bool run_sorting() const   { return only == "all" || only == "sorting"; }
    bool run_monte_carlo() const { return only == "all" || only == "monte_carlo"; }
    bool run_popeval() const   { return only == "all" || only == "popeval"; }
};

inline int& failures() {
    static int count = 0;
    return count;
}

inline const char* yesno(bool b) { return b ? "PASS" : "FAIL"; }

inline void expect(bool cond, const std::string& what) {
    if (!cond) {
        ++failures();
        std::printf("    [FAIL] %s\n", what.c_str());
    }
}

// selftest_reduction.cpp
void run_reduction_correctness(const Options& o, bool cuda_ok);
void run_reduction_benchmarks(const Options& o, bool cuda_ok);

// selftest_histogram.cpp
void run_histogram_correctness(const Options& o, bool cuda_ok);
void run_histogram_benchmarks(const Options& o, bool cuda_ok);

// selftest_sorting.cpp
void run_sorting_correctness(const Options& o, bool cuda_ok);
void run_sorting_benchmarks(const Options& o, bool cuda_ok);

// selftest_monte_carlo.cpp
void run_monte_carlo_correctness(const Options& o, bool cuda_ok);
void run_monte_carlo_benchmarks(const Options& o, bool cuda_ok);

// selftest_popeval.cpp (Workload 6, Phase 1: generators, reference, derive, validation)
void run_popeval_correctness(const Options& o, bool cuda_ok);

}  // namespace selftest
