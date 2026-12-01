// pcl_api_sorting.cpp - extern "C" entry points for sorting.
//
// Same conventions as the other binding files: validate foreign arguments,
// dispatch to the algorithm module, time with the shared helpers, validate,
// and never let an exception cross the C boundary.
#include "pcl_api.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "sorting/sorting.h"

using namespace pcl;
using pcl::api::finish;
using pcl::api::is_cuda_mode;
using pcl::api::is_valid_mode;

namespace {

sort::CudaVariant cuda_variant(int32_t mode) {
    return mode == PCL_MODE_CUDA_OPTIMIZED ? sort::CudaVariant::Radix4Bit : sort::CudaVariant::Radix1Bit;
}

PclStatus check_input(const int32_t* in, int64_t n, std::string& error) {
    if (n < 0 || n > PCL_SORT_MAX_N) {
        error = "n must be in [0, 2^31-1] (got " + std::to_string(n) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (n > 0 && in == nullptr) { error = "null input pointer"; return PCL_ERR_INVALID_ARGUMENT; }
    return PCL_OK;
}

// Order-independent fingerprint of a multiset of int32 values: two sums of
// differently salted 64-bit hashes (mod 2^64). Equal multisets always give
// equal fingerprints; a lost, duplicated or altered element changes them
// with overwhelming probability. Independent of any reference array.
struct Fingerprint {
    uint64_t h1 = 0, h2 = 0;
    bool operator==(const Fingerprint& o) const { return h1 == o.h1 && h2 == o.h2; }
};
Fingerprint fingerprint(const int32_t* x, int64_t n) {
    Fingerprint f;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t v = static_cast<uint32_t>(x[i]);
        f.h1 += splitmix64(v);
        f.h2 += splitmix64(v ^ 0xA5A5A5A5DEADBEEFull);
    }
    return f;
}

// One CPU execution on `work` (already holding the unsorted keys).
PclStatus run_cpu(int32_t mode, int32_t* work, int32_t* workspace, int64_t n, int threads,
                  int* threads_used, int* chunks, int* rounds) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        sort::sort_sequential(work, n);
        if (threads_used) *threads_used = 1;
        return PCL_OK;
    }
    return sort::sort_openmp(work, workspace, n, threads, threads_used, chunks, rounds);
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_sort_generate(int32_t* out, int64_t n, int32_t distribution, uint64_t seed) {
    std::string error;
    if (check_input(out, n, error) != PCL_OK) return PCL_ERR_INVALID_ARGUMENT;
    try {
        return fill_sort_input(out, static_cast<std::size_t>(n), distribution, seed);
    } catch (const std::bad_alloc&) {
        return PCL_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return PCL_ERR_INTERNAL;
    }
}

PCL_API int32_t pcl_sort_compute(int32_t mode, const int32_t* in, int32_t* out, int64_t n,
                                 int32_t num_threads, char* message, int32_t message_len) {
    std::string error;
    auto report = [&](PclStatus s) {
        if (message && message_len > 0)
            copy_message(message, static_cast<std::size_t>(message_len), error);
        return static_cast<int32_t>(s);
    };
    try {
        PclStatus s = check_input(in, n, error);
        if (s != PCL_OK) return report(s);
        if (n > 0 && out == nullptr) { error = "null output pointer"; return report(PCL_ERR_INVALID_ARGUMENT); }
        if (!is_valid_mode(mode)) {
            error = "unknown mode " + std::to_string(mode);
            return report(PCL_ERR_INVALID_ARGUMENT);
        }
        if (n == 0) { error = "empty input: nothing to sort"; return report(PCL_OK); }

        if (!is_cuda_mode(mode)) {
            if (out != in) std::copy(in, in + n, out);
            std::vector<int32_t> workspace(mode == PCL_MODE_OPENMP ? static_cast<std::size_t>(n) : 0);
            s = run_cpu(mode, out, workspace.data(), n, num_threads, nullptr, nullptr, nullptr);
            if (s == PCL_ERR_OPENMP_UNAVAILABLE) error = "library was built without OpenMP";
            return report(s);
        }
        sort::CudaBenchOutput cuda_out;
        // `in` may alias `out`: cuda_benchmark uploads `in` before writing `out`.
        s = sort::cuda_benchmark(cuda_variant(mode), in, out, n, 0, 1, cuda_out, error);
        return report(s);
    } catch (const std::bad_alloc&) {
        error = "host allocation failed";
        return report(PCL_ERR_OUT_OF_MEMORY);
    } catch (const std::exception& e) {
        error = e.what();
        return report(PCL_ERR_INTERNAL);
    }
}

PCL_API int32_t pcl_sort_benchmark(int32_t mode, const int32_t* in, int64_t n,
                                   const PclBenchConfig* cfg, const int32_t* reference,
                                   int32_t* out, PclSortResult* result) {
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    api::init_result(result, mode);
    result->n = n;
    result->first_mismatch = -1;

    try {
        std::string error;
        if (cfg == nullptr) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null config pointer");
        PclStatus s = check_input(in, n, error);
        if (s != PCL_OK) return finish(result, s, error);
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        if (!is_valid_mode(mode))
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "unknown mode " + std::to_string(mode));
        if (out != nullptr && out == in)
            return finish(result, PCL_ERR_INVALID_ARGUMENT,
                          "out must not alias in (every repetition must sort the unsorted input)");
        result->warmup_runs = cfg->warmup_runs;
        if (n == 0) {   // already sorted; nothing is executed or timed
            result->validated = result->valid = 1;
            result->matches_reference = result->is_sorted = result->is_permutation = 1;
            return finish(result, PCL_OK, "empty input: nothing to sort (no timings)");
        }
        const std::size_t count = static_cast<std::size_t>(n);

        // Output/work buffer and OpenMP workspace: allocated BEFORE timing.
        std::vector<int32_t> own;
        int32_t* work = out;
        if (work == nullptr) { own.resize(count); work = own.data(); }

        // ------------------------------------------------------------ run
        if (!is_cuda_mode(mode)) {
            std::vector<int32_t> workspace(mode == PCL_MODE_OPENMP ? count : 0);
            std::vector<double> samples;
            int threads_used = 0, chunks = 0, rounds = 0;
            s = time_cpu_runs_with_setup(
                cfg->warmup_runs, cfg->repetitions, samples,
                [&] { std::copy(in, in + n, work); },   // untimed: restore unsorted input
                [&] { return run_cpu(mode, work, workspace.data(), n, cfg->num_threads,
                                     &threads_used, &chunks, &rounds); });
            if (s != PCL_OK)
                return finish(result, s, "OpenMP is not available in this build; refusing to run serially");
            result->threads_used = threads_used;
            result->chunks = chunks;
            result->merge_rounds = rounds;
            result->compute    = compute_stats(samples);
            result->end_to_end = result->compute;
            result->h2d        = empty_stats();
            result->d2h        = empty_stats();
        } else {
            sort::CudaBenchOutput cuda_out;
            s = sort::cuda_benchmark(cuda_variant(mode), in, work, n, cfg->warmup_runs, cfg->repetitions,
                                     cuda_out, error);
            if (s != PCL_OK) return finish(result, s, error);
            result->block_size      = cuda_out.block_size;
            result->grid_size       = cuda_out.grid_size;
            result->passes          = cuda_out.passes;
            result->bits_per_pass   = cuda_out.bits_per_pass;
            result->kernel_launches = cuda_out.kernel_launches;
            result->setup_ms        = cuda_out.setup_ms;
            result->compute    = gpu_stats(cuda_out.runs, &GpuRunTimes::kernel_ms);
            result->h2d        = gpu_stats(cuda_out.runs, &GpuRunTimes::h2d_ms);
            result->d2h        = gpu_stats(cuda_out.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(cuda_out.runs, &GpuRunTimes::end_to_end_ms);
        }
        if (result->compute.median_ms > 0.0)
            result->throughput_melems = static_cast<double>(n) / (result->compute.median_ms * 1e-3) / 1e6;

        if (!cfg->validate) return finish(result, PCL_OK, "ok");

        // ------------------------------------------------------- validation
        std::vector<int32_t> own_ref;
        const int32_t* ref = reference;
        if (ref == nullptr) {   // untimed std::sort reference
            own_ref.assign(in, in + n);
            std::sort(own_ref.begin(), own_ref.end());
            ref = own_ref.data();
        }
        int64_t mismatches = 0, first = -1;
        for (int64_t i = 0; i < n; ++i) {
            if (work[i] != ref[i]) {
                if (first < 0) first = i;
                ++mismatches;
            }
        }
        const bool sorted = std::is_sorted(work, work + n);
        const bool perm = fingerprint(work, n) == fingerprint(in, n);

        result->validated = 1;
        result->mismatches = mismatches;
        result->first_mismatch = first;
        result->matches_reference = mismatches == 0 ? 1 : 0;
        result->is_sorted = sorted ? 1 : 0;
        result->is_permutation = perm ? 1 : 0;
        result->valid = (mismatches == 0 && sorted && perm) ? 1 : 0;
        if (!result->valid) {
            char buf[220];
            if (mismatches > 0)
                std::snprintf(buf, sizeof(buf),
                              "%lld element(s) differ from the reference; first at %lld: got %d, expected %d "
                              "(sorted=%d, permutation=%d)",
                              static_cast<long long>(mismatches), static_cast<long long>(first),
                              work[first], ref[first], sorted ? 1 : 0, perm ? 1 : 0);
            else
                std::snprintf(buf, sizeof(buf), "matches reference but sorted=%d, permutation=%d",
                              sorted ? 1 : 0, perm ? 1 : 0);
            return finish(result, PCL_ERR_VALIDATION_FAILED, buf);
        }
        return finish(result, PCL_OK, "ok (validated: identical to reference, sorted, permutation of input)");
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
