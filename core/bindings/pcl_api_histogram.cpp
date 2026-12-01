// pcl_api_histogram.cpp - extern "C" entry points for the histogram.
//
// Same conventions as pcl_api.cpp / pcl_api_reduction.cpp: validate foreign
// arguments, dispatch to the algorithm module, time with the shared helpers,
// validate against a reference, and never let an exception cross the C
// boundary.
#include "pcl_api.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "histogram/histogram.h"

using namespace pcl;
using pcl::api::finish;
using pcl::api::is_cuda_mode;
using pcl::api::is_valid_mode;

namespace {

hist::CudaVariant cuda_variant(int32_t mode) {
    return mode == PCL_MODE_CUDA_OPTIMIZED ? hist::CudaVariant::SharedMemory
                                           : hist::CudaVariant::GlobalAtomic;
}

PclStatus check_spec(const PclHistSpec* spec, std::string& error) {
    if (spec == nullptr) { error = "null histogram spec"; return PCL_ERR_INVALID_ARGUMENT; }
    if (spec->min_value > spec->max_value) {
        error = "min_value (" + std::to_string(spec->min_value) + ") > max_value (" +
                std::to_string(spec->max_value) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    const int64_t width = static_cast<int64_t>(spec->max_value) - spec->min_value + 1;
    if (spec->bins < 1 || spec->bins > PCL_HIST_MAX_BINS) {
        error = "bins must be in [1, " + std::to_string(PCL_HIST_MAX_BINS) + "] (got " +
                std::to_string(spec->bins) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (spec->bins > width) {
        error = "bins (" + std::to_string(spec->bins) + ") exceeds the number of values in the range (" +
                std::to_string(width) + "); some bins could never be hit";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (spec->reserved != 0) { error = "spec.reserved must be 0"; return PCL_ERR_INVALID_ARGUMENT; }
    return PCL_OK;
}

PclStatus check_input(const int32_t* x, int64_t n, std::string& error) {
    if (x == nullptr) { error = "null input pointer"; return PCL_ERR_INVALID_ARGUMENT; }
    if (n <= 0 || n > PCL_HIST_MAX_N) {
        error = "n must be in [1, 2^31-1] (got " + std::to_string(n) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

// One untimed or timed CPU execution.
PclStatus run_cpu(int32_t mode, const int32_t* x, int64_t n, const hist::BinParams& p, int threads,
                  uint64_t* hist_out, int64_t* oor, int* threads_used) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        *oor = hist::histogram_sequential(x, n, p, hist_out);
        if (threads_used) *threads_used = 1;
        return PCL_OK;
    }
    return hist::histogram_openmp(x, n, p, threads, hist_out, oor, threads_used);
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_hist_generate(int32_t* out, int64_t n, int32_t distribution,
                                  int32_t min_value, int32_t max_value, uint64_t seed) {
    if (out == nullptr || n < 0) return PCL_ERR_INVALID_ARGUMENT;
    try {
        return fill_distribution(out, static_cast<std::size_t>(n), distribution, min_value, max_value, seed);
    } catch (...) {
        return PCL_ERR_INTERNAL;
    }
}

PCL_API int32_t pcl_hist_compute(int32_t mode, const int32_t* x, int64_t n,
                                 const PclHistSpec* spec, int32_t num_threads,
                                 uint64_t* hist_out, int64_t* out_of_range,
                                 char* message, int32_t message_len) {
    std::string error;
    auto report = [&](PclStatus s) {
        if (message && message_len > 0)
            copy_message(message, static_cast<std::size_t>(message_len), error);
        return static_cast<int32_t>(s);
    };
    try {
        PclStatus s = check_input(x, n, error);
        if (s != PCL_OK) return report(s);
        s = check_spec(spec, error);
        if (s != PCL_OK) return report(s);
        if (hist_out == nullptr) { error = "null histogram output"; return report(PCL_ERR_INVALID_ARGUMENT); }
        if (!is_valid_mode(mode)) {
            error = "unknown mode " + std::to_string(mode);
            return report(PCL_ERR_INVALID_ARGUMENT);
        }
        const hist::BinParams p = hist::make_bin_params(spec->min_value, spec->max_value, spec->bins);
        int64_t oor = 0;
        if (!is_cuda_mode(mode)) {
            s = run_cpu(mode, x, n, p, num_threads, hist_out, &oor, nullptr);
            if (s == PCL_ERR_OPENMP_UNAVAILABLE) error = "library was built without OpenMP";
        } else {
            hist::CudaBenchOutput out;
            s = hist::cuda_benchmark(cuda_variant(mode), x, n, p, 0, 1, hist_out, out, error);
            oor = out.out_of_range;
        }
        if (s == PCL_OK && out_of_range) *out_of_range = oor;
        return report(s);
    } catch (const std::bad_alloc&) {
        error = "host allocation failed";
        return report(PCL_ERR_OUT_OF_MEMORY);
    } catch (const std::exception& e) {
        error = e.what();
        return report(PCL_ERR_INTERNAL);
    }
}

PCL_API int32_t pcl_hist_benchmark(int32_t mode, const int32_t* x, int64_t n,
                                   const PclHistSpec* spec, const PclBenchConfig* cfg,
                                   const uint64_t* reference, uint64_t* hist_out,
                                   PclHistResult* result) {
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    api::init_result(result, mode);
    result->n = n;

    try {
        std::string error;
        if (cfg == nullptr) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null config pointer");
        PclStatus s = check_input(x, n, error);
        if (s != PCL_OK) return finish(result, s, error);
        s = check_spec(spec, error);
        if (s != PCL_OK) return finish(result, s, error);
        result->bins = spec->bins;
        result->min_value = spec->min_value;
        result->max_value = spec->max_value;
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        if (!is_valid_mode(mode))
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "unknown mode " + std::to_string(mode));
        result->warmup_runs = cfg->warmup_runs;

        const hist::BinParams p = hist::make_bin_params(spec->min_value, spec->max_value, spec->bins);
        const std::size_t bins = static_cast<std::size_t>(spec->bins);
        std::vector<uint64_t> own;
        uint64_t* h = hist_out;
        if (h == nullptr) { own.resize(bins); h = own.data(); }   // allocated before timing
        int64_t oor = 0;

        // ------------------------------------------------------------ run
        if (!is_cuda_mode(mode)) {
            std::vector<double> samples;
            int threads_used = 0;
            s = time_cpu_runs(cfg->warmup_runs, cfg->repetitions, samples, [&] {
                return run_cpu(mode, x, n, p, cfg->num_threads, h, &oor, &threads_used);
            });
            if (s != PCL_OK)
                return finish(result, s, "OpenMP is not available in this build; refusing to run serially");
            result->threads_used = threads_used;
            result->compute    = compute_stats(samples);
            result->end_to_end = result->compute;
            result->h2d        = empty_stats();
            result->d2h        = empty_stats();
        } else {
            hist::CudaBenchOutput out;
            s = hist::cuda_benchmark(cuda_variant(mode), x, n, p, cfg->warmup_runs, cfg->repetitions,
                                     h, out, error);
            if (s != PCL_OK) return finish(result, s, error);
            oor = out.out_of_range;
            result->block_size       = out.block_size;
            result->grid_size        = out.grid_size;
            result->kernel_launches  = out.kernel_launches;
            result->shared_mem_bytes = out.shared_bytes;
            result->replicas         = out.replicas;
            result->bin_windows      = out.bin_windows;
            result->setup_ms         = out.setup_ms;
            result->compute    = gpu_stats(out.runs, &GpuRunTimes::kernel_ms);
            result->h2d        = gpu_stats(out.runs, &GpuRunTimes::h2d_ms);
            result->d2h        = gpu_stats(out.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(out.runs, &GpuRunTimes::end_to_end_ms);
        }

        int64_t total = 0, max_bin = 0;
        for (std::size_t b = 0; b < bins; ++b) {
            total += static_cast<int64_t>(h[b]);
            max_bin = std::max<int64_t>(max_bin, static_cast<int64_t>(h[b]));
        }
        result->total_count   = total;
        result->out_of_range  = oor;
        result->max_bin_count = max_bin;
        if (result->compute.median_ms > 0.0)
            result->throughput_melems = static_cast<double>(n) / (result->compute.median_ms * 1e-3) / 1e6;

        // Conservation must hold even without a reference.
        if (total + oor != n) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "counts do not add up: sum(bins)=%lld + out_of_range=%lld != n=%lld",
                          static_cast<long long>(total), static_cast<long long>(oor), static_cast<long long>(n));
            result->validated = 1;
            result->valid = 0;
            return finish(result, PCL_ERR_VALIDATION_FAILED, buf);
        }
        if (!cfg->validate) return finish(result, PCL_OK, "ok");

        // ------------------------------------------------------- validation
        // Sequential histogram (untimed) gives the reference out-of-range
        // count, and the reference bins if the caller did not supply them.
        std::vector<uint64_t> seq(bins);
        const int64_t ref_oor = hist::histogram_sequential(x, n, p, seq.data());
        const uint64_t* ref = reference ? reference : seq.data();

        int32_t mismatched = 0;
        int64_t first_bad = -1;
        for (std::size_t b = 0; b < bins; ++b) {
            if (h[b] != ref[b]) {
                if (first_bad < 0) first_bad = static_cast<int64_t>(b);
                ++mismatched;
            }
        }
        result->validated = 1;
        result->mismatched_bins = mismatched;
        result->valid = (mismatched == 0 && oor == ref_oor) ? 1 : 0;
        if (!result->valid) {
            char buf[200];
            if (mismatched > 0) {
                std::snprintf(buf, sizeof(buf), "%d bin(s) differ from the reference; first: bin %lld got %llu, expected %llu",
                              mismatched, static_cast<long long>(first_bad),
                              static_cast<unsigned long long>(h[first_bad]),
                              static_cast<unsigned long long>(ref[first_bad]));
            } else {
                std::snprintf(buf, sizeof(buf), "out_of_range %lld differs from reference %lld",
                              static_cast<long long>(oor), static_cast<long long>(ref_oor));
            }
            return finish(result, PCL_ERR_VALIDATION_FAILED, buf);
        }
        return finish(result, PCL_OK, "ok (validated: all bins exact)");
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
