// pcl_api_monte_carlo.cpp - extern "C" entry points for Monte Carlo pi.
//
// Same conventions as the other binding files: validate foreign arguments,
// dispatch to the algorithm module, time with the shared helpers, validate,
// and never let an exception cross the C boundary.
#include "pcl_api.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "monte_carlo/monte_carlo.h"

using namespace pcl;
using pcl::api::finish;

namespace {

constexpr double kPi = 3.14159265358979323846;

// Monte Carlo has a single CUDA implementation (mode 2).
bool is_supported_mode(int32_t mode) {
    return mode == PCL_MODE_SEQUENTIAL || mode == PCL_MODE_OPENMP || mode == PCL_MODE_CUDA_BASIC;
}

PclStatus check_spec(const PclMcSpec* spec, std::string& error) {
    if (spec == nullptr) { error = "null Monte Carlo spec"; return PCL_ERR_INVALID_ARGUMENT; }
    if (spec->samples < 1 || spec->samples > PCL_MC_MAX_SAMPLES) {
        error = "samples must be in [1, 2^62] (got " + std::to_string(spec->samples) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (spec->cuda_block_size != 0 &&
        (spec->cuda_block_size < 32 || spec->cuda_block_size > 1024 || spec->cuda_block_size % 32 != 0)) {
        error = "cuda_block_size must be 0 or a multiple of 32 in [32, 1024] (got " +
                std::to_string(spec->cuda_block_size) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (spec->cuda_grid_size < 0) {
        error = "cuda_grid_size must be 0 or >= 1 (got " + std::to_string(spec->cuda_grid_size) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

PclStatus check_mode(int32_t mode, std::string& error) {
    if (is_supported_mode(mode)) return PCL_OK;
    error = (mode == PCL_MODE_CUDA_OPTIMIZED)
                ? "Monte Carlo pi has a single CUDA implementation: use mode 2 (PCL_MODE_CUDA_BASIC)"
                : "unknown mode " + std::to_string(mode);
    return PCL_ERR_INVALID_ARGUMENT;
}

PclStatus run_cpu(int32_t mode, const PclMcSpec& spec, int threads, int64_t* inside, int* threads_used) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        *inside = mc::count_sequential(spec.seed, spec.samples);
        if (threads_used) *threads_used = 1;
        return PCL_OK;
    }
    return mc::count_openmp(spec.seed, spec.samples, threads, inside, threads_used);
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_mc_sample(uint64_t seed, int64_t index, uint32_t* x, uint32_t* y, int32_t* inside) {
    if (index < 0 || index >= PCL_MC_MAX_SAMPLES) return PCL_ERR_INVALID_ARGUMENT;
    const uint64_t s0 = mc::mixed_seed(seed);
    const uint64_t i = static_cast<uint64_t>(index);
    if (x) *x = mc::mc_coord(s0, i, 0);
    if (y) *y = mc::mc_coord(s0, i, 1);
    if (inside) *inside = static_cast<int32_t>(mc::mc_sample_inside(s0, i));
    return PCL_OK;
}

PCL_API int32_t pcl_mc_compute(int32_t mode, const PclMcSpec* spec, int32_t num_threads,
                               int64_t* inside, char* message, int32_t message_len) {
    std::string error;
    auto report = [&](PclStatus s) {
        if (message && message_len > 0)
            copy_message(message, static_cast<std::size_t>(message_len), error);
        return static_cast<int32_t>(s);
    };
    try {
        if (inside == nullptr) { error = "null output pointer"; return report(PCL_ERR_INVALID_ARGUMENT); }
        PclStatus s = check_spec(spec, error);
        if (s != PCL_OK) return report(s);
        s = check_mode(mode, error);
        if (s != PCL_OK) return report(s);
        if (mode != PCL_MODE_CUDA_BASIC) {
            s = run_cpu(mode, *spec, num_threads, inside, nullptr);
            if (s == PCL_ERR_OPENMP_UNAVAILABLE) error = "library was built without OpenMP";
            return report(s);
        }
        mc::CudaBenchOutput out;
        s = mc::cuda_benchmark(spec->seed, spec->samples, spec->cuda_block_size, spec->cuda_grid_size,
                               0, 1, out, error);
        if (s == PCL_OK) *inside = out.inside;
        return report(s);
    } catch (const std::bad_alloc&) {
        error = "host allocation failed";
        return report(PCL_ERR_OUT_OF_MEMORY);
    } catch (const std::exception& e) {
        error = e.what();
        return report(PCL_ERR_INTERNAL);
    }
}

PCL_API int32_t pcl_mc_benchmark(int32_t mode, const PclMcSpec* spec, const PclBenchConfig* cfg,
                                 const int64_t* reference_inside, PclMcResult* result) {
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    api::init_result(result, mode);

    try {
        std::string error;
        if (cfg == nullptr) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null config pointer");
        PclStatus s = check_spec(spec, error);
        if (s != PCL_OK) return finish(result, s, error);
        result->samples = spec->samples;
        result->seed = spec->seed;
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        s = check_mode(mode, error);
        if (s != PCL_OK) return finish(result, s, error);
        result->warmup_runs = cfg->warmup_runs;

        // ------------------------------------------------------------ run
        int64_t inside = 0;
        if (mode != PCL_MODE_CUDA_BASIC) {
            std::vector<double> samples_ms;
            int threads_used = 0;
            s = time_cpu_runs(cfg->warmup_runs, cfg->repetitions, samples_ms, [&] {
                return run_cpu(mode, *spec, cfg->num_threads, &inside, &threads_used);
            });
            if (s != PCL_OK)
                return finish(result, s, "OpenMP is not available in this build; refusing to run serially");
            result->threads_used = threads_used;
            result->compute    = compute_stats(samples_ms);
            result->end_to_end = result->compute;
            result->h2d        = empty_stats();
            result->d2h        = empty_stats();
        } else {
            mc::CudaBenchOutput out;
            s = mc::cuda_benchmark(spec->seed, spec->samples, spec->cuda_block_size, spec->cuda_grid_size,
                                   cfg->warmup_runs, cfg->repetitions, out, error);
            if (s != PCL_OK) return finish(result, s, error);
            inside = out.inside;
            result->block_size = out.block_size;
            result->grid_size  = out.grid_size;
            result->setup_ms   = out.setup_ms;
            result->compute    = gpu_stats(out.runs, &GpuRunTimes::kernel_ms);
            result->h2d        = empty_stats();   // nothing is uploaded
            result->d2h        = gpu_stats(out.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(out.runs, &GpuRunTimes::end_to_end_ms);
        }

        // ---------------------------------------------- estimate + statistics
        const double n = static_cast<double>(spec->samples);
        result->inside = inside;
        result->pi_estimate = 4.0 * static_cast<double>(inside) / n;
        result->abs_error = std::fabs(result->pi_estimate - kPi);
        const double p = kPi / 4.0;
        result->std_error = 4.0 * std::sqrt(p * (1.0 - p) / n);
        if (result->compute.median_ms > 0.0)
            result->throughput_msamples = n / (result->compute.median_ms * 1e-3) / 1e6;

        const bool sane = inside >= 0 && inside <= spec->samples && std::isfinite(result->pi_estimate) &&
                          result->pi_estimate >= 0.0;
        if (!sane) {
            result->validated = 1;
            result->valid = 0;
            return finish(result, PCL_ERR_VALIDATION_FAILED, "count outside [0, samples] or non-finite estimate");
        }
        if (!cfg->validate) return finish(result, PCL_OK, "ok");

        // ------------------------------------------------------- validation
        const int64_t ref = reference_inside ? *reference_inside
                                             : mc::count_sequential(spec->seed, spec->samples);   // untimed
        result->reference_inside = ref;
        result->validated = 1;
        result->valid = (inside == ref) ? 1 : 0;
        if (!result->valid) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "inside count %lld differs from reference %lld",
                          static_cast<long long>(inside), static_cast<long long>(ref));
            return finish(result, PCL_ERR_VALIDATION_FAILED, buf);
        }
        return finish(result, PCL_OK, "ok (validated: count identical to reference)");
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
