// pcl_api_reduction.cpp - extern "C" entry points for the sum reduction.
//
// Same conventions as pcl_api.cpp: validate foreign arguments, dispatch to
// the algorithm module, time with the shared helpers, validate against a
// reference, and never let a C++ exception cross the C boundary.
#include "pcl_api.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "reduction/reduction.h"

using namespace pcl;
using pcl::api::finish;
using pcl::api::is_cuda_mode;
using pcl::api::is_valid_mode;

namespace {

reduce::CudaVariant cuda_variant(int32_t mode) {
    return mode == PCL_MODE_CUDA_OPTIMIZED ? reduce::CudaVariant::Optimized
                                           : reduce::CudaVariant::Basic;
}

PclStatus check_input(const double* x, int64_t n, std::string& error) {
    if (x == nullptr) { error = "null input pointer"; return PCL_ERR_INVALID_ARGUMENT; }
    if (n <= 0) {
        error = "array length must be positive (got n=" + std::to_string(n) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

// One execution of a CPU mode.
PclStatus run_cpu(int32_t mode, const double* x, int64_t n, int threads,
                  double* sum, int* threads_used) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        *sum = reduce::sum_sequential(x, n);
        if (threads_used) *threads_used = 1;
        return PCL_OK;
    }
    return reduce::sum_openmp(x, n, threads, sum, threads_used);
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_reduce_reference(const double* x, int64_t n, double* sum, double* sum_abs) {
    std::string error;
    const PclStatus s = check_input(x, n, error);
    if (s != PCL_OK) return s;
    const ReferenceSum r = compensated_sum(x, static_cast<std::size_t>(n));
    if (sum) *sum = r.sum;
    if (sum_abs) *sum_abs = r.sum_abs;
    return PCL_OK;
}

PCL_API int32_t pcl_reduce_compute(int32_t mode, const double* x, int64_t n,
                                   int32_t num_threads, double* sum,
                                   char* message, int32_t message_len) {
    std::string error;
    auto report = [&](PclStatus s) {
        if (message && message_len > 0)
            copy_message(message, static_cast<std::size_t>(message_len), error);
        return static_cast<int32_t>(s);
    };
    try {
        if (sum == nullptr) { error = "null output pointer"; return report(PCL_ERR_INVALID_ARGUMENT); }
        PclStatus s = check_input(x, n, error);
        if (s != PCL_OK) return report(s);
        if (!is_valid_mode(mode)) {
            error = "unknown mode " + std::to_string(mode);
            return report(PCL_ERR_INVALID_ARGUMENT);
        }
        if (!is_cuda_mode(mode)) {
            s = run_cpu(mode, x, n, num_threads, sum, nullptr);
            if (s == PCL_ERR_OPENMP_UNAVAILABLE) error = "library was built without OpenMP";
            return report(s);
        }
        reduce::CudaBenchOutput out;
        s = reduce::cuda_benchmark(cuda_variant(mode), x, n, 0, 1, out, error);
        if (s == PCL_OK) *sum = out.sum;
        return report(s);
    } catch (const std::bad_alloc&) {
        error = "host allocation failed";
        return report(PCL_ERR_OUT_OF_MEMORY);
    } catch (const std::exception& e) {
        error = e.what();
        return report(PCL_ERR_INTERNAL);
    }
}

PCL_API int32_t pcl_reduce_benchmark(int32_t mode, const double* x, int64_t n,
                                     const PclBenchConfig* cfg,
                                     const double* reference,
                                     PclReduceResult* result) {
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    api::init_result(result, mode);
    result->n = n;

    try {
        std::string error;
        if (cfg == nullptr) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null config pointer");
        PclStatus s = check_input(x, n, error);
        if (s != PCL_OK) return finish(result, s, error);
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        if (!is_valid_mode(mode))
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "unknown mode " + std::to_string(mode));
        result->warmup_runs = cfg->warmup_runs;

        // ------------------------------------------------------------ run
        double sum = 0.0;
        if (!is_cuda_mode(mode)) {
            std::vector<double> samples;
            int threads_used = 0;
            s = time_cpu_runs(cfg->warmup_runs, cfg->repetitions, samples, [&] {
                return run_cpu(mode, x, n, cfg->num_threads, &sum, &threads_used);
            });
            if (s != PCL_OK)
                return finish(result, s, "OpenMP is not available in this build; refusing to run serially");
            result->threads_used = threads_used;
            result->compute    = compute_stats(samples);
            result->end_to_end = result->compute;   // no transfers on the CPU
            result->h2d        = empty_stats();
            result->d2h        = empty_stats();
        } else {
            reduce::CudaBenchOutput out;
            s = reduce::cuda_benchmark(cuda_variant(mode), x, n, cfg->warmup_runs,
                                       cfg->repetitions, out, error);
            if (s != PCL_OK) return finish(result, s, error);
            sum = out.sum;
            result->threads_used    = 0;
            result->block_size      = out.block_size;
            result->grid_size       = out.grid_size;
            result->kernel_launches = out.kernel_launches;
            result->setup_ms        = out.setup_ms;
            result->compute    = gpu_stats(out.runs, &GpuRunTimes::kernel_ms);
            result->h2d        = gpu_stats(out.runs, &GpuRunTimes::h2d_ms);
            result->d2h        = gpu_stats(out.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(out.runs, &GpuRunTimes::end_to_end_ms);
        }
        result->sum = sum;
        if (result->compute.median_ms > 0.0) {
            const double bytes = static_cast<double>(n) * sizeof(double);
            result->throughput_gbs = bytes / (result->compute.median_ms * 1e-3) / 1e9;
        }

        // ------------------------------------------------------- validation
        if (!cfg->validate) return finish(result, PCL_OK, "ok");

        // sum|x_i| is always needed for the error bound; the reference sum is
        // computed here only if the caller did not supply one. Untimed.
        const ReferenceSum ref = compensated_sum(x, static_cast<std::size_t>(n));
        const double ref_sum = reference ? *reference : ref.sum;
        const double tol = cfg->abs_tol > 0.0
                               ? cfg->abs_tol
                               : reduction_error_bound(static_cast<std::size_t>(n), ref.sum_abs);
        const double err = std::fabs(sum - ref_sum);

        result->validated     = 1;
        result->reference_sum = ref_sum;
        result->abs_error     = err;
        result->tolerance     = tol;
        result->valid         = (std::isfinite(sum) && err <= tol) ? 1 : 0;
        if (!result->valid) {
            char buf[200];
            std::snprintf(buf, sizeof(buf), "sum %.17g differs from reference %.17g by %.3g (tolerance %.3g)",
                          sum, ref_sum, err, tol);
            return finish(result, PCL_ERR_VALIDATION_FAILED, buf);
        }
        return finish(result, PCL_OK, "ok (validated)");
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
