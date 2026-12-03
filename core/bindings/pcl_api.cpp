// pcl_api.cpp - extern "C" entry points of pcl_core.dll.
//
// Responsibilities of this layer:
//   - validate arguments coming from foreign callers (Python/ctypes);
//   - dispatch to the algorithm modules;
//   - run the timing loop for CPU modes and collect GPU timings;
//   - validate results against a reference;
//   - translate every C++ exception into a status code + message
//     (exceptions must never cross the C boundary).
#include "pcl_api.h"

#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "matrix_multiplication/matrix.h"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace pcl;
using pcl::api::finish;
using pcl::api::is_cuda_mode;

namespace {

matmul::CudaVariant cuda_variant(int32_t mode) {
    return mode == PCL_MODE_CUDA_TILED ? matmul::CudaVariant::Tiled
                                       : matmul::CudaVariant::Global;
}

// Rejects bad shapes and products that overflow size_t / int indexing.
PclStatus check_dims(int32_t m, int32_t n, int32_t k, std::string& error) {
    if (m <= 0 || n <= 0 || k <= 0) {
        error = "dimensions must be positive (got m=" + std::to_string(m) +
                ", n=" + std::to_string(n) + ", k=" + std::to_string(k) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    const long long limit = std::numeric_limits<int32_t>::max();
    if (static_cast<long long>(m) * k > limit || static_cast<long long>(k) * n > limit ||
        static_cast<long long>(m) * n > limit) {
        error = "matrix too large: every matrix must have fewer than 2^31 elements";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

// Runs one execution of a CPU mode. threads_used is set for OpenMP.
PclStatus run_cpu(int32_t mode, const float* a, const float* b, float* c,
                  int m, int n, int k, int threads, int* threads_used) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        matmul::multiply_sequential(a, b, c, m, n, k);
        if (threads_used) *threads_used = 1;
        return PCL_OK;
    }
    return matmul::multiply_openmp(a, b, c, m, n, k, threads, threads_used);
}

void init_result(PclMatmulResult* r, int32_t mode, int32_t m, int32_t n, int32_t k) {
    pcl::api::init_result(r, mode);
    r->m = m;
    r->n = n;
    r->k = k;
}

}  // namespace

// ======================================================================== API
extern "C" {

PCL_API int32_t pcl_api_version(void) { return PCL_API_VERSION; }

PCL_API void pcl_abi_sizes(int32_t* bench_config, int32_t* matmul_result,
                           int32_t* device_info) {
    if (bench_config)  *bench_config  = static_cast<int32_t>(sizeof(PclBenchConfig));
    if (matmul_result) *matmul_result = static_cast<int32_t>(sizeof(PclMatmulResult));
    if (device_info)   *device_info   = static_cast<int32_t>(sizeof(PclDeviceInfo));
}

PCL_API int32_t pcl_struct_size(int32_t struct_id) {
    switch (struct_id) {
        case PCL_STRUCT_BENCH_CONFIG:  return static_cast<int32_t>(sizeof(PclBenchConfig));
        case PCL_STRUCT_MATMUL_RESULT: return static_cast<int32_t>(sizeof(PclMatmulResult));
        case PCL_STRUCT_DEVICE_INFO:   return static_cast<int32_t>(sizeof(PclDeviceInfo));
        case PCL_STRUCT_REDUCE_RESULT: return static_cast<int32_t>(sizeof(PclReduceResult));
        case PCL_STRUCT_TIMING_STATS:  return static_cast<int32_t>(sizeof(PclTimingStats));
        case PCL_STRUCT_HIST_SPEC:     return static_cast<int32_t>(sizeof(PclHistSpec));
        case PCL_STRUCT_HIST_RESULT:   return static_cast<int32_t>(sizeof(PclHistResult));
        case PCL_STRUCT_SORT_RESULT:   return static_cast<int32_t>(sizeof(PclSortResult));
        case PCL_STRUCT_MC_SPEC:       return static_cast<int32_t>(sizeof(PclMcSpec));
        case PCL_STRUCT_MC_RESULT:     return static_cast<int32_t>(sizeof(PclMcResult));
        case PCL_STRUCT_POPEVAL_TABLES:    return static_cast<int32_t>(sizeof(PclPopEvalTables));
        case PCL_STRUCT_POPEVAL_CONSTANTS: return static_cast<int32_t>(sizeof(PclPopEvalConstants));
        case PCL_STRUCT_POPEVAL_GENSPEC:   return static_cast<int32_t>(sizeof(PclPopEvalGenSpec));
        case PCL_STRUCT_POPEVAL_SPEC:      return static_cast<int32_t>(sizeof(PclPopEvalSpec));
        case PCL_STRUCT_POPEVAL_RESULT:    return static_cast<int32_t>(sizeof(PclPopEvalResult));
        case PCL_STRUCT_TIMING_QUARTILES:  return static_cast<int32_t>(sizeof(PclTimingQuartiles));
        case PCL_STRUCT_FIELD_LAYOUT:      return static_cast<int32_t>(sizeof(PclFieldLayout));
        case PCL_STRUCT_BUILD_INFO:        return static_cast<int32_t>(sizeof(PclBuildInfo));
        case PCL_STRUCT_POPEVAL_MEMORY:    return static_cast<int32_t>(sizeof(PclPopEvalMemory));
        default:                       return -1;
    }
}

PCL_API const char* pcl_status_string(int32_t status) {
    switch (status) {
        case PCL_OK:                     return "OK";
        case PCL_ERR_INVALID_ARGUMENT:   return "INVALID_ARGUMENT";
        case PCL_ERR_OUT_OF_MEMORY:      return "OUT_OF_MEMORY";
        case PCL_ERR_OPENMP_UNAVAILABLE: return "OPENMP_UNAVAILABLE";
        case PCL_ERR_CUDA_UNAVAILABLE:   return "CUDA_UNAVAILABLE";
        case PCL_ERR_CUDA_RUNTIME:       return "CUDA_RUNTIME_ERROR";
        case PCL_ERR_VALIDATION_FAILED:  return "VALIDATION_FAILED";
        case PCL_ERR_INTERNAL:           return "INTERNAL_ERROR";
        default:                         return "UNKNOWN_STATUS";
    }
}

PCL_API const char* pcl_mode_string(int32_t mode) {
    switch (mode) {
        case PCL_MODE_SEQUENTIAL:  return "sequential";
        case PCL_MODE_OPENMP:      return "openmp";
        case PCL_MODE_CUDA_GLOBAL: return "cuda_global";
        case PCL_MODE_CUDA_TILED:  return "cuda_tiled";
        default:                   return "unknown";
    }
}

PCL_API int32_t pcl_openmp_version(void) {
#ifdef _OPENMP
    return static_cast<int32_t>(_OPENMP);
#else
    return 0;
#endif
}

PCL_API int32_t pcl_openmp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

PCL_API int32_t pcl_cuda_probe(PclDeviceInfo* out) {
    if (out == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    std::memset(out, 0, sizeof(*out));
    try {
        return matmul::cuda_probe(*out);
    } catch (const std::exception& e) {
        out->available = 0;
        copy_message(out->message, sizeof(out->message), e.what());
        return PCL_ERR_INTERNAL;
    }
}

PCL_API int32_t pcl_fill_uniform(float* out, int64_t count, uint64_t seed) {
    if (out == nullptr || count < 0) return PCL_ERR_INVALID_ARGUMENT;
    fill_uniform(out, static_cast<std::size_t>(count), seed);
    return PCL_OK;
}

PCL_API int32_t pcl_fill_uniform_f64(double* out, int64_t count, uint64_t seed) {
    if (out == nullptr || count < 0) return PCL_ERR_INVALID_ARGUMENT;
    fill_uniform(out, static_cast<std::size_t>(count), seed);
    return PCL_OK;
}

PCL_API int32_t pcl_matmul_compute(int32_t mode,
                                   const float* a, const float* b, float* c,
                                   int32_t m, int32_t n, int32_t k,
                                   int32_t num_threads,
                                   char* message, int32_t message_len) {
    std::string error;
    auto report = [&](PclStatus s) {
        if (message && message_len > 0)
            copy_message(message, static_cast<std::size_t>(message_len), error);
        return static_cast<int32_t>(s);
    };
    try {
        if (!a || !b || !c) { error = "null matrix pointer"; return report(PCL_ERR_INVALID_ARGUMENT); }
        PclStatus s = check_dims(m, n, k, error);
        if (s != PCL_OK) return report(s);

        if (mode == PCL_MODE_SEQUENTIAL || mode == PCL_MODE_OPENMP) {
            s = run_cpu(mode, a, b, c, m, n, k, num_threads, nullptr);
            if (s == PCL_ERR_OPENMP_UNAVAILABLE) error = "library was built without OpenMP";
            return report(s);
        }
        if (is_cuda_mode(mode)) {
            s = matmul::cuda_compute(cuda_variant(mode), a, b, c, m, n, k, error);
            return report(s);
        }
        error = "unknown mode " + std::to_string(mode);
        return report(PCL_ERR_INVALID_ARGUMENT);
    } catch (const std::bad_alloc&) {
        error = "host allocation failed";
        return report(PCL_ERR_OUT_OF_MEMORY);
    } catch (const std::exception& e) {
        error = e.what();
        return report(PCL_ERR_INTERNAL);
    }
}

PCL_API int32_t pcl_matmul_benchmark(int32_t mode,
                                     const float* a, const float* b,
                                     float* c_out,
                                     int32_t m, int32_t n, int32_t k,
                                     const PclBenchConfig* cfg,
                                     const float* reference,
                                     PclMatmulResult* result) {
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    init_result(result, mode, m, n, k);

    try {
        std::string error;
        if (!a || !b || !cfg) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null input pointer");
        PclStatus s = check_dims(m, n, k, error);
        if (s != PCL_OK) return finish(result, s, error);
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        if (mode < PCL_MODE_SEQUENTIAL || mode > PCL_MODE_CUDA_TILED)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "unknown mode " + std::to_string(mode));

        result->warmup_runs = cfg->warmup_runs;
        const std::size_t count_c = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);

        // Output buffer: caller's or our own. Allocated BEFORE timing.
        std::vector<float> own_c;
        float* c = c_out;
        if (c == nullptr) {
            own_c.resize(count_c);
            c = own_c.data();
        }

        // ------------------------------------------------------------ run
        if (!is_cuda_mode(mode)) {
            std::vector<double> samples;
            int threads_used = 0;
            s = time_cpu_runs(cfg->warmup_runs, cfg->repetitions, samples, [&] {
                return run_cpu(mode, a, b, c, m, n, k, cfg->num_threads, &threads_used);
            });
            if (s != PCL_OK)
                return finish(result, s, "OpenMP is not available in this build; refusing to run serially");
            result->threads_used = threads_used;
            result->compute    = compute_stats(samples);
            result->end_to_end = result->compute;   // no transfers on the CPU
            result->h2d        = empty_stats();
            result->d2h        = empty_stats();
        } else {
            matmul::CudaBenchOutput out;
            s = matmul::cuda_benchmark(cuda_variant(mode), a, b, c, m, n, k,
                                       cfg->warmup_runs, cfg->repetitions, out, error);
            if (s != PCL_OK) return finish(result, s, error);

            result->threads_used = 0;
            result->block_x = out.block_x;
            result->block_y = out.block_y;
            result->grid_x  = out.grid_x;
            result->grid_y  = out.grid_y;
            result->setup_ms   = out.setup_ms;
            result->compute    = gpu_stats(out.runs, &GpuRunTimes::kernel_ms);
            result->h2d        = gpu_stats(out.runs, &GpuRunTimes::h2d_ms);
            result->d2h        = gpu_stats(out.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(out.runs, &GpuRunTimes::end_to_end_ms);
        }

        if (result->compute.median_ms > 0.0) {
            const double flops = 2.0 * m * static_cast<double>(n) * k;
            result->gflops = flops / (result->compute.median_ms * 1e-3) / 1e9;
        }

        // ------------------------------------------------------- validation
        std::string msg = "ok";
        if (cfg->validate) {
            const float* ref = reference;
            std::vector<float> own_ref;
            if (ref == nullptr) {   // untimed sequential reference
                own_ref.resize(count_c);
                matmul::multiply_sequential(a, b, own_ref.data(), m, n, k);
                ref = own_ref.data();
            }
            const double rtol = cfg->rel_tol > 0.0 ? cfg->rel_tol : default_matmul_rel_tol();
            const double atol = cfg->abs_tol > 0.0 ? cfg->abs_tol : default_matmul_abs_tol(k);
            const ValidationReport v = compare_arrays(c, ref, count_c, rtol, atol);

            result->validated     = 1;
            result->valid         = v.valid ? 1 : 0;
            result->mismatches    = static_cast<int32_t>(v.mismatches);
            result->max_abs_error = v.max_abs_error;
            result->max_rel_error = v.max_rel_error;
            result->rel_tol_used  = rtol;
            result->abs_tol_used  = atol;

            if (!v.valid) {
                const int64_t i = v.first_bad;
                msg = std::to_string(v.mismatches) + " element(s) outside tolerance; first at (" +
                      std::to_string(i / n) + "," + std::to_string(i % n) + "): got " +
                      std::to_string(c[i]) + ", expected " + std::to_string(ref[i]);
                return finish(result, PCL_ERR_VALIDATION_FAILED, msg);
            }
            msg = "ok (validated)";
        }
        return finish(result, PCL_OK, msg);
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

}  // extern "C"
