// pcl_api_popeval.cpp - extern "C" entry points of Workload 6 (population
// fitness evaluation), API v6.
//
// Phase 1 implements the generators, the reference, derive and the memory
// estimate. pcl_popeval_compute / pcl_popeval_benchmark validate everything
// (arguments, limits, spec, exact-validation qualification, backend
// availability, memory) but no execution mode exists yet: valid calls with a
// non-empty population return PCL_ERR_INVALID_ARGUMENT "not implemented yet".
#include "pcl_api.h"

#include <exception>
#include <new>
#include <string>

#include "api_helpers.h"
#include "common.h"
#include "popeval/popeval.h"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace pcl;
namespace pe = pcl::popeval;
using pcl::api::finish;
using pcl::api::is_cuda_mode;

namespace {

int32_t report(char* message, int32_t message_len, PclStatus s, const std::string& text) {
    if (message && message_len > 0) copy_message(message, static_cast<std::size_t>(message_len), text);
    return static_cast<int32_t>(s);
}

int32_t default_threads(int32_t num_threads) {
    if (num_threads > 0) return num_threads;
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Everything pcl_popeval_compute and pcl_popeval_benchmark check before they
// would run. Fills `resolved` and `mem` (with availability) on success.
PclStatus prepare_run(int32_t mode, const PclPopEvalTables* tables, const uint8_t* genes,
                      const PclPopEvalSpec* spec, int32_t num_threads, PclPopEvalSpec& resolved,
                      PclPopEvalMemory& mem, std::string& error) {
    if (!api::is_valid_mode(mode)) {
        error = "unknown mode " + std::to_string(mode);
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (spec == nullptr) { error = "null spec"; return PCL_ERR_INVALID_ARGUMENT; }
    PclStatus s = pe::validate_tables(tables, error);
    if (s != PCL_OK) return s;
    s = pe::check_population(spec->population, tables->n_items, error);
    if (s != PCL_OK) return s;
    if (spec->population > 0 && genes == nullptr) { error = "null genes pointer"; return PCL_ERR_INVALID_ARGUMENT; }

    // Backend availability is checked before anything else is decided (D7).
    pe::DeviceQuery dev;
    if (is_cuda_mode(mode)) {
        s = pe::query_device(dev, error);
        if (s != PCL_OK) return s;
    } else if (mode == PCL_MODE_OPENMP) {
#ifndef _OPENMP
        error = "library was built without OpenMP";
        return PCL_ERR_OPENMP_UNAVAILABLE;
#endif
    }
    s = pe::resolve_spec(mode, *spec, tables->n_items, dev.multiprocessors, resolved, error);
    if (s != PCL_OK) return s;
    if (resolved.exact_validation == 1) {
        s = pe::check_exact_qualifies(*tables, error);
        if (s != PCL_OK) return s;
    }
    s = pe::estimate_memory(mode, tables->n_items, resolved, default_threads(num_threads),
                            /*include_caller_buffers=*/false, mem, error);
    if (s != PCL_OK) return s;

    // Resource checks never shrink the problem or change the configuration.
    mem.host_available = host_available_bytes();
    mem.host_ok = (mem.host_available >= 0 && mem.host_total <= pe::host_limit(mem.host_available)) ? 1 : 0;
    if (!mem.host_ok) {
        error = "not enough host memory: needs " + std::to_string(mem.host_total) +
                " bytes, limit is 80% of " + std::to_string(mem.host_available) + " available bytes";
        return PCL_ERR_OUT_OF_MEMORY;
    }
    if (is_cuda_mode(mode)) {
        mem.dev_available = dev.free_bytes;
        mem.device_ok = mem.dev_total <= pe::device_limit(dev.free_bytes) ? 1 : 0;
        if (!mem.device_ok) {
            error = "not enough device memory: needs " + std::to_string(mem.dev_total) +
                    " bytes, limit is 90% of " + std::to_string(dev.free_bytes) + " free bytes";
            return PCL_ERR_OUT_OF_MEMORY;
        }
    } else {
        mem.device_ok = 1;
    }
    return PCL_OK;
}

std::string not_implemented(int32_t mode) {
    return "popeval mode " + std::to_string(mode) + " (" + pcl_mode_string(mode) +
           ") is not implemented yet (Workload 6 Phase 1 provides validation only)";
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_popeval_generate_tables(const PclPopEvalGenSpec* spec,
                                            double* cost, double* wlat, uint8_t* bad,
                                            double* size, double* lam, uint8_t* current,
                                            PclPopEvalConstants* constants,
                                            char* message, int32_t message_len) {
    std::string error;
    try {
        if (spec == nullptr || constants == nullptr)
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, "null spec or constants");
        const PclStatus s = pe::generate_tables(*spec, cost, wlat, bad, size, lam, current,
                                                *constants, error);
        return report(message, message_len, s, s == PCL_OK ? "ok" : error);
    } catch (const std::bad_alloc&) {
        return report(message, message_len, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return report(message, message_len, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_generate_population(const PclPopEvalTables* tables,
                                                int32_t population, int32_t kind,
                                                double param, int32_t invalid_per_candidate,
                                                uint64_t seed, uint8_t* genes,
                                                char* message, int32_t message_len) {
    std::string error;
    try {
        if (tables == nullptr)
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, "null tables");
        const PclStatus s = pe::generate_population(tables->n_items, tables->current, population,
                                                    kind, param, invalid_per_candidate, seed,
                                                    genes, error);
        return report(message, message_len, s, s == PCL_OK ? "ok" : error);
    } catch (const std::exception& e) {
        return report(message, message_len, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_reference(const PclPopEvalTables* tables, const uint8_t* genes,
                                      int32_t population, double* out_agg,
                                      char* message, int32_t message_len) {
    std::string error;
    try {
        PclStatus s = pe::validate_tables(tables, error);
        if (s == PCL_OK) s = pe::check_population(population, tables->n_items, error);
        if (s != PCL_OK) return report(message, message_len, s, error);
        if (population > 0 && (genes == nullptr || out_agg == nullptr))
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, "null genes or output pointer");
        pe::reference(*tables, genes, population, out_agg);
        return report(message, message_len, PCL_OK, "ok");
    } catch (const std::exception& e) {
        return report(message, message_len, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_compute(int32_t mode, const PclPopEvalTables* tables,
                                    const uint8_t* genes, const PclPopEvalSpec* spec,
                                    int32_t num_threads, double* out_agg,
                                    char* message, int32_t message_len) {
    std::string error;
    try {
        PclPopEvalSpec resolved{};
        PclPopEvalMemory mem{};
        PclStatus s = prepare_run(mode, tables, genes, spec, num_threads, resolved, mem, error);
        if (s != PCL_OK) return report(message, message_len, s, error);
        if (resolved.population == 0)
            return report(message, message_len, PCL_OK, "empty population: nothing to evaluate");
        if (out_agg == nullptr)
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, "null output pointer");
        return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, not_implemented(mode));
    } catch (const std::bad_alloc&) {
        return report(message, message_len, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return report(message, message_len, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_benchmark(int32_t mode, const PclPopEvalTables* tables,
                                      const uint8_t* genes, const PclPopEvalSpec* spec,
                                      const PclBenchConfig* cfg, const double* reference_agg,
                                      double* out_agg, PclPopEvalResult* result) {
    (void)reference_agg;
    (void)out_agg;
    if (result == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    api::init_result(result, mode);
    result->first_failed_run = -1;
    result->regs_per_thread = -1;
    result->local_bytes = -1;
    try {
        std::string error;
        if (cfg == nullptr) return finish(result, PCL_ERR_INVALID_ARGUMENT, "null bench config");
        if (cfg->repetitions < 1 || cfg->warmup_runs < 0)
            return finish(result, PCL_ERR_INVALID_ARGUMENT, "repetitions must be >= 1 and warmup_runs >= 0");
        if (tables) result->n_items = tables->n_items;
        if (spec) result->population = spec->population;
        result->warmup_runs = cfg->warmup_runs;

        PclPopEvalSpec resolved{};
        PclPopEvalMemory mem{};
        const PclStatus s = prepare_run(mode, tables, genes, spec, cfg->num_threads, resolved, mem, error);
        if (s != PCL_OK) return finish(result, s, error);
        result->resolved = resolved;
        result->host_bytes = mem.host_total;
        result->device_bytes = mem.dev_total;
        result->exact = resolved.exact_validation;
        if (resolved.population == 0)
            return finish(result, PCL_OK, "empty population: nothing to evaluate (no timings)");
        return finish(result, PCL_ERR_INVALID_ARGUMENT, not_implemented(mode));
    } catch (const std::bad_alloc&) {
        return finish(result, PCL_ERR_OUT_OF_MEMORY, "host allocation failed");
    } catch (const std::exception& e) {
        return finish(result, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_derive(const PclPopEvalConstants* constants, const double* agg,
                                   int32_t population, double* F, double* G,
                                   char* message, int32_t message_len) {
    std::string error;
    try {
        PclStatus s = pe::validate_constants(constants, error);
        if (s != PCL_OK) return report(message, message_len, s, error);
        if (population < 0 || population > PCL_POPEVAL_MAX_POPULATION)
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT,
                          "population must be in [0, 65535]");
        if (population > 0 && (agg == nullptr || F == nullptr || G == nullptr))
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, "null aggregate or output pointer");
        pe::derive(*constants, agg, population, F, G);
        return report(message, message_len, PCL_OK, "ok");
    } catch (const std::exception& e) {
        return report(message, message_len, PCL_ERR_INTERNAL, e.what());
    }
}

PCL_API int32_t pcl_popeval_memory_estimate(int32_t mode, int64_t n_items,
                                            const PclPopEvalSpec* spec, int32_t num_threads,
                                            int32_t include_caller_buffers,
                                            PclPopEvalMemory* out) {
    if (out == nullptr || spec == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    *out = PclPopEvalMemory{};
    try {
        std::string error;
        if (!api::is_valid_mode(mode)) return PCL_ERR_INVALID_ARGUMENT;
        if (include_caller_buffers != 0 && include_caller_buffers != 1) return PCL_ERR_INVALID_ARGUMENT;
        PclStatus s = pe::check_n_items(n_items, error);
        if (s == PCL_OK) s = pe::check_population(spec->population, n_items, error);
        if (s != PCL_OK) return s;
        pe::DeviceQuery dev;
        if (is_cuda_mode(mode)) {
            s = pe::query_device(dev, error);
            if (s != PCL_OK) return s;
        }
        PclPopEvalSpec resolved{};
        s = pe::resolve_spec(mode, *spec, n_items, dev.multiprocessors, resolved, error);
        if (s != PCL_OK) return s;
        s = pe::estimate_memory(mode, n_items, resolved, default_threads(num_threads),
                                include_caller_buffers == 1, *out, error);
        if (s != PCL_OK) return s;
        out->host_available = host_available_bytes();
        out->host_ok = (out->host_available >= 0 &&
                        out->host_total <= pe::host_limit(out->host_available)) ? 1 : 0;
        if (is_cuda_mode(mode)) {
            out->dev_available = dev.free_bytes;
            out->device_ok = out->dev_total <= pe::device_limit(dev.free_bytes) ? 1 : 0;
        } else {
            out->dev_available = -1;
            out->device_ok = 1;
        }
        return PCL_OK;
    } catch (const std::exception&) {
        return PCL_ERR_INTERNAL;
    }
}

}  // extern "C"
