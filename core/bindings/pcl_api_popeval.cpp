// pcl_api_popeval.cpp - extern "C" entry points of Workload 6 (population
// fitness evaluation), API v6.
//
// pcl_popeval_compute / pcl_popeval_benchmark first validate everything
// (arguments, limits, spec, exact-validation qualification, backend
// availability, memory) and then run the requested mode. Execution modes
// that are not implemented yet report PCL_ERR_INVALID_ARGUMENT
// "not implemented yet" after the validation.
//
// Benchmark protocol (all modes):
//   * warm-up runs are executed but never recorded;
//   * every MEASURED run's output is compared with the reference (untimed,
//     after the run), so a non-deterministic failure in any run is caught:
//     validated_runs counts the compared runs and first_failed_run is the
//     index of the first measured run that failed (-1 if none);
//   * a failed validation keeps all timings (status VALIDATION_FAILED);
//   * out_agg (optional) receives the output of the last measured run.
#include "pcl_api.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "api_helpers.h"
#include "common.h"
#include "popeval/popeval.h"
#include "popeval/popeval_cuda.h"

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
           ") is not implemented yet";
}

bool mode_implemented(int32_t mode) {
    return mode == PCL_MODE_SEQUENTIAL || mode == PCL_MODE_OPENMP || mode == PCL_MODE_CUDA_BASIC;
}

// warmup + reps runs of a CUDA mode (resolved spec); hook after each measured run.
PclStatus run_cuda(int32_t mode, const PclPopEvalTables& t, const uint8_t* genes,
                   const PclPopEvalSpec& r, int warmup, int reps, double* out,
                   const pe::RunHook& hook, pe::CudaRunOutput& co, std::string& error) {
    if (mode == PCL_MODE_CUDA_BASIC)
        return pe::cuda_basic_run(t, genes, r, warmup, reps, out, hook, co, error);
    error = not_implemented(mode);
    return PCL_ERR_INVALID_ARGUMENT;
}

std::vector<double> run_field(const std::vector<GpuRunTimes>& runs, float GpuRunTimes::*field) {
    std::vector<double> v;
    v.reserve(runs.size());
    for (const auto& r : runs) v.push_back(static_cast<double>(r.*field));
    return v;
}

// Per-run validation of the measured runs of one benchmark.
struct RunValidator {
    const double* ref = nullptr;   // nullptr: validation disabled
    int32_t population = 0;
    int64_t n_items = 0;
    bool    exact = false;
    int32_t validated_runs = 0;
    int32_t first_failed_run = -1;
    double  max_error_ratio = 0.0;
    pe::Comparison first_failure;

    void check(const double* out, int run) {
        if (ref == nullptr) return;
        const pe::Comparison c = pe::compare_aggregates(out, ref, population, n_items, exact);
        ++validated_runs;
        if (c.max_error_ratio > max_error_ratio) max_error_ratio = c.max_error_ratio;
        if (!c.valid && first_failed_run < 0) {
            first_failed_run = run;
            first_failure = c;
        }
    }

    std::string failure_message() const {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "validation failed in measured run %d: %lld mismatching aggregate(s), first "
                      "%s of candidate %d (%s comparison, max error ratio %.3g)",
                      first_failed_run, static_cast<long long>(first_failure.mismatches),
                      pe::aggregate_name(first_failure.first_aggregate),
                      first_failure.first_candidate, exact ? "bit-exact" : "error-bound",
                      max_error_ratio);
        return buf;
    }
};

// Scratch memory of one CPU execution (allocated before timing).
struct CpuWorkspace {
    std::vector<double> omp_rows;   // item-parallel partials: threads * P * 11
};

PclStatus prepare_cpu_workspace(int32_t mode, const PclPopEvalSpec& r, int32_t threads,
                                CpuWorkspace& ws) {
    if (mode == PCL_MODE_OPENMP && r.omp_strategy == 2)
        ws.omp_rows.assign(static_cast<std::size_t>(threads) * static_cast<std::size_t>(r.population) *
                               pe::kAgg, 0.0);
    return PCL_OK;
}

// One execution of a CPU mode.
PclStatus run_cpu(int32_t mode, const PclPopEvalTables& t, const uint8_t* genes,
                  const PclPopEvalSpec& r, int32_t threads, CpuWorkspace& ws, double* out,
                  int32_t* threads_used) {
    if (mode == PCL_MODE_SEQUENTIAL) {
        pe::evaluate_sequential(t, genes, r.population, out);
        *threads_used = 1;
        return PCL_OK;
    }
    return pe::evaluate_openmp(t, genes, r.population, r.omp_strategy, r.omp_schedule, threads,
                               ws.omp_rows.empty() ? nullptr : ws.omp_rows.data(), out, threads_used);
}

void fill_quartiles(PclTimingQuartiles& q, const std::vector<double>& samples) {
    q = compute_quartiles(samples);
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
        if (!mode_implemented(mode))
            return report(message, message_len, PCL_ERR_INVALID_ARGUMENT, not_implemented(mode));
        const int32_t threads = default_threads(num_threads);
        if (!api::is_cuda_mode(mode)) {
            CpuWorkspace ws;
            prepare_cpu_workspace(mode, resolved, threads, ws);
            int32_t used = 0;
            s = run_cpu(mode, *tables, genes, resolved, threads, ws, out_agg, &used);
            return report(message, message_len, s,
                          s == PCL_OK ? "ok" : "OpenMP is not available in this build; refusing to run serially");
        }
        pe::CudaRunOutput co;
        s = run_cuda(mode, *tables, genes, resolved, 0, 1, out_agg, nullptr, co, error);
        return report(message, message_len, s, s == PCL_OK ? "ok" : error);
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
        if (!mode_implemented(mode))
            return finish(result, PCL_ERR_INVALID_ARGUMENT, not_implemented(mode));

        const int32_t P = resolved.population;
        const int64_t n = tables->n_items;
        const std::size_t agg_count = static_cast<std::size_t>(P) * pe::kAgg;
        std::vector<double> own_out;
        double* out = out_agg;
        if (out == nullptr) {
            own_out.assign(agg_count, 0.0);
            out = own_out.data();
        }

        // Reference (untimed): the caller's, or the compensated reference.
        RunValidator v;
        std::vector<double> own_ref;
        if (cfg->validate) {
            if (reference_agg != nullptr) {
                v.ref = reference_agg;
            } else {
                own_ref.assign(agg_count, 0.0);
                pe::reference(*tables, genes, P, own_ref.data());
                v.ref = own_ref.data();
            }
        }
        v.population = P;
        v.n_items = n;
        v.exact = resolved.exact_validation == 1;
        const int32_t threads = default_threads(cfg->num_threads);
        result->block_size = api::is_cuda_mode(mode) ? resolved.cuda_block_size : 0;
        result->grid_size = api::is_cuda_mode(mode) ? resolved.grid_items : 0;

        std::vector<double> compute_ms, e2e_ms;
        if (!api::is_cuda_mode(mode)) {
            CpuWorkspace ws;
            prepare_cpu_workspace(mode, resolved, threads, ws);
            int32_t used = 0;
            compute_ms.reserve(static_cast<std::size_t>(cfg->repetitions));
            for (int r = 0; r < cfg->warmup_runs + cfg->repetitions; ++r) {
                const auto t0 = Clock::now();
                const PclStatus rs = run_cpu(mode, *tables, genes, resolved, threads, ws, out, &used);
                const auto t1 = Clock::now();
                if (rs != PCL_OK)
                    return finish(result, rs, "OpenMP is not available in this build; refusing to run serially");
                if (r < cfg->warmup_runs) continue;
                compute_ms.push_back(elapsed_ms(t0, t1));
                v.check(out, r - cfg->warmup_runs);
            }
            result->threads_used = used;
            result->compute = compute_stats(compute_ms);
            result->end_to_end = result->compute;   // no transfers on the CPU
            result->h2d = empty_stats();
            result->d2h = empty_stats();
            e2e_ms = compute_ms;
        } else {
            pe::CudaRunOutput co;
            const PclStatus cs = run_cuda(mode, *tables, genes, resolved, cfg->warmup_runs,
                                          cfg->repetitions, out, [&](int run) { v.check(out, run); },
                                          co, error);
            result->regs_per_thread = co.regs_per_thread;
            result->local_bytes = co.local_bytes;
            if (cs != PCL_OK) return finish(result, cs, error);
            result->threads_used = 0;
            result->setup_ms = co.setup_ms;
            result->table_upload_ms = co.table_upload_ms;
            result->h2d_bytes_per_run = co.h2d_bytes_per_run;
            result->compute = gpu_stats(co.runs, &GpuRunTimes::kernel_ms);
            result->h2d = gpu_stats(co.runs, &GpuRunTimes::h2d_ms);
            result->d2h = gpu_stats(co.runs, &GpuRunTimes::d2h_ms);
            result->end_to_end = gpu_stats(co.runs, &GpuRunTimes::end_to_end_ms);
            compute_ms = run_field(co.runs, &GpuRunTimes::kernel_ms);
            e2e_ms = run_field(co.runs, &GpuRunTimes::end_to_end_ms);
        }
        fill_quartiles(result->compute_q, compute_ms);
        fill_quartiles(result->end_to_end_q, e2e_ms);
        if (result->compute.median_ms > 0.0)
            result->throughput_mitems = static_cast<double>(P) * static_cast<double>(n) /
                                        (result->compute.median_ms * 1e-3) / 1e6;

        if (!cfg->validate) return finish(result, PCL_OK, "ok (not validated)");
        result->validated = 1;
        result->validated_runs = v.validated_runs;
        result->first_failed_run = v.first_failed_run;
        result->max_error_ratio = v.max_error_ratio;
        result->valid = v.first_failed_run < 0 ? 1 : 0;
        if (!result->valid) return finish(result, PCL_ERR_VALIDATION_FAILED, v.failure_message());
        return finish(result, PCL_OK, std::string("ok (") + (v.exact ? "bit-exact" : "error-bound") +
                                          " validation of " + std::to_string(v.validated_runs) +
                                          " measured runs)");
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
