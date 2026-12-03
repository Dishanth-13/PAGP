// popeval_cuda.h - Workload 6 CUDA modes (host-side interface).
//
// Mode 2 (popeval_cuda_basic.cu) is the S0 baseline; mode 3
// (popeval_cuda_opt.cu) is the optimized evaluator with the switches of
// PclPopEvalSpec. The two are independent implementations; they share only
// this interface, the device table layouts below and the timing protocol.
//
// Device table layouts (docs/workload6_spec.md, section 5):
//   AoS (layout 1): one 72-byte AosItem per item, packed on the host once
//                   before timing (a 72N-byte host staging buffer).
//   SoA (layout 2): the six caller arrays in their own layout (cost / wlat /
//                   bad as [i*3 + k], size / lam / current as [i]), 68N bytes
//                   in one allocation; uploaded directly, no staging.
//
// Timing protocol of one run (CUDA events on the default stream):
//   [start] H2D genes (+ tables when re-uploaded) [h2d] all kernels incl. the
//   final reduction (and the output reset for FP64 atomics) [kernel]
//   D2H P*11 doubles [stop]
// Resident tables are uploaded once, timed separately (table_upload_ms).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common.h"
#include "popeval.h"

namespace pcl::popeval {

struct AosItem {
    double  cost[3];
    double  wlat[3];
    double  size;
    double  lam;
    uint8_t bad[3];
    uint8_t current;
    uint8_t pad[4];
};
static_assert(sizeof(AosItem) == kAosBytesPerItem, "AoS record must be 72 bytes");

// Packs validated tables into AoS records (host, untimed).
void pack_aos(const PclPopEvalTables& t, AosItem* out);
// Widens uint8 genes to int32 (host, untimed): gene_bytes = 4.
void widen_genes(const uint8_t* genes, int64_t count, int32_t* out);

struct CudaRunOutput {
    std::vector<GpuRunTimes> runs;   // measured runs only
    double  setup_ms = 0.0;          // device allocations + host staging
    double  table_upload_ms = 0.0;   // resident tables (one upload), else 0
    int64_t h2d_bytes_per_run = 0;
    int32_t regs_per_thread = -1;    // cudaFuncAttributes of the main kernel
    int32_t local_bytes = -1;        // per-thread local memory (spills)
};

// Called after each MEASURED run, once its output is on the host
// (argument: index of the measured run). Untimed.
using RunHook = std::function<void(int)>;

// Resolved spec (mode 2 / mode 3 values), validated inputs. `out` receives
// every run's P*11 aggregates.
PclStatus cuda_basic_run(const PclPopEvalTables& t, const uint8_t* genes,
                         const PclPopEvalSpec& r, int warmup, int reps, double* out,
                         const RunHook& hook, CudaRunOutput& result, std::string& error);

PclStatus cuda_opt_run(const PclPopEvalTables& t, const uint8_t* genes,
                       const PclPopEvalSpec& r, int warmup, int reps, double* out,
                       const RunHook& hook, CudaRunOutput& result, std::string& error);

}  // namespace pcl::popeval
