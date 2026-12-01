// reduction.h - internal interface of the sum-reduction module.
//
// Computes S = x[0] + x[1] + ... + x[n-1] for a double array, accumulating in
// double precision in every execution mode.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common.h"
#include "pcl_api.h"

namespace pcl::reduce {

// ---------------------------------------------------- reduction_sequential.cpp
// Plain left-to-right loop: ((x0 + x1) + x2) + ...
double sum_sequential(const double* x, int64_t n);

// ------------------------------------------------------- reduction_openmp.cpp
// `#pragma omp parallel for reduction(+:sum)`. Returns PCL_OK or
// PCL_ERR_OPENMP_UNAVAILABLE (never silently runs serially).
PclStatus sum_openmp(const double* x, int64_t n, int requested_threads,
                     double* sum, int* threads_used);

// --------------------------------------------------------- reduction_cuda.cu
enum class CudaVariant {
    Basic,      // 1 element/thread, interleaved tree in shared memory,
                // repeated launches until one value remains
    Optimized   // grid-stride accumulation in registers + warp shuffles +
                // shared-memory block aggregation, exactly 2 stages
};

constexpr int kBasicBlock     = 256;   // threads per block, basic kernel
constexpr int kOptimizedBlock = 256;   // threads per block, optimized kernel
constexpr int kBlocksPerSm    = 8;     // optimized stage-1 grid = SMs * this

struct CudaBenchOutput {
    std::vector<GpuRunTimes> runs;     // one entry per measured repetition
    double  setup_ms        = 0.0;     // device allocations (one-off)
    double  sum             = 0.0;     // result of the last run (copied back)
    int     block_size      = 0;
    int     grid_size       = 0;       // blocks of the first launch
    int     kernel_launches = 0;       // launches per execution
};

// Allocates device buffers once, runs `warmup` untimed and `reps` timed
// executions (H2D of x, all kernel launches, D2H of the 8-byte result).
PclStatus cuda_benchmark(CudaVariant variant, const double* x, int64_t n,
                         int warmup, int reps, CudaBenchOutput& out, std::string& error);

}  // namespace pcl::reduce
