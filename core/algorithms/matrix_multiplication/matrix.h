// matrix.h - internal interface of the matrix multiplication module.
//
// All matrices are dense, row-major float32:
//   A : m x k     B : k x n     C : m x n
//   C[i][j] = sum_{p=0}^{k-1} A[i][p] * B[p][j]
#pragma once

#include <string>
#include <vector>

#include "common.h"
#include "pcl_api.h"

namespace pcl::matmul {

// ------------------------------------------------------- matrix_sequential.cpp
void multiply_sequential(const float* a, const float* b, float* c,
                         int m, int n, int k);

// ---------------------------------------------------------- matrix_openmp.cpp
// Returns PCL_OK or PCL_ERR_OPENMP_UNAVAILABLE (never silently runs serially).
// *threads_used receives the team size actually used by the parallel region.
PclStatus multiply_openmp(const float* a, const float* b, float* c,
                          int m, int n, int k,
                          int requested_threads, int* threads_used);

// ------------------------------------------------------------ matrix_cuda.cu
enum class CudaVariant { Global, Tiled };

constexpr int kCudaBlock = 16;   // block is kCudaBlock x kCudaBlock threads
constexpr int kCudaTile  = 16;   // shared-memory tile edge (== block edge)

using CudaRunTimes = pcl::GpuRunTimes;   // shared definition in common.h

struct CudaBenchOutput {
    std::vector<CudaRunTimes> runs;   // one entry per measured repetition
    double setup_ms = 0.0;            // device allocations (one-off)
    int block_x = 0, block_y = 0, grid_x = 0, grid_y = 0;
};

// Allocates device buffers once, performs `warmup` untimed full runs
// (H2D + kernel + D2H) and then `reps` timed runs. The output of the last run
// is left in `c`. On error returns a non-OK status and fills `error`.
PclStatus cuda_benchmark(CudaVariant variant,
                         const float* a, const float* b, float* c,
                         int m, int n, int k,
                         int warmup, int reps,
                         CudaBenchOutput& out, std::string& error);

// Single untimed execution.
PclStatus cuda_compute(CudaVariant variant,
                       const float* a, const float* b, float* c,
                       int m, int n, int k, std::string& error);

// Fills `info`; `available` is set only after a verification kernel succeeds.
PclStatus cuda_probe(PclDeviceInfo& info);

}  // namespace pcl::matmul
