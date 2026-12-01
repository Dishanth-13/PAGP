// sorting.h - internal interface of the sorting module.
//
// All modes sort n signed 32-bit integers into ascending order. Every mode
// sorts in place in a caller-provided buffer; scratch memory is allocated
// before timing (CPU: workspace vector, GPU: device buffers = setup time).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common.h"
#include "pcl_api.h"

namespace pcl::sort {

// ------------------------------------------------------- sort_sequential.cpp
void sort_sequential(int32_t* data, int64_t n);   // std::sort (introsort)

// ----------------------------------------------------------- sort_openmp.cpp
// Chunk-and-merge: split into T nearly equal chunks, std::sort each chunk in
// parallel, then merge pairs of runs in ceil(log2 T) rounds. Every pairwise
// merge is itself split into equal output parts with a merge-path (co-rank)
// binary search, so every round keeps all T threads busy - including the last
// round, which merges just two runs.
// `workspace` must hold n elements. Returns PCL_ERR_OPENMP_UNAVAILABLE
// without OpenMP (never sorts serially in disguise).
PclStatus sort_openmp(int32_t* data, int32_t* workspace, int64_t n, int requested_threads,
                      int* threads_used, int* chunks_used, int* merge_rounds);

// --------------------------------------------------------------- sort_cuda.cu
enum class CudaVariant {
    Radix1Bit,   // basic: 32 passes of a 1-bit stable split (flag, scan, scatter)
    Radix4Bit    // optimized: 8 passes of 4-bit digits, per-tile histograms,
                 // block-local stable sort in shared memory, coalesced scatter
};

constexpr int kScanThreads   = 256;
constexpr int kScanItems     = 4;                            // per thread
constexpr int kScanTile      = kScanThreads * kScanItems;    // 1024 elements
constexpr int kRadixThreads  = 256;
constexpr int kRadixItems    = 4;
constexpr int kRadixTile     = kRadixThreads * kRadixItems;  // 1024 keys per tile
constexpr int kRadixBits     = 4;
constexpr int kRadixBuckets  = 1 << kRadixBits;              // 16

struct CudaBenchOutput {
    std::vector<GpuRunTimes> runs;
    double setup_ms        = 0.0;
    int    block_size      = 0;
    int    grid_size       = 0;   // blocks (tiles) per pass
    int    passes          = 0;
    int    bits_per_pass   = 0;
    int    kernel_launches = 0;   // per sort, including scan levels and sign flips
};

// Sorts `data` (n keys, n >= 1) on the GPU: per run H2D, all kernels, D2H.
// `data` receives the sorted keys of the last run; the input is re-uploaded
// from `input` on every run.
PclStatus cuda_benchmark(CudaVariant variant, const int32_t* input, int32_t* data, int64_t n,
                         int warmup, int reps, CudaBenchOutput& out, std::string& error);

}  // namespace pcl::sort
