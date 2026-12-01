// histogram.h - internal interface of the histogram module.
//
// Input : n int32 values x[i].
// Range : the inclusive integer interval [min_value, max_value] of width
//         W = max_value - min_value + 1 (1 <= W <= 2^32).
// Bins  : B equal-width bins (1 <= B <= min(W, kMaxBins)).
// Rule  : bin(x) = floor((x - min_value) * B / W) computed EXACTLY in integer
//         arithmetic (no floating point), so x = min_value -> bin 0 and
//         x = max_value -> bin B-1 (the upper boundary is inclusive).
//         Bin b therefore holds the integers x with
//             ceil(b*W/B) <= x - min_value <= ceil((b+1)*W/B) - 1.
//         Values outside [min_value, max_value] are NOT put in any bin; they
//         are counted in a separate out_of_range counter, so that
//             sum(hist) + out_of_range == n   always holds.
//
// The same bin function is compiled for host and device, so every execution
// mode must produce bit-identical counts.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "common.h"
#include "pcl_api.h"

#if defined(__CUDACC__)
#define PCL_HD __host__ __device__ __forceinline__
#else
#define PCL_HD inline
#endif

namespace pcl::hist {

constexpr int32_t kMaxBins = 65536;

// Precomputed parameters of the bin rule (plain struct: passed to kernels).
struct BinParams {
    int32_t  min_value;
    uint32_t bins;
    uint64_t width;        // W = max - min + 1, up to 2^32
    uint32_t max_offset;   // W - 1 = max - min
    uint32_t fast32;       // 1 if (W-1)*B < 2^32 -> 32-bit arithmetic is exact
};

inline BinParams make_bin_params(int32_t min_value, int32_t max_value, int32_t bins) {
    BinParams p{};
    p.min_value  = min_value;
    p.bins       = static_cast<uint32_t>(bins);
    p.width      = static_cast<uint64_t>(static_cast<int64_t>(max_value) - min_value) + 1u;
    p.max_offset = static_cast<uint32_t>(p.width - 1u);
    // 32-bit path only if the product cannot overflow AND W itself fits
    // (W = 2^32 with B = 1 would otherwise truncate the divisor to 0).
    p.fast32     = (p.width <= 0xFFFFFFFFull &&
                    static_cast<uint64_t>(p.max_offset) * p.bins <= 0xFFFFFFFFull) ? 1u : 0u;
    return p;
}

// Returns the bin index in [0, bins) or -1 if x is outside the range.
PCL_HD int32_t bin_of(int32_t x, const BinParams& p) {
    // Unsigned offset: exact even for min = INT32_MIN, max = INT32_MAX.
    const uint32_t off = static_cast<uint32_t>(x) - static_cast<uint32_t>(p.min_value);
    if (x < p.min_value || off > p.max_offset) return -1;
    if (p.fast32) {
        // (W-1)*B and W fit in 32 bits, so the 32-bit product and quotient
        // are exact.
        return static_cast<int32_t>((off * p.bins) / static_cast<uint32_t>(p.width));
    }
    return static_cast<int32_t>((static_cast<uint64_t>(off) * p.bins) / p.width);
}

// ------------------------------------------------------ histogram_sequential.cpp
// hist[0..bins) is overwritten; returns the number of out-of-range values.
int64_t histogram_sequential(const int32_t* x, int64_t n, const BinParams& p, uint64_t* hist);

// --------------------------------------------------------- histogram_openmp.cpp
// Thread-private histograms + parallel merge. Never runs serially in disguise:
// returns PCL_ERR_OPENMP_UNAVAILABLE without OpenMP.
PclStatus histogram_openmp(const int32_t* x, int64_t n, const BinParams& p, int requested_threads,
                           uint64_t* hist, int64_t* out_of_range, int* threads_used);

// ----------------------------------------------------------- histogram_cuda.cu
enum class CudaVariant {
    GlobalAtomic,   // one element per thread, atomicAdd on global counters
    SharedMemory    // grid-stride, per-warp sub-histograms in shared memory,
                    // block merge into global; bins > 8192 processed in windows
};

constexpr int kAtomicBlock       = 256;
constexpr int kSharedBlock       = 256;     // 8 warps
constexpr int kSharedBlocksPerSm = 4;
constexpr int kSharedWindowBins  = 8192;    // 32 KiB of uint32 counters per window
constexpr int kMaxReplicas       = kSharedBlock / 32;

struct CudaBenchOutput {
    std::vector<GpuRunTimes> runs;
    double  setup_ms        = 0.0;
    int64_t out_of_range    = 0;
    int     block_size      = 0;
    int     grid_size       = 0;
    int     kernel_launches = 0;   // histogram kernels per execution (memset excluded)
    int     shared_bytes    = 0;   // dynamic shared memory per block
    int     replicas        = 0;   // sub-histograms per block (shared variant)
    int     bin_windows     = 0;   // passes over the input (shared variant)
};

// `hist` receives the counts of the last run (copied back from the device).
PclStatus cuda_benchmark(CudaVariant variant, const int32_t* x, int64_t n, const BinParams& p,
                         int warmup, int reps, uint64_t* hist, CudaBenchOutput& out,
                         std::string& error);

}  // namespace pcl::hist
