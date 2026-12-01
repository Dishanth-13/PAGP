// histogram_cuda.cu - GPU histograms with 32-bit counters.
//
// Counter width: the API limits n to < 2^31 elements, so no bin (and no
// out-of-range counter) can exceed 2^31 - 1: uint32 device counters cannot
// overflow. They are widened to uint64 on the host after the copy-back.
// Device layout: counters[0..bins) = bins, counters[bins] = out-of-range.
//
// 1. GLOBAL ATOMIC (mode cuda_basic)
//    hist_global_atomic_kernel: one element per thread; the thread computes the
//    bin and does atomicAdd(&counters[bin], 1) directly in global memory.
//    Every one of the n updates is a global atomic, serialised in the L2 cache
//    when threads hit the same address. Contention therefore depends on the
//    DATA: with few bins or a concentrated distribution, thousands of threads
//    hammer the same few addresses.
//
// 2. SHARED MEMORY (mode cuda_optimized)
//    hist_shared_kernel: a fixed grid (SMs x 4 blocks of 256 threads) walks the
//    input with a grid-stride loop. Each block keeps PRIVATE histograms in
//    shared memory:
//      - R replicas per block (one per warp group): warp w updates replica
//        w % R. With R = 8 (bins <= 1024) every warp has its own sub-histogram,
//        so a hot bin is contended only within one warp instead of the whole
//        block - this matters for skewed/concentrated inputs;
//      - updates are shared-memory atomics (on-chip, far cheaper than global);
//      - after a __syncthreads(), the block sums its replicas bin by bin and
//        adds each NON-ZERO total to global memory with one atomicAdd.
//    Global atomics drop from n to at most grid x bins.
//    Large bin counts: one window holds at most 8192 counters (32 KiB). If
//    bins > 8192 the bins are processed in windows of 8192, one kernel launch
//    (= one pass over the input) per window. This is still the shared-memory
//    algorithm - it is never replaced by the global-atomic kernel.
//    R is chosen as min(8, 8192 / window_bins), so R = 8 for bins <= 1024,
//    4 for 2048, 2 for 4096, 1 above.
#include "histogram.h"
#include "common.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>

namespace pcl::hist {
namespace {

__global__ void hist_global_atomic_kernel(const int32_t* __restrict__ x, long long n,
                                          BinParams p, unsigned int* __restrict__ counters) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t b = bin_of(x[i], p);
    atomicAdd(&counters[b < 0 ? p.bins : static_cast<uint32_t>(b)], 1u);
}

__global__ void hist_shared_kernel(const int32_t* __restrict__ x, long long n, BinParams p,
                                   unsigned int* __restrict__ counters,
                                   int window_start, int window_bins, int replicas, int count_oor) {
    extern __shared__ unsigned int s_counts[];   // replicas * window_bins + 1
    const int total = replicas * window_bins;
    for (int j = threadIdx.x; j <= total; j += blockDim.x) s_counts[j] = 0u;
    __syncthreads();

    unsigned int* mine  = s_counts + ((threadIdx.x >> 5) % replicas) * window_bins;
    unsigned int* s_oor = s_counts + total;

    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int32_t b = bin_of(x[i], p);
        if (b < 0) {
            if (count_oor) atomicAdd(s_oor, 1u);
            continue;
        }
        const unsigned int local = static_cast<unsigned int>(b - window_start);
        if (local < static_cast<unsigned int>(window_bins)) atomicAdd(&mine[local], 1u);
    }
    __syncthreads();

    // Merge: sum the replicas of each bin, one global atomic per non-zero bin.
    for (int j = threadIdx.x; j < window_bins; j += blockDim.x) {
        unsigned int sum = 0u;
        for (int r = 0; r < replicas; ++r) sum += s_counts[r * window_bins + j];
        if (sum) atomicAdd(&counters[window_start + j], sum);
    }
    if (count_oor && threadIdx.x == 0 && *s_oor) atomicAdd(&counters[p.bins], *s_oor);
}

long long ceil_div(long long a, long long b) { return (a + b - 1) / b; }

}  // namespace

PclStatus cuda_benchmark(CudaVariant variant, const int32_t* x, int64_t n, const BinParams& p,
                         int warmup, int reps, uint64_t* hist, CudaBenchOutput& out,
                         std::string& error) {
    PclStatus status = PCL_OK;
    if (x == nullptr || hist == nullptr || n <= 0 || n > 0x7FFFFFFFLL || reps < 1 || warmup < 0 ||
        p.bins < 1 || p.bins > static_cast<uint32_t>(kMaxBins)) {
        error = "invalid argument (null pointer, n outside [1, 2^31-1], bins, reps or warmup)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;

    const std::size_t bytes_in       = static_cast<std::size_t>(n) * sizeof(int32_t);
    const std::size_t counter_count  = static_cast<std::size_t>(p.bins) + 1;   // + out-of-range
    const std::size_t bytes_counters = counter_count * sizeof(unsigned int);

    // ---- launch geometry (host side, before timing) ----
    int grid = 0, block = 0, window_bins = 0, replicas = 0, windows = 0, shared_bytes = 0;
    if (variant == CudaVariant::GlobalAtomic) {
        block = kAtomicBlock;
        grid = static_cast<int>(ceil_div(n, kAtomicBlock));
        windows = 1;
    } else {
        int sms = 0;
        PCL_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        block = kSharedBlock;
        window_bins = static_cast<int>(std::min<uint32_t>(p.bins, kSharedWindowBins));
        replicas = std::max(1, std::min(kMaxReplicas, kSharedWindowBins / window_bins));
        windows = static_cast<int>(ceil_div(p.bins, window_bins));
        shared_bytes = static_cast<int>((static_cast<std::size_t>(replicas) * window_bins + 1) * sizeof(unsigned int));
        int max_shared = 0;
        PCL_CUDA_TRY(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlock, 0));
        if (shared_bytes > max_shared) {
            error = "shared-memory histogram needs " + std::to_string(shared_bytes) +
                    " bytes per block but the device allows " + std::to_string(max_shared);
            return PCL_ERR_INVALID_ARGUMENT;
        }
        grid = static_cast<int>(std::min<long long>(ceil_div(n, kSharedBlock),
                                                    static_cast<long long>(sms) * kSharedBlocksPerSm));
    }
    out.block_size = block;
    out.grid_size = grid;
    out.kernel_launches = windows;
    out.shared_bytes = shared_bytes;
    out.replicas = replicas;
    out.bin_windows = (variant == CudaVariant::SharedMemory) ? windows : 0;

    status = cuda_check_free_memory(bytes_in + bytes_counters, error);
    if (status != PCL_OK) return status;

    // ---- one-off allocations (setup time, not algorithm time) ----
    DeviceBuffer d_x, d_counters;
    const auto t0 = std::chrono::steady_clock::now();
    PCL_CUDA_TRY(cudaMalloc(&d_x.ptr, bytes_in));
    PCL_CUDA_TRY(cudaMalloc(&d_counters.ptr, bytes_counters));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    out.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<unsigned int> host_counters(counter_count, 0u);
    unsigned int* d_c = d_counters.as<unsigned int>();
    const int32_t* d_in = d_x.as<int32_t>();

    status = cuda_timed_runs(
        warmup, reps, out.runs, error,
        [&] { return cudaMemcpy(d_x.ptr, x, bytes_in, cudaMemcpyHostToDevice); },
        [&]() -> cudaError_t {
            // Counters must start at zero on every run (part of the kernel phase).
            cudaError_t e = cudaMemsetAsync(d_c, 0, bytes_counters);
            if (e != cudaSuccess) return e;
            if (variant == CudaVariant::GlobalAtomic) {
                hist_global_atomic_kernel<<<grid, block>>>(d_in, n, p, d_c);
            } else {
                for (int w = 0; w < windows; ++w) {
                    const int start = w * window_bins;
                    const int wb = std::min<int>(window_bins, static_cast<int>(p.bins) - start);
                    hist_shared_kernel<<<grid, block, shared_bytes>>>(d_in, n, p, d_c, start, wb,
                                                                      replicas, w == 0 ? 1 : 0);
                    e = cudaGetLastError();
                    if (e != cudaSuccess) return e;
                }
            }
            return cudaGetLastError();
        },
        // cudaMemcpy on the default stream waits for all kernels to finish.
        [&] { return cudaMemcpy(host_counters.data(), d_c, bytes_counters, cudaMemcpyDeviceToHost); });
    if (status != PCL_OK) return status;

    // Widen the last run's counts (outside the timed region).
    for (uint32_t b = 0; b < p.bins; ++b) hist[b] = host_counters[b];
    out.out_of_range = static_cast<int64_t>(host_counters[p.bins]);
    return PCL_OK;
}

}  // namespace pcl::hist
