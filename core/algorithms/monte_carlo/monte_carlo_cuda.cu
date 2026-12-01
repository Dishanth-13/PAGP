// monte_carlo_cuda.cu - GPU Monte Carlo count.
//
// mc_count_kernel: a fixed grid (default SMs x 8 blocks of 256 threads)
// sweeps the sample indices with a grid-stride loop. Each thread
//   1. generates its samples ON THE GPU from (s0, index) with the same
//      integer code as the CPU (mc_sample_inside in monte_carlo.h) - no
//      coordinates are ever transferred;
//   2. counts hits in a private 64-bit register;
//   3. the block reduces the per-thread counts with warp shuffles and one
//      shared-memory round (one value per warp);
//   4. thread 0 adds the block total to the global counter with ONE 64-bit
//      atomicAdd. Global atomics per launch = number of blocks (e.g. 160),
//      independent of n - no contention on the counter.
// Only the 8-byte result is copied back. The count does not depend on the
// launch configuration (grid-stride loop over a pure function of the index).
#include "monte_carlo.h"
#include "common.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>

namespace pcl::mc {
namespace {

__global__ void mc_count_kernel(uint64_t s0, long long n, unsigned long long* __restrict__ total) {
    __shared__ unsigned long long warp_sums[32];   // up to 1024 threads = 32 warps

    unsigned long long local = 0;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        local += mc_sample_inside(s0, static_cast<uint64_t>(i));
    }

    // warp-level tree reduction in registers
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) local += __shfl_down_sync(0xffffffffu, local, offset);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = (blockDim.x + 31) >> 5;
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();
    if (warp == 0) {
        local = (lane < warps) ? warp_sums[lane] : 0ull;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) local += __shfl_down_sync(0xffffffffu, local, offset);
        if (lane == 0 && local != 0) atomicAdd(total, local);   // one atomic per block
    }
}

}  // namespace

PclStatus cuda_benchmark(uint64_t seed, int64_t n, int block_size, int grid_size, int warmup,
                         int reps, CudaBenchOutput& out, std::string& error) {
    PclStatus status = PCL_OK;
    if (n <= 0 || reps < 1 || warmup < 0) {
        error = "invalid argument (n <= 0, reps < 1 or warmup < 0)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (block_size == 0) block_size = kDefaultBlock;
    if (block_size < 32 || block_size > 1024 || block_size % 32 != 0) {
        error = "cuda_block_size must be a multiple of 32 in [32, 1024] (or 0 for the default)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (grid_size < 0) {
        error = "cuda_grid_size must be >= 1 (or 0 for the default)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;

    if (grid_size == 0) {
        int sms = 0;
        PCL_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        grid_size = sms * kDefaultBlocksPerSm;
    }
    // Never launch more blocks than there are samples to cover.
    const long long needed = (n + block_size - 1) / block_size;
    grid_size = static_cast<int>(std::min<long long>(grid_size, std::max<long long>(needed, 1)));
    out.block_size = block_size;
    out.grid_size = grid_size;

    DeviceBuffer d_total;
    const auto t0 = std::chrono::steady_clock::now();
    PCL_CUDA_TRY(cudaMalloc(&d_total.ptr, sizeof(unsigned long long)));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    out.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const uint64_t s0 = mixed_seed(seed);
    unsigned long long* total = d_total.as<unsigned long long>();
    unsigned long long host_total = 0;

    status = cuda_timed_runs(
        warmup, reps, out.runs, error,
        [] { return cudaSuccess; },   // no input: samples are generated on the GPU
        [&]() -> cudaError_t {
            const cudaError_t e = cudaMemsetAsync(total, 0, sizeof(unsigned long long));
            if (e != cudaSuccess) return e;
            mc_count_kernel<<<grid_size, block_size>>>(s0, n, total);
            return cudaGetLastError();
        },
        [&] { return cudaMemcpy(&host_total, total, sizeof(host_total), cudaMemcpyDeviceToHost); });
    if (status != PCL_OK) return status;

    out.inside = static_cast<int64_t>(host_total);
    return PCL_OK;
}

}  // namespace pcl::mc
