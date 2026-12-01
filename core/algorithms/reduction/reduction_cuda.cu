// reduction_cuda.cu - GPU sum reductions (double precision).
//
// Two meaningfully different strategies are implemented.
//
// 1. BASIC: "one element per thread, interleaved tree, repeated passes"
//    -------------------------------------------------------------------
//    reduce_basic_kernel: every thread loads ONE element (0 if past the end)
//    into shared memory; the block then performs a binary tree reduction with
//    interleaved addressing:
//        stride = 1, 2, 4, ...:  if (tid % (2*stride) == 0)
//                                    s[tid] += s[tid + stride]
//    with __syncthreads() after every level. Thread 0 writes the block's
//    partial sum. One pass shrinks n values to ceil(n/256) partial sums, so
//    the host launches the kernel repeatedly (ping-ponging between two
//    device buffers) until one value is left: ceil(log_256 n) launches,
//    e.g. 3 launches for n = 10^7.
//    Weaknesses (on purpose - this is the textbook starting point):
//      - the modulo test makes threads of a warp diverge, and active threads
//        are scattered, so most warps stay busy doing nothing;
//      - log2(256) = 8 block-wide barriers per pass;
//      - each thread does only one global load -> a huge grid, and many
//        launches + intermediate global-memory round trips.
//
// 2. OPTIMIZED: "grid-stride accumulation + warp shuffles, two stages"
//    -------------------------------------------------------------------
//    reduce_optimized_kernel:
//      a) A fixed-size grid (SMs * 8 blocks of 256 threads) walks the whole
//         array with a grid-stride loop. Each thread accumulates MANY
//         elements in a register; consecutive threads read consecutive
//         addresses, so loads are coalesced.
//      b) Each warp reduces its 32 register values with __shfl_down_sync
//         (register-to-register exchange, no shared memory, no barriers).
//      c) Warp leaders write one value each into shared memory (8 values),
//         ONE __syncthreads(), and warp 0 reduces those 8 values with
//         shuffles again -> one partial sum per block.
//    Stage 2 launches the same kernel with ONE block over the <= 160 block
//    partial sums. Exactly 2 launches for any n (1 if a single block
//    suffices), only one barrier per block, and the tiny partial-sum array
//    never leaves the GPU.
//
// Both variants copy only the final 8-byte result back to the host, and both
// accumulate in double. Their association order differs from each other and
// from the CPU, so results can differ in the last bits (see validation.cpp).
#include "reduction.h"
#include "common.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>

namespace pcl::reduce {
namespace {

// ------------------------------------------------------------ BASIC kernel
template <int BLOCK>
__global__ void reduce_basic_kernel(const double* __restrict__ in,
                                    double* __restrict__ out, long long n) {
    __shared__ double s[BLOCK];
    const unsigned tid = threadIdx.x;
    const long long i = static_cast<long long>(blockIdx.x) * BLOCK + tid;

    s[tid] = (i < n) ? in[i] : 0.0;   // pad the tail with the identity (0)
    __syncthreads();

    for (unsigned stride = 1; stride < BLOCK; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// -------------------------------------------------------- OPTIMIZED kernel
__device__ __forceinline__ double warp_reduce_sum(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;   // lane 0 holds the warp total
}

template <int BLOCK>
__global__ void reduce_optimized_kernel(const double* __restrict__ in,
                                        double* __restrict__ out, long long n) {
    static_assert(BLOCK % 32 == 0 && BLOCK / 32 <= 32, "BLOCK must be 32..1024, multiple of 32");
    __shared__ double warp_sums[BLOCK / 32];

    // (a) grid-stride accumulation in a register
    double v = 0.0;
    const long long stride = static_cast<long long>(gridDim.x) * BLOCK;
    for (long long i = static_cast<long long>(blockIdx.x) * BLOCK + threadIdx.x; i < n; i += stride) {
        v += in[i];
    }

    // (b) intra-warp tree via shuffles
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);

    // (c) block-level aggregation through shared memory
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < BLOCK / 32) ? warp_sums[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) out[blockIdx.x] = v;
    }
}

long long ceil_div(long long a, long long b) { return (a + b - 1) / b; }

}  // namespace

PclStatus cuda_benchmark(CudaVariant variant, const double* x, int64_t n,
                         int warmup, int reps, CudaBenchOutput& out, std::string& error) {
    PclStatus status = PCL_OK;
    if (x == nullptr || n <= 0 || reps < 1 || warmup < 0) {
        error = "null input, n <= 0, reps < 1 or warmup < 0";
        return PCL_ERR_INVALID_ARGUMENT;
    }

    status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;

    // ---- launch geometry and scratch sizes (host-side, before timing) ----
    const std::size_t bytes_in = static_cast<std::size_t>(n) * sizeof(double);
    std::size_t scratch_a = 0, scratch_b = 0;   // in elements
    int launches = 0, grid0 = 0, block = 0;

    if (variant == CudaVariant::Basic) {
        block = kBasicBlock;
        // Pass p reads buffer X and writes buffer Y; sizes shrink by 256 each pass.
        long long len = n;
        bool to_a = true;
        while (true) {
            const long long blocks = ceil_div(len, kBasicBlock);
            if (blocks > 0x7fffffffLL) { error = "array too large for a 1-D grid"; return PCL_ERR_INVALID_ARGUMENT; }
            if (launches == 0) grid0 = static_cast<int>(blocks);
            std::size_t& dst = to_a ? scratch_a : scratch_b;
            if (static_cast<std::size_t>(blocks) > dst) dst = static_cast<std::size_t>(blocks);
            ++launches;
            if (blocks == 1) break;
            len = blocks;
            to_a = !to_a;
        }
    } else {
        block = kOptimizedBlock;
        int sms = 0;
        PCL_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        const long long max_grid = static_cast<long long>(sms) * kBlocksPerSm;
        const long long blocks = ceil_div(n, kOptimizedBlock);
        grid0 = static_cast<int>(blocks < max_grid ? blocks : max_grid);
        scratch_a = static_cast<std::size_t>(grid0);   // block partial sums
        scratch_b = 1;                                 // final result
        launches = (grid0 == 1) ? 1 : 2;
    }

    status = cuda_check_free_memory(bytes_in + (scratch_a + scratch_b) * sizeof(double), error);
    if (status != PCL_OK) return status;

    // ---- one-off allocations (reported as setup time, not algorithm time) ----
    DeviceBuffer d_in, d_a, d_b;
    const auto t0 = std::chrono::steady_clock::now();
    PCL_CUDA_TRY(cudaMalloc(&d_in.ptr, bytes_in));
    PCL_CUDA_TRY(cudaMalloc(&d_a.ptr, (scratch_a > 0 ? scratch_a : 1) * sizeof(double)));
    PCL_CUDA_TRY(cudaMalloc(&d_b.ptr, (scratch_b > 0 ? scratch_b : 1) * sizeof(double)));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    out.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    out.block_size = block;
    out.grid_size = grid0;
    out.kernel_launches = launches;

    // Where the final value ends up (decided by the launch sequence below).
    const double* d_result = nullptr;

    auto run_kernels = [&]() -> cudaError_t {
        if (variant == CudaVariant::Basic) {
            const double* src = d_in.as<double>();
            long long len = n;
            bool to_a = true;
            while (true) {
                double* dst = to_a ? d_a.as<double>() : d_b.as<double>();
                const long long blocks = ceil_div(len, kBasicBlock);
                reduce_basic_kernel<kBasicBlock><<<static_cast<unsigned>(blocks), kBasicBlock>>>(src, dst, len);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) return e;
                if (blocks == 1) { d_result = dst; break; }
                src = dst;
                len = blocks;
                to_a = !to_a;
            }
        } else {
            if (grid0 == 1) {
                reduce_optimized_kernel<kOptimizedBlock><<<1, kOptimizedBlock>>>(d_in.as<double>(), d_b.as<double>(), n);
            } else {
                reduce_optimized_kernel<kOptimizedBlock><<<grid0, kOptimizedBlock>>>(d_in.as<double>(), d_a.as<double>(), n);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) return e;
                reduce_optimized_kernel<kOptimizedBlock><<<1, kOptimizedBlock>>>(d_a.as<double>(), d_b.as<double>(), grid0);
            }
            d_result = d_b.as<double>();
        }
        return cudaGetLastError();
    };

    double result = 0.0;
    status = cuda_timed_runs(
        warmup, reps, out.runs, error,
        [&] { return cudaMemcpy(d_in.ptr, x, bytes_in, cudaMemcpyHostToDevice); },
        run_kernels,
        [&] { return cudaMemcpy(&result, d_result, sizeof(double), cudaMemcpyDeviceToHost); });
    if (status != PCL_OK) return status;

    out.sum = result;   // copied back from the device in the last timed run
    return PCL_OK;
}

}  // namespace pcl::reduce
