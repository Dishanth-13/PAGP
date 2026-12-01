// matrix_cuda.cu - GPU implementations of C = A * B (NVIDIA CUDA).
//
// Two kernels are provided:
//
//  1. matmul_global_kernel  ("CUDA global")
//     One thread computes one element C[row][col] by reading a full row of A
//     and a full column of B directly from global memory. Simple, but every
//     element of A and B is re-read from DRAM/L2 many times (n and m times).
//
//  2. matmul_tiled_kernel   ("CUDA tiled")
//     The classic shared-memory tiling algorithm. A block of TxT threads
//     computes a TxT tile of C. It walks along the k dimension in steps of T:
//     each thread loads ONE element of A and ONE of B into shared memory, the
//     block synchronises, and then every thread does T multiply-adds from fast
//     shared memory. Global-memory traffic is reduced by a factor of T.
//     Out-of-range loads (when m, n or k is not a multiple of T) are replaced
//     by 0, which contributes nothing to the dot product, and out-of-range
//     threads simply skip the final store.
//
// In both kernels C[row][col] is accumulated in increasing k order (same as
// the CPU reference). Remaining differences to the CPU come from the GPU
// fusing multiply+add into a single FMA instruction (one rounding instead of
// two), which is why validation uses a small tolerance.
//
// Every CUDA API call, every launch and every synchronisation is checked.
// Device memory and events are owned by RAII wrappers, so they are released on
// every error path.
#include "matrix.h"
#include "common.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <sstream>

namespace pcl::matmul {
namespace {

// ------------------------------------------------------------------ kernels
__global__ void matmul_global_kernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ c,
                                     int m, int n, int k) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;

    const float* a_row = a + static_cast<size_t>(row) * k;
    float acc = 0.0f;
    for (int p = 0; p < k; ++p) {
        acc += a_row[p] * b[static_cast<size_t>(p) * n + col];
    }
    c[static_cast<size_t>(row) * n + col] = acc;
}

template <int T>
__global__ void matmul_tiled_kernel(const float* __restrict__ a,
                                    const float* __restrict__ b,
                                    float* __restrict__ c,
                                    int m, int n, int k) {
    __shared__ float a_tile[T][T];
    __shared__ float b_tile[T][T];

    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int row = blockIdx.y * T + ty;
    const int col = blockIdx.x * T + tx;

    float acc = 0.0f;
    const int num_tiles = (k + T - 1) / T;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * T + tx;   // column of A loaded by this thread
        const int b_row = t * T + ty;   // row of B loaded by this thread

        a_tile[ty][tx] = (row < m && a_col < k)
                             ? a[static_cast<size_t>(row) * k + a_col] : 0.0f;
        b_tile[ty][tx] = (b_row < k && col < n)
                             ? b[static_cast<size_t>(b_row) * n + col] : 0.0f;
        __syncthreads();   // tile fully loaded before anyone reads it

#pragma unroll
        for (int p = 0; p < T; ++p) {
            acc += a_tile[ty][p] * b_tile[p][tx];
        }
        __syncthreads();   // everyone done reading before the next overwrite
    }

    if (row < m && col < n) {
        c[static_cast<size_t>(row) * n + col] = acc;
    }
}

__global__ void probe_kernel(int* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = 2 * i + 1;
}

PclStatus validate_dims(int m, int n, int k, std::string& error) {
    if (m <= 0 || n <= 0 || k <= 0) {
        error = "matrix dimensions must be positive";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    // gridDim.y is limited to 65535 blocks.
    const long long max_rows = 65535LL * kCudaBlock;
    if (m > max_rows) {
        error = "m exceeds the CUDA grid limit (65535 * 16 rows)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

}  // namespace

// ------------------------------------------------------------- benchmarking
PclStatus cuda_benchmark(CudaVariant variant,
                         const float* a, const float* b, float* c,
                         int m, int n, int k,
                         int warmup, int reps,
                         CudaBenchOutput& out, std::string& error) {
    PclStatus status = validate_dims(m, n, k, error);
    if (status != PCL_OK) return status;
    if (!a || !b || !c || reps < 1 || warmup < 0) {
        error = "null pointer, reps < 1 or warmup < 0";
        return PCL_ERR_INVALID_ARGUMENT;
    }

    const size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
    const size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
    const size_t bytes_c = static_cast<size_t>(m) * n * sizeof(float);

    // Device selection + context creation (excluded from all timings), then
    // refuse workloads that cannot fit instead of failing half-way.
    status = cuda_prepare_device(error);
    if (status != PCL_OK) return status;
    status = cuda_check_free_memory(bytes_a + bytes_b + bytes_c, error);
    if (status != PCL_OK) return status;

    // One-off allocation, reported separately as setup time.
    DeviceBuffer d_a, d_b, d_c;
    const auto t_alloc0 = std::chrono::steady_clock::now();
    PCL_CUDA_TRY(cudaMalloc(&d_a.ptr, bytes_a));
    PCL_CUDA_TRY(cudaMalloc(&d_b.ptr, bytes_b));
    PCL_CUDA_TRY(cudaMalloc(&d_c.ptr, bytes_c));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    const auto t_alloc1 = std::chrono::steady_clock::now();
    out.setup_ms = std::chrono::duration<double, std::milli>(t_alloc1 - t_alloc0).count();

    const dim3 block(kCudaBlock, kCudaBlock);
    const dim3 grid((n + kCudaBlock - 1) / kCudaBlock, (m + kCudaBlock - 1) / kCudaBlock);
    static_assert(kCudaBlock == kCudaTile, "tiled kernel assumes block edge == tile edge");
    out.block_x = static_cast<int>(block.x);
    out.block_y = static_cast<int>(block.y);
    out.grid_x  = static_cast<int>(grid.x);
    out.grid_y  = static_cast<int>(grid.y);

    // All work is issued to the default stream, so the events recorded by
    // cuda_timed_runs are ordered with respect to the copies and the kernel.
    return cuda_timed_runs(
        warmup, reps, out.runs, error,
        [&] {
            cudaError_t e = cudaMemcpy(d_a.ptr, a, bytes_a, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            return cudaMemcpy(d_b.ptr, b, bytes_b, cudaMemcpyHostToDevice);
        },
        [&] {
            if (variant == CudaVariant::Global) {
                matmul_global_kernel<<<grid, block>>>(d_a.f(), d_b.f(), d_c.f(), m, n, k);
            } else {
                matmul_tiled_kernel<kCudaTile><<<grid, block>>>(d_a.f(), d_b.f(), d_c.f(), m, n, k);
            }
            return cudaGetLastError();   // launch-configuration errors
        },
        [&] { return cudaMemcpy(c, d_c.ptr, bytes_c, cudaMemcpyDeviceToHost); });
}

PclStatus cuda_compute(CudaVariant variant,
                       const float* a, const float* b, float* c,
                       int m, int n, int k, std::string& error) {
    CudaBenchOutput out;
    return cuda_benchmark(variant, a, b, c, m, n, k, /*warmup=*/0, /*reps=*/1, out, error);
}

// ------------------------------------------------------------------ probing
PclStatus cuda_probe(PclDeviceInfo& info) {
    std::string error;
    PclStatus status = PCL_OK;
    auto fail = [&](PclStatus s) {
        info.available = 0;
        copy_message(info.message, sizeof(info.message), error);
        return s;
    };

    cudaRuntimeGetVersion(&info.runtime_version);
    cudaDriverGetVersion(&info.driver_version);

    int count = 0;
    if (!cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", error, status)) return fail(status);
    info.device_count = count;
    if (count < 1) {
        error = "no CUDA-capable device found";
        return fail(PCL_ERR_CUDA_UNAVAILABLE);
    }

    cudaDeviceProp prop{};
    if (!cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties", error, status)) return fail(status);
    info.device_index          = 0;
    info.cc_major              = prop.major;
    info.cc_minor              = prop.minor;
    info.multiprocessors       = prop.multiProcessorCount;
    info.max_threads_per_block = prop.maxThreadsPerBlock;
    info.shared_mem_per_block  = static_cast<int32_t>(prop.sharedMemPerBlock);
    copy_message(info.name, sizeof(info.name),
                 std::string(prop.name, strnlen(prop.name, sizeof(prop.name))));

    if (!cuda_check(cudaSetDevice(0), "cudaSetDevice", error, status)) return fail(status);
    size_t free_b = 0, total_b = 0;
    if (!cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", error, status)) return fail(status);
    info.free_mem_mb  = free_b / (1024.0 * 1024.0);
    info.total_mem_mb = total_b / (1024.0 * 1024.0);

    // Prove that a kernel really executes on the device.
    constexpr int kCount = 1024;
    DeviceBuffer d;
    if (!cuda_check(cudaMalloc(&d.ptr, kCount * sizeof(int)), "cudaMalloc", error, status)) return fail(status);
    probe_kernel<<<(kCount + 255) / 256, 256>>>(static_cast<int*>(d.ptr), kCount);
    if (!cuda_check(cudaGetLastError(), "probe_kernel launch", error, status)) return fail(status);
    if (!cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize", error, status)) return fail(status);
    int host[kCount];
    if (!cuda_check(cudaMemcpy(host, d.ptr, sizeof(host), cudaMemcpyDeviceToHost), "cudaMemcpy", error, status))
        return fail(status);
    for (int i = 0; i < kCount; ++i) {
        if (host[i] != 2 * i + 1) {
            error = "probe kernel produced wrong results";
            return fail(PCL_ERR_CUDA_RUNTIME);
        }
    }

    info.available = 1;
    copy_message(info.message, sizeof(info.message),
                 "CUDA device verified: test kernel executed correctly");
    return PCL_OK;
}

}  // namespace pcl::matmul
