// popeval_cuda_basic.cu - Workload 6, mode 2: the S0 CUDA baseline.
//
// The straightforward port of the evaluation, with the S0 choices fixed:
//   * genes as int32 (widened on the host before timing, 4 bytes per gene);
//   * tables as 72-byte AoS records, re-uploaded with the genes in EVERY run;
//   * one candidate per block row: grid = (grid_items, P), each thread walks
//     the items of candidate blockIdx.y with a grid-stride loop and keeps the
//     9 floating sums and 2 counts in registers;
//   * block reduction: shared-memory tree, one aggregate after the other
//     (works for any block size that is a multiple of 32, see
//     block_tree_sum);
//   * deterministic two-stage final reduction: stage 1 writes one partial
//     per (candidate, aggregate, block); stage 2 (one block per candidate)
//     sums each candidate's grid_items partials with the same tree.
// The reduction order is fixed for a given (block, grid), so repeated runs are
// bit-identical; on exact-integer tables every partial sum is an exact
// integer and the result equals the int64 oracle.
//
// This file does not share kernels with mode 3 (popeval_cuda_opt.cu).
#include "popeval_cuda.h"
#include "popeval_cuda_timing.cuh"

#include <cuda_runtime.h>

#include <chrono>

namespace pcl::popeval {
namespace {

constexpr int kFinalBlock = 128;   // stage-2 threads per block

__global__ void s0_items_kernel(const AosItem* __restrict__ tab, const int32_t* __restrict__ genes,
                                long long n, double* __restrict__ partials) {
    extern __shared__ double s[];
    const unsigned tid = threadIdx.x;
    const unsigned B = blockDim.x;
    const long long p = blockIdx.y;
    const unsigned grid = gridDim.x;
    const int32_t* x = genes + p * n;

    double storage = 0.0, wlat = 0.0, moved = 0.0;
    double gb0 = 0.0, gb1 = 0.0, gb2 = 0.0, io0 = 0.0, io1 = 0.0, io2 = 0.0;
    unsigned crit = 0, invalid = 0;
    const long long stride = static_cast<long long>(grid) * B;
    for (long long i = static_cast<long long>(blockIdx.x) * B + tid; i < n; i += stride) {
        const int k = x[i];
        if (static_cast<unsigned>(k) >= 3u) { ++invalid; continue; }
        const AosItem& it = tab[i];
        const double sz = it.size;
        const double l = it.lam;
        storage += it.cost[k];
        wlat += it.wlat[k];
        if (k != it.current) moved += sz;
        gb0 += k == 0 ? sz : 0.0;
        gb1 += k == 1 ? sz : 0.0;
        gb2 += k == 2 ? sz : 0.0;
        io0 += k == 0 ? l : 0.0;
        io1 += k == 1 ? l : 0.0;
        io2 += k == 2 ? l : 0.0;
        crit += it.bad[k];
    }
    const double v[kAgg] = {storage, wlat, moved, gb0, gb1, gb2, io0, io1, io2,
                            static_cast<double>(crit), static_cast<double>(invalid)};
    // Partials layout: [(p * 11 + a) * grid + block].
    double* dst = partials + p * kAgg * grid + blockIdx.x;
#pragma unroll
    for (int a = 0; a < kAgg; ++a) {
        s[tid] = v[a];
        __syncthreads();
        block_tree_sum(s, tid, B);
        if (tid == 0) dst[static_cast<long long>(a) * grid] = s[0];
        __syncthreads();
    }
}

__global__ void s0_final_kernel(const double* __restrict__ partials, int grid,
                                double* __restrict__ out) {
    extern __shared__ double s[];
    const unsigned tid = threadIdx.x;
    const long long p = blockIdx.x;
    for (int a = 0; a < kAgg; ++a) {
        const double* src = partials + (p * kAgg + a) * grid;
        double v = 0.0;
        for (int j = static_cast<int>(tid); j < grid; j += kFinalBlock) v += src[j];
        s[tid] = v;
        __syncthreads();
        block_tree_sum(s, tid, kFinalBlock);
        if (tid == 0) out[p * kAgg + a] = s[0];
        __syncthreads();
    }
}

}  // namespace

PclStatus cuda_basic_run(const PclPopEvalTables& t, const uint8_t* genes,
                         const PclPopEvalSpec& r, int warmup, int reps, double* out,
                         const RunHook& hook, CudaRunOutput& result, std::string& error) {
    PclStatus status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;
    if (r.gene_bytes != 4 || r.tables != 2 || r.cand_tile != 1 || r.layout != 1 ||
        r.block_reduce != 1 || r.final_reduce != 1) {
        error = "mode 2 runs only the resolved S0 configuration";
        return PCL_ERR_INTERNAL;
    }
    const long long n = t.n_items;
    const int P = r.population;
    const int block = r.cuda_block_size;
    const int grid = r.grid_items;
    const std::size_t cells = static_cast<std::size_t>(P) * static_cast<std::size_t>(n);
    const std::size_t table_bytes = static_cast<std::size_t>(n) * sizeof(AosItem);
    const std::size_t gene_bytes = cells * sizeof(int32_t);
    const std::size_t out_bytes = static_cast<std::size_t>(P) * kAgg * sizeof(double);
    const std::size_t part_bytes = static_cast<std::size_t>(grid) * out_bytes;

    cudaFuncAttributes attr{};
    PCL_CUDA_TRY(cudaFuncGetAttributes(&attr, s0_items_kernel));
    if (block > attr.maxThreadsPerBlock) {
        error = "block size " + std::to_string(block) + " exceeds the S0 kernel's limit of " +
                std::to_string(attr.maxThreadsPerBlock) + " threads (" + std::to_string(attr.numRegs) +
                " registers per thread)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    result.regs_per_thread = attr.numRegs;
    result.local_bytes = static_cast<int32_t>(attr.localSizeBytes);

    // ---- setup (untimed): host staging + device allocations ----
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<AosItem> aos(static_cast<std::size_t>(n));
    pack_aos(t, aos.data());
    std::vector<int32_t> wide(cells);
    widen_genes(genes, static_cast<int64_t>(cells), wide.data());
    DeviceBuffer d_tab, d_genes, d_part, d_out;
    PCL_CUDA_TRY(cudaMalloc(&d_tab.ptr, table_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_genes.ptr, gene_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_part.ptr, part_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_out.ptr, out_bytes));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    result.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    result.table_upload_ms = 0.0;   // re-uploaded in every run (part of H2D)
    result.h2d_bytes_per_run = static_cast<int64_t>(gene_bytes + table_bytes);

    const dim3 g1(static_cast<unsigned>(grid), static_cast<unsigned>(P));
    const std::size_t sh1 = static_cast<std::size_t>(block) * sizeof(double);
    const std::size_t sh2 = kFinalBlock * sizeof(double);
    return popeval_timed_runs(
        warmup, reps, result.runs, error, hook,
        [&]() -> cudaError_t {
            cudaError_t e = cudaMemcpy(d_genes.ptr, wide.data(), gene_bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            return cudaMemcpy(d_tab.ptr, aos.data(), table_bytes, cudaMemcpyHostToDevice);
        },
        [&]() -> cudaError_t {
            s0_items_kernel<<<g1, block, sh1>>>(d_tab.as<AosItem>(), d_genes.as<int32_t>(), n,
                                                d_part.as<double>());
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) return e;
            s0_final_kernel<<<P, kFinalBlock, sh2>>>(d_part.as<double>(), grid, d_out.as<double>());
            return cudaGetLastError();
        },
        [&]() -> cudaError_t {
            return cudaMemcpy(out, d_out.ptr, out_bytes, cudaMemcpyDeviceToHost);
        });
}

}  // namespace pcl::popeval
