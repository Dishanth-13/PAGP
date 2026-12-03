// popeval_cuda_opt.cu - Workload 6, mode 3: optimized CUDA evaluation.
//
// Every switch of PclPopEvalSpec is a real code path:
//   tables       1 resident: uploaded once (table_upload_ms), H2D = genes only
//                2 re-upload: tables copied with the genes in every run
//   gene_bytes   1 uint8 genes, uploaded as given
//                4 int32 genes, widened on the host before timing
//   layout       1 AoS: 72-byte records (one record per item)
//                2 SoA: the six caller arrays, 68N bytes, no host staging
//   cand_tile T  each thread evaluates T candidates per item it visits: the
//                item's table data is loaded once and reused from registers
//                for T genes (grid = (grid_items, ceil(P/T))). T = 1 loads
//                only the tier actually selected; T > 1 loads all three tiers
//                once and selects per candidate.
//   block_reduce 1 shared-memory tree per aggregate (any multiple of 32)
//                2 warp shuffles, then one value per warp in shared memory,
//                summed over the warps in a fixed order
//   final_reduce 1 deterministic two-stage (stage 2: one block per candidate)
//                2 FP64 atomicAdd into the zeroed output (experimental:
//                order-dependent rounding on realistic tables; exact on
//                exact-integer tables since every partial sum is an integer)
// Larger T is not assumed to be faster: T accumulators (9 doubles + 2 counts
// each) live in registers, and registers / local memory (spills) of the
// instantiated kernel are reported from cudaFuncGetAttributes.
//
// With the S0 switches (T 1, AoS, int32, tree, two-stage, re-upload) the
// arithmetic and reduction order equal mode 2's, so results are bit-identical
// to the baseline. The kernels are this file's own (no code shared with
// popeval_cuda_basic.cu except the tree helper and the timing protocol).
#include "popeval_cuda.h"
#include "popeval_cuda_timing.cuh"

#include <cuda_runtime.h>

#include <chrono>

namespace pcl::popeval {
namespace {

constexpr int kFinalBlock = 128;   // stage-2 threads per block

struct DevTables {
    const AosItem* aos;            // layout 1
    const double*  cost;           // layout 2: [i*3 + k]
    const double*  wlat;
    const double*  size;
    const double*  lam;
    const uint8_t* bad;            // [i*3 + k]
    const uint8_t* current;
};

__device__ __forceinline__ double warp_sum(double v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

template <int T>
struct Acc {
    double s[T][9];
    unsigned crit[T];
    unsigned invalid[T];
};

template <int T>
__device__ __forceinline__ double acc_value(const Acc<T>& a, int t, int k) {
    return k < 9 ? a.s[t][k] : (k == 9 ? static_cast<double>(a.crit[t]) : static_cast<double>(a.invalid[t]));
}

template <int T>
__device__ __forceinline__ void add_item(Acc<T>& a, int t, int k, double c, double w, double sz,
                                         double l, unsigned b, unsigned cur) {
    a.s[t][0] += c;
    a.s[t][1] += w;
    if (static_cast<unsigned>(k) != cur) a.s[t][2] += sz;
    a.s[t][3] += k == 0 ? sz : 0.0;
    a.s[t][4] += k == 1 ? sz : 0.0;
    a.s[t][5] += k == 2 ? sz : 0.0;
    a.s[t][6] += k == 0 ? l : 0.0;
    a.s[t][7] += k == 1 ? l : 0.0;
    a.s[t][8] += k == 2 ? l : 0.0;
    a.crit[t] += b;
}

template <class X>
__device__ __forceinline__ X pick3(int k, X v0, X v1, X v2) {
    return k == 0 ? v0 : (k == 1 ? v1 : v2);
}

// Stage 1. Grid (grid_items, ceil(P/T)); block row y handles candidates
// [y*T, y*T + T) restricted to < P.
template <int T, bool SOA, class G, bool SHUFFLE>
__global__ void opt_items_kernel(DevTables tab, const void* genes_v, long long n, int P,
                                 double* __restrict__ partials, double* __restrict__ out, int atomic) {
    extern __shared__ double sh[];
    const G* __restrict__ genes = static_cast<const G*>(genes_v);
    const unsigned tid = threadIdx.x;
    const unsigned B = blockDim.x;
    const unsigned grid = gridDim.x;
    const int p0 = static_cast<int>(blockIdx.y) * T;
    const int nc = min(T, P - p0);            // real candidates of this tile (block-uniform)

    Acc<T> a;
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int k = 0; k < 9; ++k) a.s[t][k] = 0.0;
        a.crit[t] = 0;
        a.invalid[t] = 0;
    }

    const long long stride = static_cast<long long>(grid) * B;
    for (long long i = static_cast<long long>(blockIdx.x) * B + tid; i < n; i += stride) {
        if constexpr (T == 1) {
            const int k = static_cast<int>(genes[static_cast<long long>(p0) * n + i]);
            if (static_cast<unsigned>(k) >= 3u) { ++a.invalid[0]; continue; }
            if constexpr (SOA) {
                add_item(a, 0, k, tab.cost[i * 3 + k], tab.wlat[i * 3 + k], tab.size[i], tab.lam[i],
                         tab.bad[i * 3 + k], tab.current[i]);
            } else {
                const AosItem& it = tab.aos[i];
                add_item(a, 0, k, it.cost[k], it.wlat[k], it.size, it.lam, it.bad[k], it.current);
            }
        } else {
            // Load the whole item once; reuse it for the T candidates.
            double c0, c1, c2, w0, w1, w2, sz, l;
            unsigned b0, b1, b2, cur;
            if constexpr (SOA) {
                c0 = tab.cost[i * 3]; c1 = tab.cost[i * 3 + 1]; c2 = tab.cost[i * 3 + 2];
                w0 = tab.wlat[i * 3]; w1 = tab.wlat[i * 3 + 1]; w2 = tab.wlat[i * 3 + 2];
                b0 = tab.bad[i * 3]; b1 = tab.bad[i * 3 + 1]; b2 = tab.bad[i * 3 + 2];
                sz = tab.size[i]; l = tab.lam[i]; cur = tab.current[i];
            } else {
                const AosItem& it = tab.aos[i];
                c0 = it.cost[0]; c1 = it.cost[1]; c2 = it.cost[2];
                w0 = it.wlat[0]; w1 = it.wlat[1]; w2 = it.wlat[2];
                b0 = it.bad[0]; b1 = it.bad[1]; b2 = it.bad[2];
                sz = it.size; l = it.lam; cur = it.current;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t < nc) {
                    const int k = static_cast<int>(genes[static_cast<long long>(p0 + t) * n + i]);
                    if (static_cast<unsigned>(k) >= 3u) {
                        ++a.invalid[t];
                    } else {
                        add_item(a, t, k, pick3(k, c0, c1, c2), pick3(k, w0, w1, w2), sz, l,
                                 pick3(k, b0, b1, b2), cur);
                    }
                }
            }
        }
    }

    // Block reduction of the T*11 values, then emit (partial or atomic).
    auto emit = [&](int t, int k, double v) {
        const long long p = p0 + t;
        if (atomic) atomicAdd(out + p * kAgg + k, v);
        else partials[(p * kAgg + k) * grid + blockIdx.x] = v;   // [(p*11 + a) * grid + block]
    };
    if constexpr (!SHUFFLE) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < nc) {                            // block-uniform: safe around barriers
#pragma unroll
                for (int k = 0; k < kAgg; ++k) {
                    sh[tid] = acc_value(a, t, k);
                    __syncthreads();
                    block_tree_sum(sh, tid, B);
                    if (tid == 0) emit(t, k, sh[0]);
                    __syncthreads();
                }
            }
        }
    } else {
        constexpr int V = T * kAgg;
        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5;
        const unsigned warps = B >> 5;
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int k = 0; k < kAgg; ++k) {
                const double v = warp_sum(acc_value(a, t, k));
                if (lane == 0) sh[warp * V + t * kAgg + k] = v;
            }
        }
        __syncthreads();
        for (int j = static_cast<int>(tid); j < V; j += static_cast<int>(B)) {
            const int t = j / kAgg;
            if (t >= nc) continue;
            double s = 0.0;
            for (unsigned w = 0; w < warps; ++w) s += sh[w * V + j];
            emit(t, j % kAgg, s);
        }
    }
}

// Stage 2 of the two-stage reduction: one block per candidate.
__global__ void opt_final_kernel(const double* __restrict__ partials, int grid, double* __restrict__ out) {
    extern __shared__ double sh[];
    const unsigned tid = threadIdx.x;
    const long long p = blockIdx.x;
    for (int k = 0; k < kAgg; ++k) {
        const double* src = partials + (p * kAgg + k) * grid;
        double v = 0.0;
        for (int j = static_cast<int>(tid); j < grid; j += kFinalBlock) v += src[j];
        sh[tid] = v;
        __syncthreads();
        block_tree_sum(sh, tid, kFinalBlock);
        if (tid == 0) out[p * kAgg + k] = sh[0];
        __syncthreads();
    }
}

using ItemsKernel = void (*)(DevTables, const void*, long long, int, double*, double*, int);

template <int T, bool SOA, class G>
ItemsKernel pick_reduce(bool shuffle) {
    return shuffle ? &opt_items_kernel<T, SOA, G, true> : &opt_items_kernel<T, SOA, G, false>;
}

template <int T>
ItemsKernel pick_layout_gene(bool soa, bool wide, bool shuffle) {
    if (soa) return wide ? pick_reduce<T, true, int32_t>(shuffle) : pick_reduce<T, true, uint8_t>(shuffle);
    return wide ? pick_reduce<T, false, int32_t>(shuffle) : pick_reduce<T, false, uint8_t>(shuffle);
}

ItemsKernel pick_kernel(const PclPopEvalSpec& r) {
    const bool soa = r.layout == 2, wide = r.gene_bytes == 4, shuffle = r.block_reduce == 2;
    switch (r.cand_tile) {
        case 1: return pick_layout_gene<1>(soa, wide, shuffle);
        case 2: return pick_layout_gene<2>(soa, wide, shuffle);
        case 4: return pick_layout_gene<4>(soa, wide, shuffle);
        case 8: return pick_layout_gene<8>(soa, wide, shuffle);
        default: return nullptr;
    }
}

}  // namespace

PclStatus cuda_opt_run(const PclPopEvalTables& t, const uint8_t* genes, const PclPopEvalSpec& r,
                       int warmup, int reps, double* out, const RunHook& hook,
                       CudaRunOutput& result, std::string& error) {
    PclStatus status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;
    const ItemsKernel kernel = pick_kernel(r);
    if (kernel == nullptr) { error = "unresolved cand_tile"; return PCL_ERR_INTERNAL; }

    const long long n = t.n_items;
    const int P = r.population;
    const int T = r.cand_tile;
    const int tiles = (P + T - 1) / T;
    const int block = r.cuda_block_size;
    const int grid = r.grid_items;
    const bool soa = r.layout == 2;
    const bool wide = r.gene_bytes == 4;
    const bool resident = r.tables == 1;
    const bool atomic = r.final_reduce == 2;
    const std::size_t nz = static_cast<std::size_t>(n);
    const std::size_t cells = static_cast<std::size_t>(P) * nz;
    const std::size_t table_bytes = nz * (soa ? kTableBytesPerItem : kAosBytesPerItem);
    const std::size_t gene_bytes = cells * (wide ? sizeof(int32_t) : sizeof(uint8_t));
    const std::size_t out_bytes = static_cast<std::size_t>(P) * kAgg * sizeof(double);
    const std::size_t part_bytes = atomic ? 0
        : static_cast<std::size_t>(grid) * static_cast<std::size_t>(tiles) * T * kAgg * sizeof(double);

    cudaFuncAttributes attr{};
    PCL_CUDA_TRY(cudaFuncGetAttributes(&attr, kernel));
    if (block > attr.maxThreadsPerBlock) {
        error = "block size " + std::to_string(block) + " exceeds this configuration's limit of " +
                std::to_string(attr.maxThreadsPerBlock) + " threads per block (kernel uses " +
                std::to_string(attr.numRegs) + " registers per thread)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    result.regs_per_thread = attr.numRegs;
    result.local_bytes = static_cast<int32_t>(attr.localSizeBytes);
    const std::size_t shared = r.block_reduce == 2
        ? static_cast<std::size_t>(block / 32) * T * kAgg * sizeof(double)
        : static_cast<std::size_t>(block) * sizeof(double);

    // ---- setup (untimed): host staging + device allocations ----
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<AosItem> aos;
    if (!soa) {
        aos.resize(nz);
        pack_aos(t, aos.data());
    }
    std::vector<int32_t> widened;
    if (wide) {
        widened.resize(cells);
        widen_genes(genes, static_cast<int64_t>(cells), widened.data());
    }
    const void* host_genes = wide ? static_cast<const void*>(widened.data()) : static_cast<const void*>(genes);
    DeviceBuffer d_tab, d_genes, d_part, d_out;
    PCL_CUDA_TRY(cudaMalloc(&d_tab.ptr, table_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_genes.ptr, gene_bytes));
    if (!atomic) PCL_CUDA_TRY(cudaMalloc(&d_part.ptr, part_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_out.ptr, out_bytes));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    result.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // SoA: one allocation, doubles first (8-byte aligned), then the bytes.
    DevTables dt{};
    char* base = static_cast<char*>(d_tab.ptr);
    if (soa) {
        dt.cost = reinterpret_cast<const double*>(base);
        dt.wlat = reinterpret_cast<const double*>(base + 24 * nz);
        dt.size = reinterpret_cast<const double*>(base + 48 * nz);
        dt.lam = reinterpret_cast<const double*>(base + 56 * nz);
        dt.bad = reinterpret_cast<const uint8_t*>(base + 64 * nz);
        dt.current = reinterpret_cast<const uint8_t*>(base + 67 * nz);
    } else {
        dt.aos = d_tab.as<AosItem>();
    }
    auto upload_tables = [&]() -> cudaError_t {
        if (!soa) return cudaMemcpy(base, aos.data(), table_bytes, cudaMemcpyHostToDevice);
        const struct { std::size_t off; const void* src; std::size_t bytes; } parts[] = {
            {0, t.cost, 24 * nz}, {24 * nz, t.wlat, 24 * nz}, {48 * nz, t.size, 8 * nz},
            {56 * nz, t.lam, 8 * nz}, {64 * nz, t.bad, 3 * nz}, {67 * nz, t.current, nz}};
        for (const auto& part : parts) {
            const cudaError_t e = cudaMemcpy(base + part.off, part.src, part.bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    };

    result.table_upload_ms = 0.0;
    if (resident) {
        status = popeval_timed_upload(result.table_upload_ms, error, upload_tables);
        if (status != PCL_OK) return status;
    }
    result.h2d_bytes_per_run = static_cast<int64_t>(gene_bytes + (resident ? 0 : table_bytes));

    const dim3 g1(static_cast<unsigned>(grid), static_cast<unsigned>(tiles));
    const std::size_t sh2 = kFinalBlock * sizeof(double);
    return popeval_timed_runs(
        warmup, reps, result.runs, error, hook,
        [&]() -> cudaError_t {
            const cudaError_t e = cudaMemcpy(d_genes.ptr, host_genes, gene_bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess || resident) return e;
            return upload_tables();
        },
        [&]() -> cudaError_t {
            if (atomic) {
                const cudaError_t e = cudaMemsetAsync(d_out.ptr, 0, out_bytes);
                if (e != cudaSuccess) return e;
            }
            kernel<<<g1, block, shared>>>(dt, d_genes.ptr, n, P, d_part.as<double>(), d_out.as<double>(),
                                          atomic ? 1 : 0);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess || atomic) return e;
            opt_final_kernel<<<P, kFinalBlock, sh2>>>(d_part.as<double>(), grid, d_out.as<double>());
            return cudaGetLastError();
        },
        [&]() -> cudaError_t {
            return cudaMemcpy(out, d_out.ptr, out_bytes, cudaMemcpyDeviceToHost);
        });
}

}  // namespace pcl::popeval
