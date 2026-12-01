// sort_cuda.cu - GPU LSD radix sorts for signed 32-bit integers.
//
// Signed keys: radix sort orders UNSIGNED bit patterns. Flipping the sign bit
// (key ^ 0x80000000) maps int32 order onto uint32 order:
//     INT32_MIN 0x80000000 -> 0x00000000,  -1 0xFFFFFFFF -> 0x7FFFFFFF,
//     0 -> 0x80000000,  INT32_MAX 0x7FFFFFFF -> 0xFFFFFFFF.
// A kernel flips the bit before the first pass and again after the last one.
//
// LSD (least-significant digit first) radix sort is correct only if every
// pass is STABLE: keys with equal digits keep the order produced by the
// previous passes. Both variants below are stable by construction.
//
// Shared building block: a device-wide EXCLUSIVE SCAN (prefix sum) of uint32,
// written here from scratch (no CUB/Thrust):
//   scan_tiles_kernel  : each block scans a 1024-element tile in shared
//                        memory (4 items/thread, warp shuffles, one value per
//                        warp in shared memory) and writes the tile total;
//   the tile totals are scanned recursively (10^7 -> 9766 -> 10 -> 1);
//   add_offsets_kernel : adds each tile's scanned offset to its elements.
//
// 1. BASIC (mode cuda_radix_basic): 1 bit per pass, 32 passes. Per pass:
//      flags_kernel   flag[i] = (bit b of key i == 0)
//      scan           pos0[i] = number of zero-bit keys before i
//      split_scatter  zero-bit key -> pos0[i];
//                     one-bit key  -> zeros_total + (i - pos0[i])
//    This is the textbook "split" primitive. Every pass streams the whole
//    array several times (keys, flags, scan levels, scattered writes), and the
//    scatter writes are poorly coalesced, so it is bandwidth-hungry.
//
// 2. OPTIMIZED (mode cuda_radix_optimized): 4-bit digits, 8 passes. Per pass:
//      tile_histogram  each 1024-key tile counts its 16 digit values;
//                      counts stored digit-major: table[d * tiles + t]
//      scan            exclusive scan of the table = global start offset of
//                      digit d of tile t (all smaller digits first, then
//                      earlier tiles - this is what makes the pass stable)
//      tile_scatter    the tile is loaded into shared memory and sorted by
//                      the 4-bit digit with four 1-bit stable splits ON-CHIP;
//                      keys of equal digit are then contiguous, so threads
//                      write consecutive addresses (coalesced) to
//                      table[d][t] + (rank within the tile's digit group).
//    4x fewer passes, and per pass the scan is over 16*n/1024 counters
//    instead of n flags.
//
// Both variants: arbitrary n >= 1 (partial last tile handled by padding with
// the largest key / zero flags), duplicates preserved, no CPU fallback.
#include "sorting.h"
#include "common.h"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <vector>

namespace pcl::sort {
namespace {

constexpr uint32_t kSignBit = 0x80000000u;

// ------------------------------------------------------------ block scan
// Exclusive scan of one value per thread across a 256-thread block.
// Returns the exclusive prefix; `total` receives the block total.
__device__ __forceinline__ uint32_t block_exclusive_scan(uint32_t v, uint32_t& total) {
    __shared__ uint32_t warp_totals[kScanThreads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    uint32_t inclusive = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, inclusive, o);
        if (lane >= o) inclusive += up;
    }
    if (lane == 31) warp_totals[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < kScanThreads / 32) ? warp_totals[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += up;
        }
        if (lane < kScanThreads / 32) warp_totals[lane] = w;   // inclusive warp totals
    }
    __syncthreads();
    const uint32_t warp_prefix = (warp > 0) ? warp_totals[warp - 1] : 0u;
    total = warp_totals[kScanThreads / 32 - 1];
    __syncthreads();   // warp_totals may be reused by the next call
    return warp_prefix + inclusive - v;
}

// ------------------------------------------------------- device-wide scan
__global__ void scan_tiles_kernel(uint32_t* __restrict__ data, long long n, uint32_t* __restrict__ tile_sums) {
    __shared__ uint32_t s[kScanTile];
    const long long base = static_cast<long long>(blockIdx.x) * kScanTile;
    for (int j = 0; j < kScanItems; ++j) {   // coalesced load
        const int idx = threadIdx.x + j * kScanThreads;
        s[idx] = (base + idx < n) ? data[base + idx] : 0u;
    }
    __syncthreads();
    uint32_t items[kScanItems];
    uint32_t sum = 0;
    for (int j = 0; j < kScanItems; ++j) { items[j] = s[threadIdx.x * kScanItems + j]; sum += items[j]; }
    uint32_t total = 0;
    uint32_t run = block_exclusive_scan(sum, total);
    for (int j = 0; j < kScanItems; ++j) { s[threadIdx.x * kScanItems + j] = run; run += items[j]; }
    __syncthreads();
    for (int j = 0; j < kScanItems; ++j) {   // coalesced store
        const int idx = threadIdx.x + j * kScanThreads;
        if (base + idx < n) data[base + idx] = s[idx];
    }
    if (tile_sums != nullptr && threadIdx.x == 0) tile_sums[blockIdx.x] = total;
}

__global__ void add_offsets_kernel(uint32_t* __restrict__ data, long long n, const uint32_t* __restrict__ offsets) {
    const uint32_t off = offsets[blockIdx.x];
    const long long base = static_cast<long long>(blockIdx.x) * kScanTile;
    for (int j = 0; j < kScanItems; ++j) {
        const long long i = base + threadIdx.x + j * kScanThreads;
        if (i < n) data[i] += off;
    }
}

long long ceil_div(long long a, long long b) { return (a + b - 1) / b; }

// Level sizes of the recursive scan: n, ceil(n/1024), ... down to <= 1024.
std::vector<long long> scan_levels(long long n) {
    std::vector<long long> sizes{n};
    while (sizes.back() > kScanTile) sizes.push_back(ceil_div(sizes.back(), kScanTile));
    return sizes;
}

// In-place exclusive scan of `data` (sizes[0] elements). `scratch` holds the
// higher levels back to back. Adds the number of launches to `launches`.
cudaError_t device_exclusive_scan(uint32_t* data, const std::vector<long long>& sizes,
                                  uint32_t* scratch, int& launches) {
    std::vector<uint32_t*> level(sizes.size());
    level[0] = data;
    std::size_t off = 0;
    for (std::size_t l = 1; l < sizes.size(); ++l) {
        level[l] = scratch + off;
        off += static_cast<std::size_t>(sizes[l]);
    }
    for (std::size_t l = 0; l < sizes.size(); ++l) {   // scan tiles, emit tile totals
        const unsigned blocks = static_cast<unsigned>(ceil_div(sizes[l], kScanTile));
        uint32_t* sums = (l + 1 < sizes.size()) ? level[l + 1] : nullptr;
        scan_tiles_kernel<<<blocks, kScanThreads>>>(level[l], sizes[l], sums);
        ++launches;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    for (std::size_t l = sizes.size() - 1; l-- > 0;) {  // propagate offsets down
        const unsigned blocks = static_cast<unsigned>(ceil_div(sizes[l], kScanTile));
        add_offsets_kernel<<<blocks, kScanThreads>>>(level[l], sizes[l], level[l + 1]);
        ++launches;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// --------------------------------------------------------------- shared
__global__ void flip_sign_kernel(uint32_t* __restrict__ keys, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) keys[i] ^= kSignBit;
}

// ---------------------------------------------------------- BASIC 1-bit
__global__ void flags_kernel(const uint32_t* __restrict__ keys, uint32_t* __restrict__ flags,
                             long long n, int bit) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) flags[i] = ((keys[i] >> bit) & 1u) ^ 1u;   // 1 if the bit is 0
}

__global__ void split_scatter_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                                     const uint32_t* __restrict__ pos0, long long n, int bit) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Total number of zero-bit keys = exclusive prefix of the last key + its flag.
    const uint32_t zeros = pos0[n - 1] + (((in[n - 1] >> bit) & 1u) ^ 1u);
    const uint32_t key = in[i];
    const uint32_t p0 = pos0[i];
    const long long dst = ((key >> bit) & 1u) ? static_cast<long long>(zeros) + (i - p0)
                                               : static_cast<long long>(p0);
    out[dst] = key;
}

// ------------------------------------------------------- OPTIMIZED 4-bit
__global__ void tile_histogram_kernel(const uint32_t* __restrict__ keys, long long n, int shift,
                                      uint32_t* __restrict__ table, long long tiles) {
    __shared__ uint32_t counts[kRadixBuckets];
    if (threadIdx.x < kRadixBuckets) counts[threadIdx.x] = 0u;
    __syncthreads();
    const long long base = static_cast<long long>(blockIdx.x) * kRadixTile;
    for (int j = 0; j < kRadixItems; ++j) {
        const long long i = base + threadIdx.x + j * kRadixThreads;
        if (i < n) atomicAdd(&counts[(keys[i] >> shift) & (kRadixBuckets - 1)], 1u);
    }
    __syncthreads();
    if (threadIdx.x < kRadixBuckets)
        table[static_cast<long long>(threadIdx.x) * tiles + blockIdx.x] = counts[threadIdx.x];
}

__global__ void tile_scatter_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                                    long long n, int shift, const uint32_t* __restrict__ table,
                                    long long tiles) {
    __shared__ uint32_t s_keys[kRadixTile];
    __shared__ uint32_t s_count[kRadixBuckets];
    __shared__ uint32_t s_start[kRadixBuckets];

    const long long base = static_cast<long long>(blockIdx.x) * kRadixTile;
    const int valid = static_cast<int>(min(static_cast<long long>(kRadixTile), n - base));
    if (threadIdx.x < kRadixBuckets) s_count[threadIdx.x] = 0u;
    for (int j = 0; j < kRadixItems; ++j) {   // coalesced load; pad with the largest key
        const int idx = threadIdx.x + j * kRadixThreads;
        s_keys[idx] = (idx < valid) ? in[base + idx] : 0xFFFFFFFFu;
    }
    __syncthreads();

    // Blocked arrangement: thread t owns tile positions 4t..4t+3.
    uint32_t key[kRadixItems];
    for (int j = 0; j < kRadixItems; ++j) key[j] = s_keys[threadIdx.x * kRadixItems + j];
    for (int j = 0; j < kRadixItems; ++j)
        if (threadIdx.x * kRadixItems + j < valid)
            atomicAdd(&s_count[(key[j] >> shift) & (kRadixBuckets - 1)], 1u);

    // Four stable 1-bit splits on the digit bits -> tile sorted by digit.
    for (int b = 0; b < kRadixBits; ++b) {
        const int bit = shift + b;
        uint32_t zeros_here = 0;
        for (int j = 0; j < kRadixItems; ++j) zeros_here += ((key[j] >> bit) & 1u) ^ 1u;
        uint32_t total_zeros = 0;
        uint32_t z = block_exclusive_scan(zeros_here, total_zeros);   // zeros before my items
        int pos[kRadixItems];
        for (int j = 0; j < kRadixItems; ++j) {
            const int idx = threadIdx.x * kRadixItems + j;
            if (((key[j] >> bit) & 1u) == 0u) pos[j] = static_cast<int>(z++);
            else                              pos[j] = static_cast<int>(total_zeros) + idx - static_cast<int>(z);
        }
        __syncthreads();   // everyone has read s_keys before it is overwritten
        for (int j = 0; j < kRadixItems; ++j) s_keys[pos[j]] = key[j];
        __syncthreads();
        for (int j = 0; j < kRadixItems; ++j) key[j] = s_keys[threadIdx.x * kRadixItems + j];
    }

    if (threadIdx.x == 0) {   // start of each digit group inside the sorted tile
        uint32_t run = 0;
        for (int d = 0; d < kRadixBuckets; ++d) { s_start[d] = run; run += s_count[d]; }
    }
    __syncthreads();

    // Real keys occupy positions [0, valid) (padding sorts after real 0xF digits).
    for (int p = threadIdx.x; p < valid; p += kRadixThreads) {   // coalesced-ish writes
        const uint32_t k = s_keys[p];
        const uint32_t d = (k >> shift) & (kRadixBuckets - 1);
        const long long dst = static_cast<long long>(table[static_cast<long long>(d) * tiles + blockIdx.x]) +
                              (p - static_cast<long long>(s_start[d]));
        out[dst] = k;
    }
}

}  // namespace

PclStatus cuda_benchmark(CudaVariant variant, const int32_t* input, int32_t* data, int64_t n,
                         int warmup, int reps, CudaBenchOutput& out, std::string& error) {
    PclStatus status = PCL_OK;
    if (input == nullptr || data == nullptr || n <= 0 || n > 0x7FFFFFFFLL || reps < 1 || warmup < 0) {
        error = "invalid argument (null pointer, n outside [1, 2^31-1], reps or warmup)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    status = cuda_prepare_device(error);   // context creation is never timed
    if (status != PCL_OK) return status;

    const bool basic = (variant == CudaVariant::Radix1Bit);
    const long long tiles = ceil_div(n, kRadixTile);
    // Array that gets scanned each pass: n flags (basic) or 16 x tiles counters.
    const long long scan_len = basic ? n : static_cast<long long>(kRadixBuckets) * tiles;
    const std::vector<long long> levels = scan_levels(scan_len);
    long long scratch_len = 1;
    for (std::size_t l = 1; l < levels.size(); ++l) scratch_len += levels[l];

    const std::size_t key_bytes = static_cast<std::size_t>(n) * sizeof(uint32_t);
    const std::size_t scan_bytes = static_cast<std::size_t>(scan_len) * sizeof(uint32_t);
    const std::size_t scratch_bytes = static_cast<std::size_t>(scratch_len) * sizeof(uint32_t);
    status = cuda_check_free_memory(2 * key_bytes + scan_bytes + scratch_bytes, error);
    if (status != PCL_OK) return status;

    // ---- one-off allocations (setup time, not algorithm time) ----
    DeviceBuffer d_a, d_b, d_scan, d_scratch;
    const auto t0 = std::chrono::steady_clock::now();
    PCL_CUDA_TRY(cudaMalloc(&d_a.ptr, key_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_b.ptr, key_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_scan.ptr, scan_bytes));
    PCL_CUDA_TRY(cudaMalloc(&d_scratch.ptr, scratch_bytes));
    PCL_CUDA_TRY(cudaDeviceSynchronize());
    out.setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const int passes = basic ? 32 : 32 / kRadixBits;
    static_assert((32 / kRadixBits) % 2 == 0, "an even number of passes leaves the result in d_a");
    const unsigned elem_blocks = static_cast<unsigned>(ceil_div(n, 256));
    out.block_size = basic ? 256 : kRadixThreads;
    out.grid_size = basic ? static_cast<int>(elem_blocks) : static_cast<int>(tiles);
    out.passes = passes;
    out.bits_per_pass = basic ? 1 : kRadixBits;

    uint32_t* a = d_a.as<uint32_t>();
    uint32_t* b = d_b.as<uint32_t>();
    uint32_t* scan = d_scan.as<uint32_t>();
    uint32_t* scratch = d_scratch.as<uint32_t>();
    int launches = 0;

    auto run_sort = [&]() -> cudaError_t {
        launches = 0;
        cudaError_t e;
        flip_sign_kernel<<<elem_blocks, 256>>>(a, n);
        ++launches;
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
        uint32_t* src = a;
        uint32_t* dst = b;
        for (int p = 0; p < passes; ++p) {
            if (basic) {
                flags_kernel<<<elem_blocks, 256>>>(src, scan, n, p);
                ++launches;
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
                if ((e = device_exclusive_scan(scan, levels, scratch, launches)) != cudaSuccess) return e;
                split_scatter_kernel<<<elem_blocks, 256>>>(src, dst, scan, n, p);
                ++launches;
            } else {
                const int shift = p * kRadixBits;
                tile_histogram_kernel<<<static_cast<unsigned>(tiles), kRadixThreads>>>(src, n, shift, scan, tiles);
                ++launches;
                if ((e = cudaGetLastError()) != cudaSuccess) return e;
                if ((e = device_exclusive_scan(scan, levels, scratch, launches)) != cudaSuccess) return e;
                tile_scatter_kernel<<<static_cast<unsigned>(tiles), kRadixThreads>>>(src, dst, n, shift, scan, tiles);
                ++launches;
            }
            if ((e = cudaGetLastError()) != cudaSuccess) return e;
            std::swap(src, dst);
        }
        // An even number of passes leaves the sorted keys in `a`.
        flip_sign_kernel<<<elem_blocks, 256>>>(a, n);
        ++launches;
        return cudaGetLastError();
    };

    status = cuda_timed_runs(
        warmup, reps, out.runs, error,
        [&] { return cudaMemcpy(a, input, key_bytes, cudaMemcpyHostToDevice); },
        run_sort,
        [&] { return cudaMemcpy(data, a, key_bytes, cudaMemcpyDeviceToHost); });
    out.kernel_launches = launches;
    return status;
}

}  // namespace pcl::sort
