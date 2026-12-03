// popeval_spec.cpp - execution-spec resolution, device query and the
// overflow-checked memory estimate of Workload 6.
#include "popeval.h"

#include <cuda_runtime.h>

#include "checked_math.h"

namespace pcl::popeval {

namespace {

bool is_cuda(int32_t mode) {
    return mode == PCL_MODE_CUDA_BASIC || mode == PCL_MODE_CUDA_OPTIMIZED;
}

PclStatus bad(std::string& error, const std::string& what) {
    error = what;
    return PCL_ERR_INVALID_ARGUMENT;
}

// value must be 0 (default) or one of `allowed`; returns the resolved value.
bool pick(int32_t value, std::initializer_list<int32_t> allowed, int32_t dflt, int32_t& out) {
    if (value == 0) { out = dflt; return true; }
    for (int32_t a : allowed)
        if (a == value) { out = value; return true; }
    return false;
}

}  // namespace

PclStatus query_device(DeviceQuery& q, std::string& error) {
    q = DeviceQuery{};
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count < 1) {
        (void)cudaGetLastError();   // reset the runtime's last-error state
        error = std::string("no CUDA device available: ") +
                (e != cudaSuccess ? cudaGetErrorString(e) : "device count is 0");
        return PCL_ERR_CUDA_UNAVAILABLE;
    }
    int sms = 0;
    e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    if (e != cudaSuccess || sms < 1) {
        error = std::string("cannot query the CUDA device: ") + cudaGetErrorString(e);
        return PCL_ERR_CUDA_UNAVAILABLE;
    }
    size_t free_b = 0, total_b = 0;
    e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) {
        error = std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(e);
        return PCL_ERR_CUDA_UNAVAILABLE;
    }
    q.available = true;
    q.multiprocessors = sms;
    q.free_bytes = static_cast<int64_t>(free_b);
    return PCL_OK;
}

PclStatus resolve_spec(int32_t mode, const PclPopEvalSpec& in, int64_t n_items,
                       int32_t multiprocessors, PclPopEvalSpec& out, std::string& error) {
    if (mode < PCL_MODE_SEQUENTIAL || mode > PCL_MODE_CUDA_OPTIMIZED)
        return bad(error, "unknown mode " + std::to_string(mode));
    for (int32_t r : in.reserved)
        if (r != 0) return bad(error, "spec.reserved fields must be zero");
    if (in.exact_validation != 0 && in.exact_validation != 1)
        return bad(error, "spec.exact_validation must be 0 or 1");

    out = in;
    const bool cuda = is_cuda(mode);
    const bool omp_fields = in.omp_strategy != 0 || in.omp_schedule != 0;
    const bool cuda_fields = in.cuda_block_size != 0 || in.grid_items != 0 || in.gene_bytes != 0 ||
                             in.tables != 0 || in.cand_tile != 0 || in.layout != 0 ||
                             in.block_reduce != 0 || in.final_reduce != 0;

    if (!cuda) {
        if (cuda_fields) return bad(error, "CUDA fields of the spec must be 0 for CPU modes");
        if (mode == PCL_MODE_SEQUENTIAL) {
            if (omp_fields) return bad(error, "OpenMP fields of the spec must be 0 for the sequential mode");
            return PCL_OK;
        }
        if (!pick(in.omp_strategy, {1, 2}, 1, out.omp_strategy))
            return bad(error, "spec.omp_strategy must be 0, 1 (population) or 2 (item)");
        if (!pick(in.omp_schedule, {1, 2}, 1, out.omp_schedule))
            return bad(error, "spec.omp_schedule must be 0, 1 (static) or 2 (dynamic)");
        return PCL_OK;
    }

    if (omp_fields) return bad(error, "OpenMP fields of the spec must be 0 for CUDA modes");
    const int32_t b = in.cuda_block_size;
    if (b != 0 && (b < 32 || b > 1024 || b % 32 != 0))
        return bad(error, "spec.cuda_block_size must be 0 or a multiple of 32 in [32, 1024] (got " +
                              std::to_string(b) + ")");
    out.cuda_block_size = b != 0 ? b : kDefaultBlock;
    if (in.grid_items < 0) return bad(error, "spec.grid_items must be >= 0");

    if (mode == PCL_MODE_CUDA_BASIC) {
        // S0 baseline: only 0 or the S0 value is accepted.
        if (!pick(in.gene_bytes, {4}, 4, out.gene_bytes) || !pick(in.tables, {2}, 2, out.tables) ||
            !pick(in.cand_tile, {1}, 1, out.cand_tile) || !pick(in.layout, {1}, 1, out.layout) ||
            !pick(in.block_reduce, {1}, 1, out.block_reduce) ||
            !pick(in.final_reduce, {1}, 1, out.final_reduce))
            return bad(error, "mode 2 (CUDA basic, S0) accepts only 0 or the S0 values: gene_bytes 4, "
                              "tables 2, cand_tile 1, layout 1, block_reduce 1, final_reduce 1");
    } else {
        // Provisional optimized defaults (D8), frozen after the E3 ablation.
        if (!pick(in.gene_bytes, {1, 4}, 1, out.gene_bytes))
            return bad(error, "spec.gene_bytes must be 0, 1 or 4");
        if (!pick(in.tables, {1, 2}, 1, out.tables))
            return bad(error, "spec.tables must be 0, 1 (resident) or 2 (re-upload)");
        if (!pick(in.cand_tile, {1, 2, 4, 8}, 2, out.cand_tile))
            return bad(error, "spec.cand_tile must be 0, 1, 2, 4 or 8");
        if (!pick(in.layout, {1, 2}, 2, out.layout))
            return bad(error, "spec.layout must be 0, 1 (AoS) or 2 (SoA)");
        if (!pick(in.block_reduce, {1, 2}, 2, out.block_reduce))
            return bad(error, "spec.block_reduce must be 0, 1 (tree) or 2 (warp shuffle)");
        if (!pick(in.final_reduce, {1, 2}, 1, out.final_reduce))
            return bad(error, "spec.final_reduce must be 0, 1 (two-stage) or 2 (atomics)");
    }

    if (in.grid_items == 0) {
        if (multiprocessors < 1) return bad(error, "automatic grid needs the device's SM count");
        const int64_t blocks = (n_items + out.cuda_block_size - 1) / out.cuda_block_size;
        const int64_t cap = static_cast<int64_t>(multiprocessors) * kAutoGridBlocksPerSm;
        out.grid_items = static_cast<int32_t>(blocks < cap ? blocks : cap);
        if (out.grid_items < 1) out.grid_items = 1;
    }
    return PCL_OK;
}

PclStatus estimate_memory(int32_t mode, int64_t n_items, const PclPopEvalSpec& r,
                          int32_t threads, bool include_caller_buffers,
                          PclPopEvalMemory& m, std::string& error) {
    m = PclPopEvalMemory{};
    const uint64_t n = static_cast<uint64_t>(n_items);
    const uint64_t p = static_cast<uint64_t>(r.population);
    bool ok = true;
    uint64_t tables = 0, genes = 0, ref = 0, output = 0, temp = 0, host_total = 0;
    if (include_caller_buffers) {
        ok = ok && checked_mul(kTableBytesPerItem, n, tables);
        ok = ok && checked_mul(p, n, genes);
    }
    ok = ok && checked_mul_all({2, kAggBytes, p}, ref);   // sum + compensation
    ok = ok && checked_mul(kAggBytes, p, output);
    if (mode == PCL_MODE_OPENMP && r.omp_strategy == 2) {
        ok = ok && checked_mul_all({kAggBytes, static_cast<uint64_t>(threads < 1 ? 1 : threads), p}, temp);
    } else if (is_cuda(mode)) {
        // Host staging of the device inputs: int32 genes (gene_bytes = 4) and
        // the packed 72-byte AoS table records (layout 1).
        uint64_t wide = 0, aos = 0;
        if (r.gene_bytes == 4) ok = ok && checked_mul_all({4, p, n}, wide);
        if (r.layout == 1) ok = ok && checked_mul(kAosBytesPerItem, n, aos);
        ok = ok && checked_add(wide, aos, temp);
    }
    ok = ok && checked_add_all({tables, genes, ref, output, temp}, host_total);

    uint64_t d_tables = 0, d_genes = 0, d_partials = 0, d_output = 0, dev_total = 0;
    if (is_cuda(mode)) {
        const uint64_t t = static_cast<uint64_t>(r.cand_tile);
        const uint64_t tiles = (p + t - 1) / t;
        ok = ok && checked_mul(r.layout == 1 ? kAosBytesPerItem : kTableBytesPerItem, n, d_tables);
        ok = ok && checked_mul_all({p, n, static_cast<uint64_t>(r.gene_bytes)}, d_genes);
        if (r.final_reduce == 1)
            ok = ok && checked_mul_all({kAggBytes, static_cast<uint64_t>(r.grid_items), tiles, t},
                                       d_partials);
        ok = ok && checked_mul(kAggBytes, p, d_output);
        ok = ok && checked_add_all({d_tables, d_genes, d_partials, d_output}, dev_total);
    }
    if (!ok || !fits_allocation(host_total) || !fits_allocation(dev_total)) {
        error = "size overflow: the requested problem's byte counts do not fit in 64 bits";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    m.host_tables = static_cast<int64_t>(tables);
    m.host_genes = static_cast<int64_t>(genes);
    m.host_reference = static_cast<int64_t>(ref);
    m.host_output = static_cast<int64_t>(output);
    m.host_temp = static_cast<int64_t>(temp);
    m.host_total = static_cast<int64_t>(host_total);
    m.dev_tables = static_cast<int64_t>(d_tables);
    m.dev_genes = static_cast<int64_t>(d_genes);
    m.dev_partials = static_cast<int64_t>(d_partials);
    m.dev_output = static_cast<int64_t>(d_output);
    m.dev_total = static_cast<int64_t>(dev_total);
    m.host_available = -1;
    m.dev_available = -1;
    return PCL_OK;
}

}  // namespace pcl::popeval
