// pcl_api_layout.cpp - ABI introspection (pcl_struct_field_offset) and
// build description (pcl_build_info), API v6.
//
// Every public struct is described here field by field, in declaration
// order, with offsetof / sizeof(member) / alignof. The Python bindings
// compare each field with their ctypes definitions when the library loads,
// so a reordered, resized or missing field is detected even when the total
// struct size happens to stay the same.
#include "pcl_api.h"

#include <cstddef>
#include <cstring>
#include <type_traits>

#include "common.h"
#include "pcl_build_config.h"

namespace {

struct FieldDesc {
    int64_t offset;
    int64_t size;
    int32_t kind;
};

template <class M>
constexpr int32_t kind_of() {
    using T = std::remove_cv_t<M>;
    if constexpr (std::is_pointer_v<T>) return PCL_FIELD_POINTER;
    else if constexpr (std::is_array_v<T>) return PCL_FIELD_ARRAY;
    else if constexpr (std::is_class_v<T>) return PCL_FIELD_STRUCT;
    else return PCL_FIELD_SCALAR;
}

#define PCL_FD(T, m)                                                               \
    FieldDesc { static_cast<int64_t>(offsetof(T, m)),                              \
                static_cast<int64_t>(sizeof(static_cast<T*>(nullptr)->m)),         \
                kind_of<decltype(static_cast<T*>(nullptr)->m)>() }

#define F(m) PCL_FD(S, m)

namespace bench_config { using S = PclBenchConfig;
const FieldDesc fields[] = {F(repetitions), F(warmup_runs), F(num_threads), F(validate), F(rel_tol),
                            F(abs_tol)}; }

namespace matmul_result { using S = PclMatmulResult;
const FieldDesc fields[] = {F(status), F(mode), F(m), F(n), F(k), F(threads_used), F(block_x),
                            F(block_y), F(grid_x), F(grid_y), F(warmup_runs), F(validated), F(valid),
                            F(mismatches), F(max_abs_error), F(max_rel_error), F(rel_tol_used),
                            F(abs_tol_used), F(setup_ms), F(gflops), F(compute), F(h2d), F(d2h),
                            F(end_to_end), F(message)}; }

namespace device_info { using S = PclDeviceInfo;
const FieldDesc fields[] = {F(available), F(device_count), F(device_index), F(cc_major), F(cc_minor),
                            F(multiprocessors), F(max_threads_per_block), F(shared_mem_per_block),
                            F(runtime_version), F(driver_version), F(reserved), F(total_mem_mb),
                            F(free_mem_mb), F(name), F(message)}; }

namespace reduce_result { using S = PclReduceResult;
const FieldDesc fields[] = {F(status), F(mode), F(n), F(threads_used), F(block_size), F(grid_size),
                            F(kernel_launches), F(warmup_runs), F(validated), F(valid), F(reserved),
                            F(sum), F(reference_sum), F(abs_error), F(tolerance), F(setup_ms),
                            F(throughput_gbs), F(compute), F(h2d), F(d2h), F(end_to_end),
                            F(message)}; }

namespace timing_stats { using S = PclTimingStats;
const FieldDesc fields[] = {F(median_ms), F(min_ms), F(max_ms), F(mean_ms), F(stddev_ms), F(samples),
                            F(reserved)}; }

namespace hist_spec { using S = PclHistSpec;
const FieldDesc fields[] = {F(bins), F(min_value), F(max_value), F(reserved)}; }

namespace hist_result { using S = PclHistResult;
const FieldDesc fields[] = {F(status), F(mode), F(n), F(bins), F(min_value), F(max_value),
                            F(threads_used), F(block_size), F(grid_size), F(kernel_launches),
                            F(shared_mem_bytes), F(replicas), F(bin_windows), F(warmup_runs),
                            F(validated), F(valid), F(mismatched_bins), F(total_count),
                            F(out_of_range), F(max_bin_count), F(reserved64), F(setup_ms),
                            F(throughput_melems), F(compute), F(h2d), F(d2h), F(end_to_end),
                            F(message)}; }

namespace sort_result { using S = PclSortResult;
const FieldDesc fields[] = {F(status), F(mode), F(n), F(threads_used), F(chunks), F(merge_rounds),
                            F(block_size), F(grid_size), F(passes), F(bits_per_pass),
                            F(kernel_launches), F(warmup_runs), F(validated), F(valid),
                            F(matches_reference), F(is_sorted), F(is_permutation), F(mismatches),
                            F(first_mismatch), F(setup_ms), F(throughput_melems), F(compute), F(h2d),
                            F(d2h), F(end_to_end), F(message)}; }

namespace mc_spec { using S = PclMcSpec;
const FieldDesc fields[] = {F(samples), F(seed), F(cuda_block_size), F(cuda_grid_size)}; }

namespace mc_result { using S = PclMcResult;
const FieldDesc fields[] = {F(status), F(mode), F(samples), F(seed), F(inside), F(reference_inside),
                            F(threads_used), F(block_size), F(grid_size), F(warmup_runs),
                            F(validated), F(valid), F(pi_estimate), F(abs_error), F(std_error),
                            F(setup_ms), F(throughput_msamples), F(compute), F(h2d), F(d2h),
                            F(end_to_end), F(message)}; }

namespace popeval_tables { using S = PclPopEvalTables;
const FieldDesc fields[] = {F(n_items), F(cost), F(wlat), F(bad), F(size), F(lam), F(current)}; }

namespace popeval_constants { using S = PclPopEvalConstants;
const FieldDesc fields[] = {F(budget), F(mig_budget), F(mu), F(sum_w), F(capacity), F(iops_limit)}; }

namespace popeval_genspec { using S = PclPopEvalGenSpec;
const FieldDesc fields[] = {F(n_items), F(seed), F(profile), F(value_kind), F(budget_phi),
                            F(mig_frac), F(reserved)}; }

namespace popeval_spec { using S = PclPopEvalSpec;
const FieldDesc fields[] = {F(population), F(omp_strategy), F(omp_schedule), F(cuda_block_size),
                            F(grid_items), F(gene_bytes), F(tables), F(cand_tile), F(layout),
                            F(block_reduce), F(final_reduce), F(exact_validation), F(reserved)}; }

namespace popeval_result { using S = PclPopEvalResult;
const FieldDesc fields[] = {F(status), F(mode), F(n_items), F(population), F(threads_used),
                            F(block_size), F(grid_size), F(warmup_runs), F(validated), F(valid),
                            F(validated_runs), F(first_failed_run), F(exact), F(regs_per_thread),
                            F(local_bytes), F(max_error_ratio), F(setup_ms), F(table_upload_ms),
                            F(h2d_bytes_per_run), F(host_bytes), F(device_bytes),
                            F(throughput_mitems), F(resolved), F(compute), F(h2d), F(d2h),
                            F(end_to_end), F(compute_q), F(end_to_end_q), F(message)}; }

namespace timing_quartiles { using S = PclTimingQuartiles;
const FieldDesc fields[] = {F(q1_ms), F(q3_ms), F(iqr_ms), F(samples), F(valid)}; }

namespace field_layout { using S = PclFieldLayout;
const FieldDesc fields[] = {F(struct_size), F(struct_align), F(field_offset), F(field_size),
                            F(field_count), F(field_kind)}; }

namespace build_info { using S = PclBuildInfo;
const FieldDesc fields[] = {F(api_version), F(openmp_version), F(cuda_enabled), F(cuda_arch),
                            F(msvc_full_ver), F(nvcc_major), F(nvcc_minor), F(debug), F(build_type),
                            F(cxx_flags), F(cuda_flags)}; }

namespace popeval_memory { using S = PclPopEvalMemory;
const FieldDesc fields[] = {F(host_tables), F(host_genes), F(host_reference), F(host_output),
                            F(host_temp), F(host_total), F(dev_tables), F(dev_genes), F(dev_partials),
                            F(dev_output), F(dev_total), F(host_available), F(dev_available),
                            F(host_ok), F(device_ok)}; }

#undef F

struct StructDesc {
    int64_t          size;
    int64_t          align;
    const FieldDesc* fields;
    int32_t          count;
};

template <class T, std::size_t N>
constexpr StructDesc describe(const FieldDesc (&f)[N]) {
    return StructDesc{static_cast<int64_t>(sizeof(T)), static_cast<int64_t>(alignof(T)), f,
                      static_cast<int32_t>(N)};
}

bool lookup(int32_t id, StructDesc& d) {
    switch (id) {
        case PCL_STRUCT_BENCH_CONFIG:      d = describe<PclBenchConfig>(bench_config::fields); return true;
        case PCL_STRUCT_MATMUL_RESULT:     d = describe<PclMatmulResult>(matmul_result::fields); return true;
        case PCL_STRUCT_DEVICE_INFO:       d = describe<PclDeviceInfo>(device_info::fields); return true;
        case PCL_STRUCT_REDUCE_RESULT:     d = describe<PclReduceResult>(reduce_result::fields); return true;
        case PCL_STRUCT_TIMING_STATS:      d = describe<PclTimingStats>(timing_stats::fields); return true;
        case PCL_STRUCT_HIST_SPEC:         d = describe<PclHistSpec>(hist_spec::fields); return true;
        case PCL_STRUCT_HIST_RESULT:       d = describe<PclHistResult>(hist_result::fields); return true;
        case PCL_STRUCT_SORT_RESULT:       d = describe<PclSortResult>(sort_result::fields); return true;
        case PCL_STRUCT_MC_SPEC:           d = describe<PclMcSpec>(mc_spec::fields); return true;
        case PCL_STRUCT_MC_RESULT:         d = describe<PclMcResult>(mc_result::fields); return true;
        case PCL_STRUCT_POPEVAL_TABLES:    d = describe<PclPopEvalTables>(popeval_tables::fields); return true;
        case PCL_STRUCT_POPEVAL_CONSTANTS: d = describe<PclPopEvalConstants>(popeval_constants::fields); return true;
        case PCL_STRUCT_POPEVAL_GENSPEC:   d = describe<PclPopEvalGenSpec>(popeval_genspec::fields); return true;
        case PCL_STRUCT_POPEVAL_SPEC:      d = describe<PclPopEvalSpec>(popeval_spec::fields); return true;
        case PCL_STRUCT_POPEVAL_RESULT:    d = describe<PclPopEvalResult>(popeval_result::fields); return true;
        case PCL_STRUCT_TIMING_QUARTILES:  d = describe<PclTimingQuartiles>(timing_quartiles::fields); return true;
        case PCL_STRUCT_FIELD_LAYOUT:      d = describe<PclFieldLayout>(field_layout::fields); return true;
        case PCL_STRUCT_BUILD_INFO:        d = describe<PclBuildInfo>(build_info::fields); return true;
        case PCL_STRUCT_POPEVAL_MEMORY:    d = describe<PclPopEvalMemory>(popeval_memory::fields); return true;
        default:                           return false;
    }
}

}  // namespace

extern "C" {

PCL_API int32_t pcl_struct_field_offset(int32_t struct_id, int32_t field_index,
                                        PclFieldLayout* out) {
    if (out == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    std::memset(out, 0, sizeof(*out));
    StructDesc d{};
    if (!lookup(struct_id, d)) return PCL_ERR_INVALID_ARGUMENT;
    out->struct_size = d.size;
    out->struct_align = d.align;
    out->field_count = d.count;
    if (field_index < 0 || field_index >= d.count) return PCL_ERR_INVALID_ARGUMENT;
    out->field_offset = d.fields[field_index].offset;
    out->field_size = d.fields[field_index].size;
    out->field_kind = d.fields[field_index].kind;
    return PCL_OK;
}

PCL_API int32_t pcl_build_info(PclBuildInfo* out) {
    if (out == nullptr) return PCL_ERR_INVALID_ARGUMENT;
    std::memset(out, 0, sizeof(*out));
    out->api_version = PCL_API_VERSION;
#ifdef _OPENMP
    out->openmp_version = static_cast<int32_t>(_OPENMP);
#endif
    out->cuda_enabled = PCL_BUILD_CUDA_ENABLED;
    out->cuda_arch = PCL_BUILD_CUDA_ARCH;
#ifdef _MSC_FULL_VER
    out->msvc_full_ver = static_cast<int32_t>(_MSC_FULL_VER);
#endif
    out->nvcc_major = PCL_BUILD_NVCC_MAJOR;
    out->nvcc_minor = PCL_BUILD_NVCC_MINOR;
#ifdef NDEBUG
    out->debug = 0;
#else
    out->debug = 1;
#endif
    pcl::copy_message(out->build_type, sizeof(out->build_type), PCL_BUILD_TYPE);
    pcl::copy_message(out->cxx_flags, sizeof(out->cxx_flags), PCL_BUILD_CXX_FLAGS);
    pcl::copy_message(out->cuda_flags, sizeof(out->cuda_flags), PCL_BUILD_CUDA_FLAGS);
    return PCL_OK;
}

}  // extern "C"
