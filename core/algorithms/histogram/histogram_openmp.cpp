// histogram_openmp.cpp - multi-threaded CPU histogram with thread-private
// sub-histograms.
//
// Phase 1 (count): every thread owns a private histogram (a slice of one
//   buffer) and processes a static, contiguous chunk of the input, updating
//   ONLY its own counters - no atomics, no locks, no contention, whatever the
//   input distribution. Each slice is padded to a multiple of 64 bytes so two
//   threads never write to the same cache line (no false sharing).
// Phase 2 (merge): after the implicit barrier, the bins are split between the
//   threads; each thread sums one bin across all private histograms and writes
//   the final count. Again every output element has exactly one writer.
//
// The cost is T x bins extra memory and an O(T x bins) merge, which is tiny
// compared with n for the supported configurations.
//
// MSVC /openmp (OpenMP 2.0): signed loop variables, no array reductions -
// hence the explicit private-histogram scheme (which is also the clearest way
// to demonstrate it).
#include "histogram.h"

#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::hist {

PclStatus histogram_openmp(const int32_t* x, int64_t n, const BinParams& p, int requested_threads,
                           uint64_t* hist, int64_t* out_of_range, int* threads_used) {
#ifndef _OPENMP
    (void)x; (void)n; (void)p; (void)requested_threads; (void)hist; (void)out_of_range;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int nthreads = requested_threads > 0 ? requested_threads : omp_get_max_threads();
    const int bins = static_cast<int>(p.bins);
    // Stride between private histograms: bins rounded up to 8 uint64 = 64 B.
    const std::size_t stride = (static_cast<std::size_t>(bins) + 7u) & ~std::size_t{7};
    // +1 slot per thread for the out-of-range counter (inside its own slice).
    const std::size_t slice = stride + 8u;
    std::vector<uint64_t> local(static_cast<std::size_t>(nthreads) * slice, 0u);
    int team_size = 0;

#pragma omp parallel num_threads(nthreads)
    {
        const int t = omp_get_thread_num();
#pragma omp single
        team_size = omp_get_num_threads();

        uint64_t* mine = local.data() + static_cast<std::size_t>(t) * slice;
        uint64_t oor = 0;

#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int32_t b = bin_of(x[i], p);
            if (b < 0) ++oor;
            else       ++mine[b];
        }
        mine[stride] = oor;
        // implicit barrier at the end of `omp for`: all private counts done

#pragma omp for schedule(static)
        for (int b = 0; b < bins; ++b) {
            uint64_t sum = 0;
            for (int u = 0; u < team_size; ++u) sum += local[static_cast<std::size_t>(u) * slice + b];
            hist[b] = sum;
        }
    }

    int64_t total_oor = 0;
    for (int u = 0; u < team_size; ++u) total_oor += static_cast<int64_t>(local[static_cast<std::size_t>(u) * slice + stride]);
    *out_of_range = total_oor;
    if (threads_used) *threads_used = team_size;
    return PCL_OK;
#endif
}

}  // namespace pcl::hist
