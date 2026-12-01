// reduction_openmp.cpp - multi-threaded sum with an OpenMP reduction clause.
//
// `reduction(+:sum)` gives every thread a PRIVATE copy of `sum` initialised
// to 0. Each thread adds its statically assigned, contiguous chunk of the
// array into its private copy (no sharing -> no races, no atomics, no false
// sharing on the accumulator), and the runtime combines the per-thread
// partial sums once at the end of the loop.
//
// Because the additions are regrouped (per-thread partial sums), the result
// may differ from the sequential one in the last bits; see the tolerance in
// validation.cpp.
//
// MSVC /openmp (OpenMP 2.0) requires a signed integer loop variable.
#include "reduction.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::reduce {

PclStatus sum_openmp(const double* x, int64_t n, int requested_threads,
                     double* sum_out, int* threads_used) {
#ifndef _OPENMP
    (void)x; (void)n; (void)requested_threads; (void)sum_out;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int nthreads = requested_threads > 0 ? requested_threads : omp_get_max_threads();
    double sum = 0.0;
    int team_size = 0;

#pragma omp parallel num_threads(nthreads) reduction(+:sum)
    {
#pragma omp single
        team_size = omp_get_num_threads();   // actual team size

#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            sum += x[i];
        }
    }

    *sum_out = sum;
    if (threads_used) *threads_used = team_size;
    return PCL_OK;
#endif
}

}  // namespace pcl::reduce
