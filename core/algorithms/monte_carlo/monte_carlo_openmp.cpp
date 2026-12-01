// monte_carlo_openmp.cpp - multi-threaded Monte Carlo count.
//
// The sample indices are split statically across the team (contiguous
// ranges whose sizes differ by at most one iteration, so any n works).
// `reduction(+:inside)` gives every thread a PRIVATE 64-bit counter - there is
// no shared counter and therefore no contention or atomics; the runtime adds
// the private counts once at the end. Because sample i is a pure function of
// (seed, i), the total is exactly the sequential count for any thread count.
//
// MSVC /openmp (OpenMP 2.0): signed loop variable.
#include "monte_carlo.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::mc {

PclStatus count_openmp(uint64_t seed, int64_t n, int requested_threads, int64_t* inside_out,
                       int* threads_used) {
#ifndef _OPENMP
    (void)seed; (void)n; (void)requested_threads; (void)inside_out;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int nthreads = requested_threads > 0 ? requested_threads : omp_get_max_threads();
    const uint64_t s0 = mixed_seed(seed);
    int64_t inside = 0;
    int team_size = 0;

#pragma omp parallel num_threads(nthreads) reduction(+:inside)
    {
#pragma omp single
        team_size = omp_get_num_threads();

#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            inside += mc_sample_inside(s0, static_cast<uint64_t>(i));
        }
    }

    *inside_out = inside;
    if (threads_used) *threads_used = team_size;
    return PCL_OK;
#endif
}

}  // namespace pcl::mc
