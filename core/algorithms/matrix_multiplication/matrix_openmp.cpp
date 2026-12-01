// matrix_openmp.cpp - multi-threaded CPU implementation (OpenMP).
//
// Parallelisation strategy: the m output rows are independent, so the outer
// row loop is distributed over the thread team with a static schedule (every
// row costs the same, so static gives perfect load balance with no
// scheduling overhead). Each thread writes only to the rows it owns:
//   - C rows are disjoint between threads -> no data races, no atomics;
//   - A and B are read-only and shared.
// The per-row computation is identical to the sequential i-p-j kernel, so the
// floating-point result is bit-identical to the sequential reference.
//
// Note: MSVC's /openmp implements OpenMP 2.0, which requires a signed
// integer loop variable for `omp for`; hence `int i`.
#include "matrix.h"

#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::matmul {

PclStatus multiply_openmp(const float* a, const float* b, float* c,
                          int m, int n, int k,
                          int requested_threads, int* threads_used) {
#ifndef _OPENMP
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k; (void)requested_threads;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int nthreads = requested_threads > 0 ? requested_threads
                                               : omp_get_max_threads();
    const std::size_t N = static_cast<std::size_t>(n);
    const std::size_t K = static_cast<std::size_t>(k);
    int team_size = 0;

#pragma omp parallel num_threads(nthreads)
    {
#pragma omp single
        team_size = omp_get_num_threads();   // actual team size (may be < requested)

#pragma omp for schedule(static)
        for (int i = 0; i < m; ++i) {
            float*       c_row = c + static_cast<std::size_t>(i) * N;
            const float* a_row = a + static_cast<std::size_t>(i) * K;

            for (std::size_t j = 0; j < N; ++j) c_row[j] = 0.0f;

            for (std::size_t p = 0; p < K; ++p) {
                const float  a_ip  = a_row[p];
                const float* b_row = b + p * N;
                for (std::size_t j = 0; j < N; ++j) {
                    c_row[j] += a_ip * b_row[j];
                }
            }
        }
    }

    if (threads_used) *threads_used = team_size;
    return PCL_OK;
#endif
}

}  // namespace pcl::matmul
