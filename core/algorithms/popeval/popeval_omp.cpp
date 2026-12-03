// popeval_omp.cpp - Workload 6, mode 1: OpenMP population evaluation.
//
// Strategy 1, population-parallel: `omp for` over the candidates. Every
// candidate is evaluated by exactly one thread over all items (same order as
// the sequential mode), and writes only its own 11 output values: no shared
// accumulator, no race.
//
// Strategy 2, item-parallel: the items are cut into chunks of kOmpItemChunk
// and `omp for` distributes the chunks. Each thread accumulates, for every
// candidate, into its OWN row of the workspace (threads x P x 11 doubles,
// the 88*T*P bytes of the memory estimate); after the loop's barrier the rows
// are combined per candidate in thread order 0, 1, ..., T-1. Rows are
// written only by their owner, so there is no race; each thread's slice is
// P*88 bytes, so false sharing is limited to the slice boundaries.
//
// Schedule 1 = schedule(static), 2 = schedule(dynamic) (chunk 1 of the
// distributed unit: one candidate, or one item chunk). OpenMP 2.0 (MSVC) has
// no schedule(runtime) setter, so both loops are written out.
#include "popeval.h"
#include "popeval_cpu.h"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::popeval {

PclStatus evaluate_openmp(const PclPopEvalTables& t, const uint8_t* genes, int32_t population,
                          int32_t strategy, int32_t schedule, int32_t threads, double* workspace,
                          double* out, int32_t* threads_used) {
#ifndef _OPENMP
    (void)t; (void)genes; (void)population; (void)strategy; (void)schedule; (void)threads;
    (void)workspace; (void)out;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int64_t n = t.n_items;
    const int nthreads = threads > 0 ? threads : omp_get_max_threads();
    const bool dynamic = schedule == 2;
    int team = 0;

    if (strategy == 1) {
#pragma omp parallel num_threads(nthreads)
        {
#pragma omp single
            team = omp_get_num_threads();
            if (dynamic) {
#pragma omp for schedule(dynamic)
                for (int p = 0; p < population; ++p) {
                    CandidateSums a;
                    accumulate_items(t, genes + static_cast<int64_t>(p) * n, 0, n, a);
                    store_sums(a, out + static_cast<int64_t>(p) * kAgg);
                }
            } else {
#pragma omp for schedule(static)
                for (int p = 0; p < population; ++p) {
                    CandidateSums a;
                    accumulate_items(t, genes + static_cast<int64_t>(p) * n, 0, n, a);
                    store_sums(a, out + static_cast<int64_t>(p) * kAgg);
                }
            }
        }
    } else {
        const int64_t chunks = (n + kOmpItemChunk - 1) / kOmpItemChunk;
        const int64_t row = static_cast<int64_t>(population) * kAgg;
#pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
#pragma omp single
            team = omp_get_num_threads();
            // Each thread zeroes its own row (team <= nthreads rows exist).
            double* mine = workspace + static_cast<int64_t>(tid) * row;
            std::fill(mine, mine + row, 0.0);
#pragma omp barrier
            auto do_chunk = [&](int64_t c) {
                const int64_t begin = c * kOmpItemChunk;
                const int64_t end = std::min(n, begin + kOmpItemChunk);
                for (int32_t p = 0; p < population; ++p) {
                    CandidateSums a;
                    accumulate_items(t, genes + static_cast<int64_t>(p) * n, begin, end, a);
                    add_sums(a, mine + static_cast<int64_t>(p) * kAgg);
                }
            };
            if (dynamic) {
#pragma omp for schedule(dynamic)
                for (int64_t c = 0; c < chunks; ++c) do_chunk(c);
            } else {
#pragma omp for schedule(static)
                for (int64_t c = 0; c < chunks; ++c) do_chunk(c);
            }
            // Implicit barrier above: every row is complete. Combine in a fixed
            // thread order, candidates distributed over the team.
#pragma omp for schedule(static)
            for (int p = 0; p < population; ++p) {
                double* o = out + static_cast<int64_t>(p) * kAgg;
                for (int a = 0; a < kAgg; ++a) {
                    double s = 0.0;
                    for (int r = 0; r < team; ++r)
                        s += workspace[static_cast<int64_t>(r) * row + static_cast<int64_t>(p) * kAgg + a];
                    o[a] = s;
                }
            }
        }
    }
    if (threads_used) *threads_used = team;
    return PCL_OK;
#endif
}

}  // namespace pcl::popeval
