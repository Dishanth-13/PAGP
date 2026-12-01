// sort_openmp.cpp - parallel CPU sort: chunk sort + parallel merge rounds.
//
// 1. Chunk phase: the array is split into C = min(T, n) chunks whose sizes
//    differ by at most one element (boundaries i*n/C). Each thread sorts its
//    chunk with std::sort - fully independent work, no synchronisation.
// 2. Merge phase: ceil(log2 C) rounds. Round r merges runs pairwise
//    (run 2k with run 2k+1), ping-ponging between `data` and `workspace`; an
//    odd run out is copied through unchanged.
//    A plain "one thread per pairwise merge" scheme would leave most threads
//    idle in the last rounds (the final merge of two halves would be serial).
//    Instead every pairwise merge is cut into equal-sized output PARTS using a
//    merge-path / co-rank binary search: for output position k, co_rank finds
//    how many of the first k outputs come from run A (the rest from run B).
//    All parts of all merges of a round form one `omp for` loop, so each round
//    uses all threads, and the only synchronisation is the implicit barrier
//    at the end of each round.
// 3. If the result ended in `workspace`, it is copied back in parallel.
//
// Ties: co_rank takes equal keys from A before B, so the merge is stable and
// duplicates are neither lost nor duplicated.
//
// MSVC /openmp (OpenMP 2.0): signed loop variables, explicit work lists.
#include "sorting.h"

#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pcl::sort {
namespace {

// Number of elements taken from `a` among the first k outputs of merge(a, b).
int64_t co_rank(int64_t k, const int32_t* a, int64_t m, const int32_t* b, int64_t n) {
    int64_t lo = std::max<int64_t>(0, k - n);   // at least k-n from a
    int64_t hi = std::min<int64_t>(k, m);       // at most min(k, m) from a
    // Find the largest i in [lo, hi] with a[i-1] <= b[k-i] (stable: A first).
    while (lo < hi) {
        const int64_t i = lo + (hi - lo + 1) / 2;
        const int64_t j = k - i;
        // i elements from a are allowed if a[i-1] <= b[j] (or b exhausted).
        if (j >= n || a[i - 1] <= b[j]) lo = i;
        else                            hi = i - 1;
    }
    return lo;
}

struct MergePart {
    const int32_t* a; int64_t a_len;
    const int32_t* b; int64_t b_len;
    int32_t* out;              // start of the merged run in the destination
    int64_t k_begin, k_end;    // output range of this part
};

}  // namespace

PclStatus sort_openmp(int32_t* data, int32_t* workspace, int64_t n, int requested_threads,
                      int* threads_used, int* chunks_used, int* merge_rounds) {
#ifndef _OPENMP
    (void)data; (void)workspace; (void)n; (void)requested_threads;
    if (threads_used) *threads_used = 0;
    return PCL_ERR_OPENMP_UNAVAILABLE;
#else
    const int nthreads = requested_threads > 0 ? requested_threads : omp_get_max_threads();
    const int chunks = static_cast<int>(std::min<int64_t>(nthreads, std::max<int64_t>(n, 1)));

    // Run boundaries: chunk c = [c*n/C, (c+1)*n/C) - sizes differ by <= 1.
    std::vector<int64_t> bounds(static_cast<size_t>(chunks) + 1);
    for (int c = 0; c <= chunks; ++c) bounds[static_cast<size_t>(c)] = (static_cast<int64_t>(c) * n) / chunks;

    int team_size = 0;
    int rounds = 0;
    int32_t* src = data;
    int32_t* dst = workspace;

#pragma omp parallel num_threads(nthreads)
    {
#pragma omp single
        team_size = omp_get_num_threads();

        // ---- 1. sort chunks independently
#pragma omp for schedule(static)
        for (int c = 0; c < chunks; ++c) {
            std::sort(data + bounds[static_cast<size_t>(c)], data + bounds[static_cast<size_t>(c) + 1]);
        }
    }

    // ---- 2. merge rounds (work list built by the master, executed in parallel)
    std::vector<MergePart> parts;
    while (bounds.size() > 2) {   // more than one run
        parts.clear();
        std::vector<int64_t> next;
        next.push_back(0);
        const int runs = static_cast<int>(bounds.size()) - 1;
        const int pairs = runs / 2;
        // Split each pairwise merge into enough parts to occupy all threads.
        const int parts_per_merge = std::max(1, (team_size + std::max(pairs, 1) - 1) / std::max(pairs, 1));
        for (int r = 0; r + 1 < runs; r += 2) {
            const int64_t a0 = bounds[static_cast<size_t>(r)];
            const int64_t a1 = bounds[static_cast<size_t>(r) + 1];
            const int64_t b1 = bounds[static_cast<size_t>(r) + 2];
            const int64_t total = b1 - a0;
            for (int p = 0; p < parts_per_merge; ++p) {
                MergePart mp{src + a0, a1 - a0, src + a1, b1 - a1, dst + a0,
                             (total * p) / parts_per_merge, (total * (p + 1)) / parts_per_merge};
                if (mp.k_end > mp.k_begin) parts.push_back(mp);
            }
            next.push_back(b1);
        }
        if (runs % 2 == 1) {   // odd run out: copied through as one part
            const int64_t a0 = bounds[static_cast<size_t>(runs) - 1];
            const int64_t a1 = bounds[static_cast<size_t>(runs)];
            parts.push_back(MergePart{src + a0, a1 - a0, src + a1, 0, dst + a0, 0, a1 - a0});
            next.push_back(a1);
        }

        const int nparts = static_cast<int>(parts.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(team_size)
        for (int q = 0; q < nparts; ++q) {
            const MergePart& mp = parts[static_cast<size_t>(q)];
            const int64_t i0 = co_rank(mp.k_begin, mp.a, mp.a_len, mp.b, mp.b_len);
            const int64_t i1 = co_rank(mp.k_end, mp.a, mp.a_len, mp.b, mp.b_len);
            const int64_t j0 = mp.k_begin - i0;
            const int64_t j1 = mp.k_end - i1;
            std::merge(mp.a + i0, mp.a + i1, mp.b + j0, mp.b + j1, mp.out + mp.k_begin);
        }
        bounds.swap(next);
        std::swap(src, dst);
        ++rounds;
    }

    // ---- 3. result must end up in `data`
    if (src != data) {
#pragma omp parallel for schedule(static) num_threads(team_size)
        for (int64_t i = 0; i < n; ++i) data[i] = src[i];
    }

    if (threads_used) *threads_used = team_size;
    if (chunks_used) *chunks_used = chunks;
    if (merge_rounds) *merge_rounds = rounds;
    return PCL_OK;
#endif
}

}  // namespace pcl::sort
