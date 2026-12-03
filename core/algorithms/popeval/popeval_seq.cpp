// popeval_seq.cpp - Workload 6, mode 0: sequential population evaluation.
//
// Every candidate is evaluated independently over all N items, in item order,
// with plain double accumulators (one per floating aggregate) and int64
// counts for CRIT / INVALID. This is the timed CPU baseline; the trusted
// reference (popeval_reference.cpp) is a separate, compensated implementation.
//
// Plain summation is appropriate here: all terms are non-negative, so the
// error of any summation order is bounded by gamma_{N-1} * |sum|, which is the
// validation bound; for exact-integer tables every partial sum is an integer
// below 2^53 and the result is bit-exact.
#include "popeval.h"
#include "popeval_cpu.h"

namespace pcl::popeval {

void evaluate_sequential(const PclPopEvalTables& t, const uint8_t* genes, int32_t population,
                         double* out) {
    const int64_t n = t.n_items;
    for (int32_t p = 0; p < population; ++p) {
        CandidateSums a;
        accumulate_items(t, genes + static_cast<int64_t>(p) * n, 0, n, a);
        store_sums(a, out + static_cast<int64_t>(p) * kAgg);
    }
}

}  // namespace pcl::popeval
