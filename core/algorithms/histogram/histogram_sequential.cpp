// histogram_sequential.cpp - single-threaded reference histogram.
//
// One pass over the input: compute the bin with the exact integer rule from
// histogram.h and increment a 64-bit counter. Out-of-range values are counted
// separately and never index the array, so there is no out-of-bounds access.
#include "histogram.h"

#include <algorithm>

namespace pcl::hist {

int64_t histogram_sequential(const int32_t* x, int64_t n, const BinParams& p, uint64_t* hist) {
    std::fill(hist, hist + p.bins, uint64_t{0});
    int64_t out_of_range = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = bin_of(x[i], p);
        if (b < 0) ++out_of_range;
        else       ++hist[b];
    }
    return out_of_range;
}

}  // namespace pcl::hist
