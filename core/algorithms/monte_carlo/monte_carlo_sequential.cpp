// monte_carlo_sequential.cpp - single-threaded Monte Carlo count.
//
// One loop over the sample indices: generate (x, y) from (seed, i), test the
// quarter disc with integer arithmetic, accumulate in a 64-bit counter.
// No memory is allocated - samples are never stored.
#include "monte_carlo.h"

namespace pcl::mc {

int64_t count_sequential(uint64_t seed, int64_t n) {
    const uint64_t s0 = mixed_seed(seed);
    int64_t inside = 0;
    for (int64_t i = 0; i < n; ++i) {
        inside += mc_sample_inside(s0, static_cast<uint64_t>(i));
    }
    return inside;
}

}  // namespace pcl::mc
