// reduction_sequential.cpp - single-threaded sum.
//
// A straightforward left-to-right loop with a double accumulator. Under the
// default /fp:precise model the compiler may not reorder floating-point
// additions, so this is exactly ((x0 + x1) + x2) + ... - the textbook
// sequential algorithm with a loop-carried dependency on `sum`.
#include "reduction.h"

namespace pcl::reduce {

double sum_sequential(const double* x, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i];
    }
    return sum;
}

}  // namespace pcl::reduce
