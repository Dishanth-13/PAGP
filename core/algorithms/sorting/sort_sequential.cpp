// sort_sequential.cpp - single-threaded reference sort.
//
// std::sort (MSVC: introsort - quicksort with heapsort fallback and insertion
// sort for small ranges), O(n log n), ascending order on int32 directly, so
// negative values, duplicates and INT32_MIN/INT32_MAX need no special care.
#include "sorting.h"

#include <algorithm>

namespace pcl::sort {

void sort_sequential(int32_t* data, int64_t n) {
    std::sort(data, data + n);
}

}  // namespace pcl::sort
