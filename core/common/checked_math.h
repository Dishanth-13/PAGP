// checked_math.h - overflow-checked unsigned 64-bit arithmetic for byte counts.
//
// Every size computed before an allocation goes through these helpers. On
// overflow they return false and leave `out` unspecified; callers turn that
// into PCL_ERR_INVALID_ARGUMENT ("size overflow") BEFORE allocating anything.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace pcl {

inline bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

// Product of all factors; false on overflow.
inline bool checked_mul_all(std::initializer_list<uint64_t> factors, uint64_t& out) {
    uint64_t acc = 1;
    for (uint64_t f : factors)
        if (!checked_mul(acc, f, acc)) return false;
    out = acc;
    return true;
}

// Sum of all terms; false on overflow.
inline bool checked_add_all(std::initializer_list<uint64_t> terms, uint64_t& out) {
    uint64_t acc = 0;
    for (uint64_t t : terms)
        if (!checked_add(acc, t, acc)) return false;
    out = acc;
    return true;
}

// True when `bytes` can be passed to an allocator on this platform and is
// representable as int64_t (the public API reports sizes as int64_t).
inline bool fits_allocation(uint64_t bytes) {
    return bytes <= static_cast<uint64_t>(std::numeric_limits<std::size_t>::max()) &&
           bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
}

}  // namespace pcl
