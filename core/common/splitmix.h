// splitmix.h - SplitMix64 finaliser, usable from host AND device code.
//
// This is the single definition of the mixing function used by every
// counter-based generator in the project (pcl::splitmix64 in random.cpp
// forwards here). Only 64-bit integer XOR, shift and multiply (mod 2^64) are
// used, so host (MSVC) and device (nvcc) code produce bit-identical results.
#pragma once

#include <cstdint>

#ifndef PCL_HD
#if defined(__CUDACC__)
#define PCL_HD __host__ __device__ __forceinline__
#else
#define PCL_HD inline
#endif
#endif

namespace pcl {

PCL_HD uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

}  // namespace pcl
