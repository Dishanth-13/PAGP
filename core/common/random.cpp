// random.cpp - deterministic, counter-based pseudo-random input generation.
#include "common.h"
#include "splitmix.h"

#include <algorithm>
#include <cstdint>

namespace pcl {

uint64_t splitmix64(uint64_t x) {
    return splitmix64_mix(x);   // single host/device definition in splitmix.h
}

float uniform_pm1(uint64_t seed, uint64_t index) {
    // Mix the seed first so that seeds 1,2,3... give unrelated streams.
    const uint64_t h = splitmix64(splitmix64(seed) ^ index);
    // Top 24 bits -> exactly representable float in [0, 1).
    const float u = static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    return 2.0f * u - 1.0f;  // [-1, 1)
}

void fill_uniform(float* out, std::size_t count, uint64_t seed) {
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = uniform_pm1(seed, static_cast<uint64_t>(i));
    }
}

double uniform01(uint64_t seed, uint64_t index, uint32_t draw) {
    // 16 independent draws per element: key = index * 16 + draw.
    const uint64_t h = splitmix64(splitmix64(seed) ^ (index * 16u + draw));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);   // 2^-53
}

PclStatus fill_distribution(int32_t* out, std::size_t count, int32_t distribution,
                            int32_t min_value, int32_t max_value, uint64_t seed) {
    if (min_value > max_value) return PCL_ERR_INVALID_ARGUMENT;
    if (distribution < PCL_DIST_UNIFORM || distribution > PCL_DIST_CONCENTRATED)
        return PCL_ERR_INVALID_ARGUMENT;

    const uint64_t width = static_cast<uint64_t>(static_cast<int64_t>(max_value) - min_value) + 1u;
    const double   w = static_cast<double>(width);
    // offset in [0, W) -> value in [min, max]; the clamp guards against u*W
    // rounding up to W for very wide ranges.
    auto to_value = [&](double fraction) {
        uint64_t off = static_cast<uint64_t>(fraction * w);
        if (off >= width) off = width - 1u;
        return static_cast<int32_t>(static_cast<int64_t>(min_value) + static_cast<int64_t>(off));
    };
    const int64_t n = static_cast<int64_t>(count);

#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t idx = static_cast<uint64_t>(i);
        double f = 0.0;
        switch (distribution) {
            case PCL_DIST_UNIFORM:
                f = uniform01(seed, idx, 0);
                break;
            case PCL_DIST_NORMAL: {
                // Irwin-Hall: sum of 12 U(0,1) ~ N(6, 1), bounded to [0, 12).
                // Mapped onto the range: mean at the centre, sd = W/12, and no
                // clamping is ever needed (support stays inside [min, max]).
                double s = 0.0;
                for (uint32_t d = 0; d < 12; ++d) s += uniform01(seed, idx, d);
                f = s / 12.0;
                break;
            }
            case PCL_DIST_SKEWED: {
                // u^3: density ~ f^(-2/3), piled up at the low end of the range
                // (the first 1/256 of the range receives ~16% of the values).
                const double u = uniform01(seed, idx, 0);
                f = u * u * u;
                break;
            }
            default: {   // PCL_DIST_CONCENTRATED
                // 95% of the values are ONE value (min + floor(W/3)); the other
                // 5% are uniform. Worst case for atomic contention.
                if (uniform01(seed, idx, 0) < 0.95) {
                    out[i] = static_cast<int32_t>(static_cast<int64_t>(min_value) +
                                                  static_cast<int64_t>(width / 3u));
                    continue;
                }
                f = uniform01(seed, idx, 1);
                break;
            }
        }
        out[i] = to_value(f);
    }
    return PCL_OK;
}

PclStatus fill_sort_input(int32_t* out, std::size_t count, int32_t distribution, uint64_t seed) {
    if (distribution < PCL_SORT_UNIFORM || distribution > PCL_SORT_MIXED_SIGN) return PCL_ERR_INVALID_ARGUMENT;
    const int64_t n = static_cast<int64_t>(count);
    auto full_range = [&](int64_t i) {   // uniform over all 2^32 int32 values
        return static_cast<int32_t>(static_cast<uint32_t>(splitmix64(splitmix64(seed) ^ static_cast<uint64_t>(i))));
    };
    switch (distribution) {
        case PCL_SORT_UNIFORM:
        case PCL_SORT_SORTED:
        case PCL_SORT_REVERSE:
        case PCL_SORT_NEARLY_SORTED: {
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; ++i) out[i] = full_range(i);
            if (distribution == PCL_SORT_UNIFORM) break;
            std::sort(out, out + n);
            if (distribution == PCL_SORT_REVERSE) {
                std::reverse(out, out + n);
            } else if (distribution == PCL_SORT_NEARLY_SORTED && n > 1) {
                // 1% of the positions disturbed by deterministic random swaps.
                const int64_t swaps = std::max<int64_t>(1, n / 100);
                for (int64_t k = 0; k < swaps; ++k) {
                    const uint64_t h = splitmix64(splitmix64(seed + 0x5bd1e995u) ^ static_cast<uint64_t>(k));
                    const int64_t a = static_cast<int64_t>(h % static_cast<uint64_t>(n));
                    const int64_t b = static_cast<int64_t>((h >> 32) % static_cast<uint64_t>(n));
                    std::swap(out[a], out[b]);
                }
            }
            break;
        }
        case PCL_SORT_DUPLICATES: {
            // Only 16 distinct values, including both int32 extremes and 0.
            static const int32_t kValues[16] = {
                INT32_MIN, -2000000000, -1000000000, -65536, -1000, -7, -1, 0,
                1, 7, 1000, 65536, 1000000000, 2000000000, INT32_MAX - 1, INT32_MAX};
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; ++i) out[i] = kValues[static_cast<uint32_t>(full_range(i)) & 15u];
            break;
        }
        default: {   // PCL_SORT_MIXED_SIGN: uniform in [-1000000, 1000000]
#pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; ++i)
                out[i] = static_cast<int32_t>(uniform01(seed, static_cast<uint64_t>(i), 0) * 2000001.0) - 1000000;
            break;
        }
    }
    return PCL_OK;
}

void fill_uniform(double* out, std::size_t count, uint64_t seed) {
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<double>(uniform_pm1(seed, static_cast<uint64_t>(i)));
    }
}

}  // namespace pcl
