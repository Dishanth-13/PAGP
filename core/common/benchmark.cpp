// benchmark.cpp - timing statistics shared by every execution mode.
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace pcl {

PclTimingStats empty_stats() {
    PclTimingStats s;
    std::memset(&s, 0, sizeof(s));
    return s;
}

PclTimingStats compute_stats(const std::vector<double>& samples_ms) {
    PclTimingStats s = empty_stats();
    if (samples_ms.empty()) return s;

    std::vector<double> v(samples_ms);
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();

    s.samples   = static_cast<int32_t>(n);
    s.min_ms    = v.front();
    s.max_ms    = v.back();
    s.median_ms = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    s.mean_ms   = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(n);

    if (n > 1) {
        double ss = 0.0;
        for (double x : v) ss += (x - s.mean_ms) * (x - s.mean_ms);
        s.stddev_ms = std::sqrt(ss / static_cast<double>(n - 1));
    }
    return s;
}

PclTimingQuartiles compute_quartiles(const std::vector<double>& samples_ms) {
    PclTimingQuartiles q;
    std::memset(&q, 0, sizeof(q));
    if (samples_ms.empty()) return q;

    std::vector<double> v(samples_ms);
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    auto at = [&](double p) {
        const double h = static_cast<double>(n - 1) * p;
        const std::size_t lo = static_cast<std::size_t>(std::floor(h));
        const std::size_t hi = std::min(lo + 1, n - 1);
        return v[lo] + (h - static_cast<double>(lo)) * (v[hi] - v[lo]);
    };
    q.samples = static_cast<int32_t>(n);
    q.q1_ms   = at(0.25);
    q.q3_ms   = at(0.75);
    q.iqr_ms  = q.q3_ms - q.q1_ms;
    q.valid   = n >= static_cast<std::size_t>(kMinQuartileSamples) ? 1 : 0;
    return q;
}

PclTimingStats gpu_stats(const std::vector<GpuRunTimes>& runs, float GpuRunTimes::*field) {
    std::vector<double> v;
    v.reserve(runs.size());
    for (const auto& t : runs) v.push_back(static_cast<double>(t.*field));
    return compute_stats(v);
}

void copy_message(char* dst, std::size_t dst_len, const std::string& src) {
    if (dst == nullptr || dst_len == 0) return;
    const std::size_t n = std::min(dst_len - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

}  // namespace pcl
