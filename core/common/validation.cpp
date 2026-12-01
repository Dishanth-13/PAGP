// validation.cpp - numerical comparison against a trusted reference.
#include "common.h"

#include <cmath>

namespace pcl {

double default_matmul_rel_tol() { return 1e-4; }

// Float32 dot products of length K accumulate rounding error that grows with
// K (roughly like sqrt(K) for random-sign data in [-1, 1)). Different but
// equally valid summation/FMA strategies (CPU vs GPU) therefore differ by a
// small K-dependent absolute amount. 1e-4*sqrt(K) is ~100x the typical
// observed difference while still catching any real indexing/race bug
// (those produce O(1) errors).
double default_matmul_abs_tol(int k) {
    return 1e-4 * std::sqrt(static_cast<double>(k > 0 ? k : 1));
}

ReferenceSum compensated_sum(const double* x, std::size_t n) {
    // Neumaier: like Kahan, but also correct when the next term is larger in
    // magnitude than the running sum. Error ~ 2u|sum| + O(n u^2) sum|x_i|.
    ReferenceSum r;
    double sum = 0.0, comp = 0.0, sum_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        const double t = sum + v;
        if (std::fabs(sum) >= std::fabs(v)) comp += (sum - t) + v;
        else                                comp += (v - t) + sum;
        sum = t;
        sum_abs += std::fabs(v);
    }
    r.sum = sum + comp;
    r.sum_abs = sum_abs;
    return r;
}

double reduction_error_bound(std::size_t n, double sum_abs) {
    if (n <= 1) return 0.0;   // a single term is returned exactly by every method
    const double u  = std::ldexp(1.0, -53);
    const double nd = static_cast<double>(n);
    const double mu = (nd - 1.0) * u;
    const double gamma = mu / (1.0 - mu);        // any-order summation error
    const double ref_err = 2.0 * u + nd * u * u; // Neumaier reference error
    return (gamma + ref_err) * sum_abs;
}

ValidationReport compare_arrays(const float* x, const float* ref,
                                std::size_t count,
                                double rel_tol, double abs_tol) {
    ValidationReport r;
    for (std::size_t i = 0; i < count; ++i) {
        const double xv = static_cast<double>(x[i]);
        const double rv = static_cast<double>(ref[i]);
        const double diff = std::fabs(xv - rv);
        bool bad;
        if (!std::isfinite(xv) || !std::isfinite(rv)) {
            bad = !(std::isfinite(xv) == std::isfinite(rv) && xv == rv);
        } else {
            bad = diff > abs_tol + rel_tol * std::fabs(rv);
            if (diff > r.max_abs_error) r.max_abs_error = diff;
            // Relative error is only meaningful away from zero; near-zero
            // reference values are governed by abs_tol instead.
            if (std::fabs(rv) > abs_tol) {
                const double rel = diff / std::fabs(rv);
                if (rel > r.max_rel_error) r.max_rel_error = rel;
            }
        }
        if (bad) {
            if (r.first_bad < 0) r.first_bad = static_cast<int64_t>(i);
            ++r.mismatches;
        }
    }
    r.valid = (r.mismatches == 0);
    return r;
}

}  // namespace pcl
