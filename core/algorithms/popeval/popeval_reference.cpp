// popeval_reference.cpp - input validation, exact-integer qualification, the
// trusted sequential reference and the host-side derivation of F and G.
#include "popeval.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "common.h"

namespace pcl::popeval {

namespace {

const double kTwo53 = 9007199254740992.0;   // 2^53

// Neumaier compensated accumulator (same algorithm as compensated_sum()).
struct Neumaier {
    double sum = 0.0;
    double comp = 0.0;
    void add(double v) {
        const double t = sum + v;
        if (std::fabs(sum) >= std::fabs(v)) comp += (sum - t) + v;
        else                                comp += (v - t) + sum;
        sum = t;
    }
    double value() const { return sum + comp; }
};

bool bad_value(double v) { return !std::isfinite(v) || v < 0.0; }

std::string at(const char* name, int64_t idx) {
    return std::string(name) + "[" + std::to_string(idx) + "]";
}

}  // namespace

PclStatus check_n_items(int64_t n_items, std::string& error) {
    if (n_items < 1 || n_items > PCL_POPEVAL_MAX_ITEMS) {
        error = "n_items must be in [1, 2^31-1] (got " + std::to_string(n_items) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

PclStatus check_population(int32_t population, int64_t n_items, std::string& error) {
    if (population < 0 || population > PCL_POPEVAL_MAX_POPULATION) {
        error = "population must be in [0, 65535] (got " + std::to_string(population) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    // n_items <= 2^31-1 and population <= 65535, so the product fits int64.
    if (static_cast<int64_t>(population) * n_items > PCL_POPEVAL_MAX_CELLS) {
        error = "population * n_items must be <= 2^31-1 (got " + std::to_string(population) +
                " * " + std::to_string(n_items) + ")";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

PclStatus validate_tables(const PclPopEvalTables* t, std::string& error) {
    if (t == nullptr) { error = "null tables"; return PCL_ERR_INVALID_ARGUMENT; }
    PclStatus s = check_n_items(t->n_items, error);
    if (s != PCL_OK) return s;
    if (!t->cost || !t->wlat || !t->bad || !t->size || !t->lam || !t->current) {
        error = "null table pointer";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    const int64_t n = t->n_items;
    for (int64_t i = 0; i < n; ++i) {
        for (int k = 0; k < kTiers; ++k) {
            const int64_t j = i * kTiers + k;
            if (bad_value(t->cost[j])) { error = at("cost", j) + " must be finite and >= 0"; return PCL_ERR_INVALID_ARGUMENT; }
            if (bad_value(t->wlat[j])) { error = at("wlat", j) + " must be finite and >= 0"; return PCL_ERR_INVALID_ARGUMENT; }
            if (t->bad[j] > 1)         { error = at("bad", j) + " must be 0 or 1"; return PCL_ERR_INVALID_ARGUMENT; }
        }
        if (bad_value(t->size[i])) { error = at("size", i) + " must be finite and >= 0"; return PCL_ERR_INVALID_ARGUMENT; }
        if (bad_value(t->lam[i]))  { error = at("lam", i) + " must be finite and >= 0"; return PCL_ERR_INVALID_ARGUMENT; }
        if (t->current[i] > 2)     { error = at("current", i) + " must be 0, 1 or 2"; return PCL_ERR_INVALID_ARGUMENT; }
    }
    return PCL_OK;
}

PclStatus validate_constants(const PclPopEvalConstants* c, std::string& error) {
    if (c == nullptr) { error = "null constants"; return PCL_ERR_INVALID_ARGUMENT; }
    auto fail = [&](const std::string& what) { error = what; return PCL_ERR_INVALID_ARGUMENT; };
    if (std::isnan(c->budget) || !(c->budget > 0.0))
        return fail("budget must be > 0 or +inf");
    if (std::isnan(c->mig_budget) || !(c->mig_budget >= 0.0))
        return fail("mig_budget must be >= 0 or +inf");
    if (!std::isfinite(c->mu) || c->mu < 0.0) return fail("mu must be finite and >= 0");
    if (!std::isfinite(c->sum_w) || !(c->sum_w > 0.0)) return fail("sum_w must be finite and > 0");
    for (int k = 0; k < kTiers; ++k) {
        if (!std::isfinite(c->capacity[k]) || !(c->capacity[k] > 0.0))
            return fail("capacity[" + std::to_string(k) + "] must be finite and > 0");
        if (!std::isfinite(c->iops_limit[k]) || !(c->iops_limit[k] > 0.0))
            return fail("iops_limit[" + std::to_string(k) + "] must be finite and > 0");
    }
    return PCL_OK;
}

PclStatus check_exact_qualifies(const PclPopEvalTables& t, std::string& error) {
    // Largest possible term of each floating aggregate, summed over items:
    //   STORAGE: max_k cost, WLAT: max_k wlat, MOVED and GB_k: size,
    //   IOPS_k: lam. Accumulated in uint64 (each term <= 2^53 is checked
    //   first, so the running sums cannot overflow before exceeding 2^53).
    const uint64_t limit = 1ull << 53;
    uint64_t s_cost = 0, s_wlat = 0, s_size = 0, s_lam = 0;
    auto integral = [&](double v, const char* name, int64_t idx) {
        if (!(v >= 0.0) || v > kTwo53 || std::floor(v) != v) {
            error = "exact validation requires integer-valued tables <= 2^53: " + at(name, idx) +
                    " = " + std::to_string(v);
            return false;
        }
        return true;
    };
    auto add = [&](uint64_t& acc, double v, const char* what) {
        acc += static_cast<uint64_t>(v);
        if (acc > limit) {
            error = std::string("exact validation requires every aggregate to stay <= 2^53; the ") +
                    what + " terms exceed it";
            return false;
        }
        return true;
    };
    for (int64_t i = 0; i < t.n_items; ++i) {
        double mc = 0.0, mw = 0.0;
        for (int k = 0; k < kTiers; ++k) {
            const int64_t j = i * kTiers + k;
            if (!integral(t.cost[j], "cost", j) || !integral(t.wlat[j], "wlat", j))
                return PCL_ERR_INVALID_ARGUMENT;
            mc = std::fmax(mc, t.cost[j]);
            mw = std::fmax(mw, t.wlat[j]);
        }
        if (!integral(t.size[i], "size", i) || !integral(t.lam[i], "lam", i))
            return PCL_ERR_INVALID_ARGUMENT;
        if (!add(s_cost, mc, "STORAGE") || !add(s_wlat, mw, "WLAT") ||
            !add(s_size, t.size[i], "MOVED/GB") || !add(s_lam, t.lam[i], "IOPS"))
            return PCL_ERR_INVALID_ARGUMENT;
    }
    return PCL_OK;
}

void reference(const PclPopEvalTables& t, const uint8_t* genes, int32_t population, double* out) {
    const int64_t n = t.n_items;
    for (int32_t p = 0; p < population; ++p) {
        const uint8_t* x = genes + static_cast<int64_t>(p) * n;
        Neumaier storage, wlat, moved, gb[kTiers], iops[kTiers];
        int64_t crit = 0, invalid = 0;
        for (int64_t i = 0; i < n; ++i) {
            const unsigned k = x[i];
            if (k >= static_cast<unsigned>(kTiers)) { ++invalid; continue; }
            const int64_t j = i * kTiers + k;
            storage.add(t.cost[j]);
            wlat.add(t.wlat[j]);
            if (k != t.current[i]) moved.add(t.size[i]);
            gb[k].add(t.size[i]);
            iops[k].add(t.lam[i]);
            crit += t.bad[j];
        }
        double* o = out + static_cast<int64_t>(p) * kAgg;
        o[PCL_AGG_STORAGE] = storage.value();
        o[PCL_AGG_WLAT]    = wlat.value();
        o[PCL_AGG_MOVED]   = moved.value();
        for (int k = 0; k < kTiers; ++k) {
            o[PCL_AGG_GB0 + k]   = gb[k].value();
            o[PCL_AGG_IOPS0 + k] = iops[k].value();
        }
        o[PCL_AGG_CRIT]    = static_cast<double>(crit);
        o[PCL_AGG_INVALID] = static_cast<double>(invalid);
    }
}

void derive(const PclPopEvalConstants& c, const double* agg, int32_t population,
            double* F, double* G) {
    for (int32_t p = 0; p < population; ++p) {
        const double* a = agg + static_cast<int64_t>(p) * kAgg;
        double* f = F + static_cast<int64_t>(p) * kObj;
        double* g = G + static_cast<int64_t>(p) * kCon;
        f[0] = a[PCL_AGG_STORAGE] + c.mu * a[PCL_AGG_MOVED];
        f[1] = a[PCL_AGG_WLAT] / c.sum_w;
        f[2] = a[PCL_AGG_MOVED];
        g[0] = std::isfinite(c.budget) ? (a[PCL_AGG_STORAGE] - c.budget) / c.budget : -1.0;
        for (int k = 0; k < kTiers; ++k) {
            g[1 + k] = (a[PCL_AGG_GB0 + k] - c.capacity[k]) / std::fmax(c.capacity[k], 1e-12);
            g[4 + k] = (a[PCL_AGG_IOPS0 + k] - c.iops_limit[k]) / std::fmax(c.iops_limit[k], 1e-12);
        }
        g[7] = a[PCL_AGG_CRIT];
        g[8] = std::isfinite(c.mig_budget)
                   ? (a[PCL_AGG_MOVED] - c.mig_budget) / std::fmax(c.mig_budget, 1e-9)
                   : -1.0;
        g[9] = a[PCL_AGG_INVALID];
    }
}

const char* aggregate_name(int a) {
    static const char* const kNames[kAgg] = {"STORAGE", "WLAT", "MOVED", "GB0", "GB1", "GB2",
                                             "IOPS0", "IOPS1", "IOPS2", "CRIT", "INVALID"};
    return (a >= 0 && a < kAgg) ? kNames[a] : "?";
}

Comparison compare_aggregates(const double* got, const double* ref, int32_t population,
                              int64_t n_items, bool exact) {
    Comparison c;
    const std::size_t n = static_cast<std::size_t>(n_items);
    for (int32_t p = 0; p < population; ++p) {
        for (int a = 0; a < kAgg; ++a) {
            const int64_t idx = static_cast<int64_t>(p) * kAgg + a;
            const double g = got[idx];
            const double r = ref[idx];
            bool ok;
            if (exact) {
                uint64_t gb = 0, rb = 0;
                std::memcpy(&gb, &g, sizeof(gb));
                std::memcpy(&rb, &r, sizeof(rb));
                ok = gb == rb;
            } else if (!std::isfinite(g) || !std::isfinite(r)) {
                ok = false;
                c.max_error_ratio = std::numeric_limits<double>::infinity();
            } else if (a == PCL_AGG_CRIT || a == PCL_AGG_INVALID) {
                ok = g == r;
            } else {
                const double d = std::fabs(g - r);
                const double bound = reduction_error_bound(n, std::fabs(r));
                const double ratio = bound > 0.0 ? d / bound
                                                 : (d > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
                if (ratio > c.max_error_ratio) c.max_error_ratio = ratio;
                ok = d <= bound;
            }
            if (!ok) {
                if (c.valid) { c.first_candidate = p; c.first_aggregate = a; }
                c.valid = false;
                ++c.mismatches;
            }
        }
    }
    return c;
}

}  // namespace pcl::popeval
