// popeval_generate.cpp - deterministic tables and populations for Workload 6.
//
// Realistic tables follow the TierMind model (github.com/Chandan17kota/PAGP_EL,
// tiermind/core/params.py, problem.py, objectives.py). Tier and class
// parameters are copied verbatim from params.py; the latency formula is
// problem.py's latency_matrix. The file population is this project's own
// counter-based simplification of TierMind's workload.py (no sigma/popularity
// copula, Zipf(1)-like rank draw), so it is NOT bit-identical to TierMind.
//
// Exact-integer tables (value_kind = 1) are designed for bit-exact
// validation; see docs/workload6_spec.md for the derivation.
#include "popeval.h"

#include <cmath>
#include <numeric>

namespace pcl::popeval {

namespace {

// ------------------------------------------------- TierMind parameters
struct Tier {
    double price;      // INR / GB / epoch (monthly / 30)
    double read, write, seek, rot, bw;
    double iops;
    double cap_frac;
    bool   hdd;
};

constexpr double kUsdInr = 84.0;
constexpr double per_epoch(double month_inr) { return month_inr / 30.0; }

const Tier kProfiles[2][3] = {
    {   // onprem
        {per_epoch(0.14),  0.08, 0.02, 0, 0,    5000, 600000, 0.05, false},
        {per_epoch(0.086), 0.15, 0.05, 0, 0,     550,  90000, 0.15, false},
        {per_epoch(0.033), 0.10, 0.10, 4, 8.33,  200,    400, 1.50, true},
    },
    {   // cloud
        {per_epoch(0.125 * kUsdInr), 0.25, 0.3, 0, 0,    4000, 256000, 1.0, false},
        {per_epoch(0.08 * kUsdInr),  0.70, 0.9, 0, 0,    2000,  80000, 1.0, false},
        {per_epoch(0.045 * kUsdInr), 0.10, 0.1, 4, 8.33,  500,    500, 1.5, true},
    },
};

struct FileClass {
    double share, sigma_lo, sigma_hi, med_mb, read, seq, io_kb;
    bool   bursty;
};

const FileClass kClasses[6] = {
    {0.05, 0.85, 1.00,    50, 0.70, 0.10,   16, false},   // critical
    {0.20, 0.60, 0.85,     5, 0.80, 0.30,   64, false},   // active
    {0.15, 0.40, 0.70,   500, 0.95, 0.90, 1024, true},    // ml_data
    {0.25, 0.15, 0.40,   100, 0.10, 0.95,  256, false},   // logs
    {0.20, 0.05, 0.30,  1024, 0.98, 0.95, 1024, false},   // media
    {0.15, 0.00, 0.10, 10240, 0.50, 1.00, 1024, false},   // backups
};

// Model (params.py Model)
constexpr double kBeta = 3.0;
constexpr double kTau = 0.8;
constexpr double kLmax = 1.0;
constexpr double kMu = 0.5;
constexpr double kHeadroom = 0.8;
constexpr double kTotalIops = 1000.0;

// Hash streams.
enum : uint64_t {
    S_CLASS = 1, S_SIZE1 = 2, S_SIZE2 = 3, S_SIGMA = 4, S_POP = 5, S_BURST = 6, S_CURRENT = 7,
    X_PERM_COST = 11, X_COST = 12, X_PERM_WLAT = 13, X_WLAT = 14, X_SIZE = 15, X_LAM = 16,
    X_BAD = 17, X_CURRENT = 18,
    P_UNIFORM = 21, P_FLIP = 22, P_ALT = 23, P_START = 24, P_STRIDE = 25, P_VALUE = 26,
};

const uint8_t kPerms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
const uint8_t kInvalidGenes[3] = {3, 7, 255};

struct Neumaier {
    double sum = 0.0, comp = 0.0;
    void add(double v) {
        const double t = sum + v;
        if (std::fabs(sum) >= std::fabs(v)) comp += (sum - t) + v;
        else                                comp += (v - t) + sum;
        sum = t;
    }
    double value() const { return sum + comp; }
};

int pick_class(double u) {
    double acc = 0.0;
    for (int c = 0; c < 6; ++c) {
        acc += kClasses[c].share;
        if (u < acc) return c;
    }
    return 5;   // guards against acc < 1 by rounding
}

void generate_realistic(const PclPopEvalGenSpec& g, double* cost, double* wlat, uint8_t* bad,
                        double* size, double* lam, uint8_t* current, PclPopEvalConstants& c) {
    const int64_t n = g.n_items;
    const Tier* tiers = kProfiles[g.profile];
    const uint64_t seed = g.seed;

    // Pass 1: sizes and raw popularity (stored in lam) and its total.
    // Pass 2 recomputes each item's class from the same hash, so no class
    // array is needed.
    Neumaier sum_q;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t ii = static_cast<uint64_t>(i);
        const FileClass& fc = kClasses[pick_class(unit_closed_open(hash3(seed, S_CLASS, ii)))];
        const double z = box_muller(hash3(seed, S_SIZE1, ii), hash3(seed, S_SIZE2, ii));
        size[i] = std::exp(std::log(fc.med_mb) + 0.8 * z) / 1024.0;   // GB
        // Zipf(1)-like popularity: 1 / rank for a uniformly drawn rank in [1, N].
        double q = 1.0 / (1.0 + std::floor(unit_closed_open(hash3(seed, S_POP, ii)) *
                                           static_cast<double>(n)));
        if (fc.bursty)
            q *= unit_closed_open(hash3(seed, S_BURST, ii)) < 0.3 ? 3.0 : 1.0 / 7.0;
        lam[i] = q;
        sum_q.add(q);
    }
    const double total_q = sum_q.value();

    Neumaier total_size, sum_w, base_cost;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t ii = static_cast<uint64_t>(i);
        const FileClass& fc = kClasses[pick_class(unit_closed_open(hash3(seed, S_CLASS, ii)))];
        const double sigma = fc.sigma_lo + (fc.sigma_hi - fc.sigma_lo) *
                                               unit_closed_open(hash3(seed, S_SIGMA, ii));
        lam[i] = lam[i] / total_q * kTotalIops;
        const double w = (1.0 + kBeta * sigma) * lam[i];
        const bool crit = sigma >= kTau;
        current[i] = static_cast<uint8_t>(hash3(seed, S_CURRENT, ii) % 3u);
        for (int k = 0; k < kTiers; ++k) {
            const Tier& t = tiers[k];
            double L = fc.read * t.read + (1.0 - fc.read) * t.write;
            if (t.hdd) L += (1.0 - fc.seq) * (t.seek + t.rot / 2.0);
            L += (fc.io_kb / 1024.0 / t.bw) * 1000.0;
            const int64_t j = i * kTiers + k;
            cost[j] = t.price * size[i];
            wlat[j] = w * L;
            bad[j]  = (crit && L > kLmax) ? 1 : 0;
        }
        total_size.add(size[i]);
        sum_w.add(w);
        base_cost.add(cost[i * kTiers + current[i]]);
    }
    const double total = total_size.value();
    c.mu = kMu;
    c.sum_w = sum_w.value();
    for (int k = 0; k < kTiers; ++k) {
        c.capacity[k] = tiers[k].cap_frac * total;
        c.iops_limit[k] = kHeadroom * tiers[k].iops;
    }
    c.budget = (1.0 + g.budget_phi) * base_cost.value();
    c.mig_budget = g.mig_frac * total;
}

void generate_exact(const PclPopEvalGenSpec& g, double* cost, double* wlat, uint8_t* bad,
                    double* size, double* lam, uint8_t* current, PclPopEvalConstants& c) {
    const int64_t n = g.n_items;
    const uint64_t seed = g.seed;
    // Integer sums (each <= 2^31 * 786432 < 2^51) are exact in double.
    double total_size = 0.0, total_lam = 0.0, base_cost = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const uint64_t ii = static_cast<uint64_t>(i);
        const uint8_t* pc = kPerms[hash3(seed, X_PERM_COST, ii) % 6u];
        const uint8_t* pw = kPerms[hash3(seed, X_PERM_WLAT, ii) % 6u];
        const double bc = static_cast<double>(hash3(seed, X_COST, ii) & 0x3FFFFu);   // < 2^18
        const double bw = static_cast<double>(hash3(seed, X_WLAT, ii) & 0x3FFFFu);
        const uint64_t hb = hash3(seed, X_BAD, ii);
        for (int k = 0; k < kTiers; ++k) {
            const int64_t j = i * kTiers + k;
            cost[j] = 1.0 + 3.0 * bc + pc[k];   // [1, 786432], distinct per tier
            wlat[j] = 1.0 + 3.0 * bw + pw[k];
            bad[j]  = static_cast<uint8_t>((hb >> k) & 1u);
        }
        size[i] = 1.0 + static_cast<double>(hash3(seed, X_SIZE, ii) & 0xFFFFu);   // [1, 65536]
        lam[i]  = 1.0 + static_cast<double>(hash3(seed, X_LAM, ii) & 0xFFFFu);
        current[i] = static_cast<uint8_t>(hash3(seed, X_CURRENT, ii) % 3u);
        total_size += size[i];
        total_lam += lam[i];
        base_cost += cost[i * kTiers + current[i]];
    }
    c.mu = 1.0;
    c.sum_w = static_cast<double>(n);
    for (int k = 0; k < kTiers; ++k) {
        c.capacity[k] = total_size;
        c.iops_limit[k] = total_lam;
    }
    c.budget = std::ceil((1.0 + g.budget_phi) * base_cost);
    c.mig_budget = std::floor(g.mig_frac * total_size);
}

uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0) { const uint64_t t = a % b; a = b; b = t; }
    return a;
}

}  // namespace

PclStatus generate_tables(const PclPopEvalGenSpec& g, double* cost, double* wlat, uint8_t* bad,
                          double* size, double* lam, uint8_t* current,
                          PclPopEvalConstants& constants, std::string& error) {
    PclStatus s = check_n_items(g.n_items, error);
    if (s != PCL_OK) return s;
    if (g.profile != PCL_POPEVAL_PROFILE_ONPREM && g.profile != PCL_POPEVAL_PROFILE_CLOUD) {
        error = "profile must be 0 (onprem) or 1 (cloud)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (g.value_kind != PCL_POPEVAL_VALUES_REALISTIC && g.value_kind != PCL_POPEVAL_VALUES_EXACT) {
        error = "value_kind must be 0 (realistic) or 1 (exact-integer)";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(g.budget_phi) || g.budget_phi < 0.0) {
        error = "budget_phi must be finite and >= 0";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (!std::isfinite(g.mig_frac) || g.mig_frac < 0.0) {
        error = "mig_frac must be finite and >= 0";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    for (int32_t r : g.reserved) {
        if (r != 0) { error = "reserved fields must be zero"; return PCL_ERR_INVALID_ARGUMENT; }
    }
    if (!cost || !wlat || !bad || !size || !lam || !current) {
        error = "null output pointer";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    PclPopEvalConstants c{};
    if (g.value_kind == PCL_POPEVAL_VALUES_EXACT)
        generate_exact(g, cost, wlat, bad, size, lam, current, c);
    else
        generate_realistic(g, cost, wlat, bad, size, lam, current, c);
    // The generated constants must satisfy the same rules as caller-supplied
    // ones (e.g. budget > 0); a violation would be a generator bug.
    s = validate_constants(&c, error);
    if (s != PCL_OK) {
        error = "generator produced invalid constants: " + error;
        return PCL_ERR_INTERNAL;
    }
    constants = c;
    return PCL_OK;
}

PclStatus generate_population(int64_t n_items, const uint8_t* current, int32_t population,
                              int32_t kind, double param, int32_t invalid_per_candidate,
                              uint64_t seed, uint8_t* genes, std::string& error) {
    PclStatus s = check_n_items(n_items, error);
    if (s != PCL_OK) return s;
    s = check_population(population, n_items, error);
    if (s != PCL_OK) return s;
    if (kind < PCL_POPEVAL_POP_UNIFORM || kind > PCL_POPEVAL_POP_SINGLE_TIER) {
        error = "unknown population kind " + std::to_string(kind);
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (kind == PCL_POPEVAL_POP_NEAR_CURRENT) {
        if (!(param >= 0.0 && param <= 1.0)) {
            error = "NEAR_CURRENT flip probability must be in [0, 1]";
            return PCL_ERR_INVALID_ARGUMENT;
        }
        if (current == nullptr) { error = "NEAR_CURRENT needs tables->current"; return PCL_ERR_INVALID_ARGUMENT; }
        for (int64_t i = 0; i < n_items; ++i) {
            if (current[i] > 2) {
                error = "current[" + std::to_string(i) + "] must be 0, 1 or 2";
                return PCL_ERR_INVALID_ARGUMENT;
            }
        }
    } else if (param != 0.0) {
        error = "param must be 0 for population kinds other than NEAR_CURRENT";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (invalid_per_candidate < 0 || invalid_per_candidate > n_items) {
        error = "invalid_per_candidate must be in [0, n_items]";
        return PCL_ERR_INVALID_ARGUMENT;
    }
    if (population == 0) return PCL_OK;
    if (genes == nullptr) { error = "null genes pointer"; return PCL_ERR_INVALID_ARGUMENT; }

    const uint64_t n = static_cast<uint64_t>(n_items);
    for (int32_t p = 0; p < population; ++p) {
        uint8_t* x = genes + static_cast<int64_t>(p) * n_items;
        const uint64_t row = static_cast<uint64_t>(p) * n;
        for (uint64_t i = 0; i < n; ++i) {
            switch (kind) {
                case PCL_POPEVAL_POP_UNIFORM:
                    x[i] = static_cast<uint8_t>(hash3(seed, P_UNIFORM, row + i) % 3u);
                    break;
                case PCL_POPEVAL_POP_NEAR_CURRENT: {
                    const uint8_t cur = current[i];
                    if (unit_closed_open(hash3(seed, P_FLIP, row + i)) < param) {
                        // One of the two other tiers, chosen uniformly.
                        const unsigned step = 1u + static_cast<unsigned>(hash3(seed, P_ALT, row + i) & 1u);
                        x[i] = static_cast<uint8_t>((cur + step) % 3u);
                    } else {
                        x[i] = cur;
                    }
                    break;
                }
                default:   // SINGLE_TIER
                    x[i] = static_cast<uint8_t>(p % 3);
                    break;
            }
        }
        if (invalid_per_candidate > 0) {
            // Distinct positions: start + j*stride (mod N) with gcd(stride, N) = 1.
            const uint64_t pp = static_cast<uint64_t>(p);
            const uint64_t start = hash3(seed, P_START, pp) % n;
            uint64_t stride = 1;
            if (n > 1) {
                stride = 1 + hash3(seed, P_STRIDE, pp) % (n - 1);
                while (gcd_u64(stride, n) != 1) stride = stride % (n - 1) + 1;
            }
            for (int32_t j = 0; j < invalid_per_candidate; ++j) {
                const uint64_t pos = (start + static_cast<uint64_t>(j) * stride) % n;
                x[pos] = kInvalidGenes[hash3(seed, P_VALUE, row + pos) % 3u];
            }
        }
    }
    return PCL_OK;
}

}  // namespace pcl::popeval
