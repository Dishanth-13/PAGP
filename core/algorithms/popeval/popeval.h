// popeval.h - Workload 6: population fitness evaluation (internal interface).
//
// Model adapted from TierMind-GPU (github.com/Chandan17kota/PAGP_EL): N items
// placed on K = 3 storage tiers, a population of P candidate placements, and
// 11 raw aggregates per candidate (see pcl_api.h and docs/workload6_spec.md).
//
// Contents: input validation, spec resolution, memory estimation,
// deterministic generators, the compensated sequential reference, the
// host-side derivation of objectives / constraints, the aggregate comparator
// and the CPU execution modes (sequential, OpenMP). The CUDA modes are
// declared in popeval_cuda.h.
#pragma once

#include <cmath>
#include <cstdint>
#include <string>

#include "pcl_api.h"
#include "splitmix.h"

namespace pcl::popeval {

constexpr int kTiers = PCL_POPEVAL_TIERS;
constexpr int kAgg   = PCL_POPEVAL_NUM_AGG;
constexpr int kObj   = PCL_POPEVAL_NUM_OBJ;
constexpr int kCon   = PCL_POPEVAL_NUM_CON;

// Bytes per item of the input tables: cost 3*8 + wlat 3*8 + bad 3 + size 8 +
// lam 8 + current 1 = 68 (SoA); the AoS device record is padded to 72.
constexpr uint64_t kTableBytesPerItem = 68;
constexpr uint64_t kAosBytesPerItem   = 72;
constexpr uint64_t kAggBytes          = 8u * kAgg;   // one candidate's aggregates

// Provisional mode defaults (docs/workload6_spec.md, D8). Mode 3 values are
// provisional until frozen by the E3 ablation.
constexpr int32_t kDefaultBlock = 256;
constexpr int32_t kAutoGridBlocksPerSm = 4;

// ------------------------------------------------------------ validation
PclStatus check_n_items(int64_t n_items, std::string& error);
// 0 <= P <= 65535 and P * N <= 2^31 - 1.
PclStatus check_population(int32_t population, int64_t n_items, std::string& error);
// Pointers, n_items and every table value (finite, >= 0, bad in {0,1},
// current in {0,1,2}). O(N).
PclStatus validate_tables(const PclPopEvalTables* t, std::string& error);
PclStatus validate_constants(const PclPopEvalConstants* c, std::string& error);
// Exact-integer qualification: every cost / wlat / size / lam value is an
// integer <= 2^53 and, for every aggregate, the sum over items of the largest
// possible term is <= 2^53. Then every partial sum in ANY order is an integer
// <= 2^53 and therefore exact in double. Returns INVALID_ARGUMENT otherwise.
PclStatus check_exact_qualifies(const PclPopEvalTables& t, std::string& error);

// ------------------------------------------------------- spec / resources
struct DeviceQuery {
    bool    available = false;
    int32_t multiprocessors = 0;
    int64_t free_bytes = -1;
};
// Queries CUDA device 0 (count, SM count, free memory). CUDA_UNAVAILABLE if
// there is no usable device.
PclStatus query_device(DeviceQuery& q, std::string& error);

// Applies the mode's defaults and validates every field (see PclPopEvalSpec).
// multiprocessors is only used for the automatic grid of CUDA modes.
PclStatus resolve_spec(int32_t mode, const PclPopEvalSpec& in, int64_t n_items,
                       int32_t multiprocessors, PclPopEvalSpec& out, std::string& error);

// Pure, overflow-checked byte arithmetic of PclPopEvalMemory (the *_available
// and *_ok fields are left to the caller). threads >= 1 is the OpenMP thread
// count used for item-parallel partials.
PclStatus estimate_memory(int32_t mode, int64_t n_items, const PclPopEvalSpec& resolved,
                          int32_t threads, bool include_caller_buffers,
                          PclPopEvalMemory& out, std::string& error);

// floor(0.8 * avail) and floor(0.9 * avail) without overflow.
inline int64_t host_limit(int64_t avail) { return avail / 5 * 4 + (avail % 5) * 4 / 5; }
inline int64_t device_limit(int64_t avail) { return avail / 10 * 9 + (avail % 10) * 9 / 10; }

// ------------------------------------------------------------ generators
// Counter-based hash of (seed, stream, index): independent of thread count.
inline uint64_t hash3(uint64_t seed, uint64_t stream, uint64_t index) {
    return splitmix64_mix(splitmix64_mix(splitmix64_mix(seed) ^ stream) ^ index);
}
// 53-bit uniform in [0, 1).
inline double unit_closed_open(uint64_t h) {
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}
// Uniform in (0, 1]: safe as the argument of log().
inline double unit_open_closed(uint64_t h) { return 1.0 - unit_closed_open(h); }
// Standard normal from two hashes (Box-Muller, cosine branch). The first
// uniform is taken from (0, 1], so log() never sees 0.
inline double box_muller(uint64_t h1, uint64_t h2) {
    const double u1 = unit_open_closed(h1);
    const double u2 = unit_closed_open(h2);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

PclStatus generate_tables(const PclPopEvalGenSpec& g, double* cost, double* wlat, uint8_t* bad,
                          double* size, double* lam, uint8_t* current,
                          PclPopEvalConstants& constants, std::string& error);

PclStatus generate_population(int64_t n_items, const uint8_t* current, int32_t population,
                              int32_t kind, double param, int32_t invalid_per_candidate,
                              uint64_t seed, uint8_t* genes, std::string& error);

// ------------------------------------------------------------- reference
// Sequential, Neumaier-compensated per-aggregate sums; CRIT / INVALID counted
// in int64. Inputs must already be validated. out: P * 11 doubles.
void reference(const PclPopEvalTables& t, const uint8_t* genes, int32_t population, double* out);

// --------------------------------------------------------------- derive
// F: P * 3, G: P * 10 (formulas in pcl_api.h). Constants must be validated.
void derive(const PclPopEvalConstants& c, const double* agg, int32_t population,
            double* F, double* G);

// ----------------------------------------------------------- comparator
// Validation rule of docs/workload6_spec.md section 3:
//   exact: the uint64 bit patterns of all 11 aggregates are equal;
//   bound: CRIT / INVALID equal, every floating aggregate finite and within
//          reduction_error_bound(N, |ref|) (all terms are >= 0, so |ref| is
//          the sum of the absolute values of the terms).
struct Comparison {
    bool    valid = true;
    int64_t mismatches = 0;
    int32_t first_candidate = -1;
    int32_t first_aggregate = -1;
    double  max_error_ratio = 0.0;   // max |got - ref| / bound (bound mode)
};
Comparison compare_aggregates(const double* got, const double* ref, int32_t population,
                              int64_t n_items, bool exact);
const char* aggregate_name(int a);

// ------------------------------------------------------------ CPU modes
// Plain double accumulation per candidate, integer counts for CRIT / INVALID.
// Inputs must already be validated. out: P * 11 doubles.
void evaluate_sequential(const PclPopEvalTables& t, const uint8_t* genes, int32_t population,
                         double* out);

// Item-parallel strategy: items are processed in fixed chunks of this many
// items (an internal constant, not an API setting).
constexpr int64_t kOmpItemChunk = 4096;

// OpenMP evaluation. strategy: 1 population-parallel, 2 item-parallel;
// schedule: 1 static, 2 dynamic (resolved spec values). `workspace` must hold
// threads * P * 11 doubles for the item-parallel strategy (unused otherwise).
// Returns PCL_ERR_OPENMP_UNAVAILABLE in a build without OpenMP (never runs
// serially instead).
PclStatus evaluate_openmp(const PclPopEvalTables& t, const uint8_t* genes, int32_t population,
                          int32_t strategy, int32_t schedule, int32_t threads, double* workspace,
                          double* out, int32_t* threads_used);

}  // namespace pcl::popeval
