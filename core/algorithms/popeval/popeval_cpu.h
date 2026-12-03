// popeval_cpu.h - per-candidate accumulation shared by the CPU modes.
//
// One candidate's contribution over the items [begin, end): 9 floating sums in
// plain double and the two integer counts. GB_k / IOPS_k are updated with
// selects instead of an index into an array, so all accumulators stay in
// registers; adding +0.0 to a sum of non-negative terms never changes it.
#pragma once

#include <cstdint>

#include "popeval.h"

namespace pcl::popeval {

struct CandidateSums {
    double  storage = 0.0, wlat = 0.0, moved = 0.0;
    double  gb0 = 0.0, gb1 = 0.0, gb2 = 0.0;
    double  iops0 = 0.0, iops1 = 0.0, iops2 = 0.0;
    int64_t crit = 0, invalid = 0;
};

inline void accumulate_items(const PclPopEvalTables& t, const uint8_t* x, int64_t begin,
                             int64_t end, CandidateSums& a) {
    const double* cost = t.cost;
    const double* wlat = t.wlat;
    const uint8_t* bad = t.bad;
    const double* size = t.size;
    const double* lam = t.lam;
    const uint8_t* current = t.current;
    for (int64_t i = begin; i < end; ++i) {
        const unsigned k = x[i];
        if (k >= static_cast<unsigned>(kTiers)) { ++a.invalid; continue; }
        const int64_t j = i * kTiers + k;
        const double s = size[i];
        const double l = lam[i];
        a.storage += cost[j];
        a.wlat += wlat[j];
        if (k != current[i]) a.moved += s;
        a.gb0 += k == 0 ? s : 0.0;
        a.gb1 += k == 1 ? s : 0.0;
        a.gb2 += k == 2 ? s : 0.0;
        a.iops0 += k == 0 ? l : 0.0;
        a.iops1 += k == 1 ? l : 0.0;
        a.iops2 += k == 2 ? l : 0.0;
        a.crit += bad[j];
    }
}

// Writes the 11 aggregates in the order of PclPopEvalAggregate.
inline void store_sums(const CandidateSums& a, double* o) {
    o[PCL_AGG_STORAGE] = a.storage;
    o[PCL_AGG_WLAT] = a.wlat;
    o[PCL_AGG_MOVED] = a.moved;
    o[PCL_AGG_GB0] = a.gb0;
    o[PCL_AGG_GB1] = a.gb1;
    o[PCL_AGG_GB2] = a.gb2;
    o[PCL_AGG_IOPS0] = a.iops0;
    o[PCL_AGG_IOPS1] = a.iops1;
    o[PCL_AGG_IOPS2] = a.iops2;
    o[PCL_AGG_CRIT] = static_cast<double>(a.crit);
    o[PCL_AGG_INVALID] = static_cast<double>(a.invalid);
}

// Adds a partial result into the 11 doubles at o (counts are exact in double:
// they never exceed N <= 2^31 - 1).
inline void add_sums(const CandidateSums& a, double* o) {
    o[PCL_AGG_STORAGE] += a.storage;
    o[PCL_AGG_WLAT] += a.wlat;
    o[PCL_AGG_MOVED] += a.moved;
    o[PCL_AGG_GB0] += a.gb0;
    o[PCL_AGG_GB1] += a.gb1;
    o[PCL_AGG_GB2] += a.gb2;
    o[PCL_AGG_IOPS0] += a.iops0;
    o[PCL_AGG_IOPS1] += a.iops1;
    o[PCL_AGG_IOPS2] += a.iops2;
    o[PCL_AGG_CRIT] += static_cast<double>(a.crit);
    o[PCL_AGG_INVALID] += static_cast<double>(a.invalid);
}

}  // namespace pcl::popeval
