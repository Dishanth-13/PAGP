// popeval_pack.cpp - host-side preparation of the CUDA inputs (untimed).
#include "popeval_cuda.h"

#include <cstring>

namespace pcl::popeval {

void pack_aos(const PclPopEvalTables& t, AosItem* out) {
    for (int64_t i = 0; i < t.n_items; ++i) {
        AosItem& a = out[i];
        for (int k = 0; k < kTiers; ++k) {
            a.cost[k] = t.cost[i * kTiers + k];
            a.wlat[k] = t.wlat[i * kTiers + k];
            a.bad[k] = t.bad[i * kTiers + k];
        }
        a.size = t.size[i];
        a.lam = t.lam[i];
        a.current = t.current[i];
        std::memset(a.pad, 0, sizeof(a.pad));
    }
}

void widen_genes(const uint8_t* genes, int64_t count, int32_t* out) {
    for (int64_t j = 0; j < count; ++j) out[j] = genes[j];
}

}  // namespace pcl::popeval
