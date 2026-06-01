// src/dco_dispatch.h
#pragma once
#include <cstddef>
#include "otde.h"
#include "dade.h"

namespace dco {

// MODE:
//  0/1/2/3/4 = ST/DADE/ADSampling/PCA-DADE/...
//  5         = OTDE (SRGW)
static int MODE = 0;

inline void clear() {
    if (MODE == 5) otde::clear_counters();
    else           dade::clear();
}
inline unsigned long long tot_dimension() {
    return (MODE == 5) ? otde::tot_dimension() : dade::tot_dimension;
}
inline unsigned long long tot_full_dist() {
    return (MODE == 5) ? otde::tot_full_dist() : dade::tot_full_dist;
}


inline float dist_comp(float lowerBound,
                       int candidate_id,
                       const void* data_ptr,
                       const void* query_ptr,
                       float res = 0.f,
                       int i = 0)
{
    if (MODE == 5) {
        return otde::dist_comp(lowerBound, candidate_id, query_ptr, res, i);
    } else {
        return dade::dist_comp(lowerBound, data_ptr, query_ptr, res, i);
    }
}

} // namespace dco