#pragma once
#include <vector>
#include <cstddef>
#include <cmath>
#include <cstdio>

namespace otde {

constexpr int BLOCK_SIZE = 16;

enum CompMode {
    MODE_PURE    = 0,
    MODE_CASCADE = 1,
    MODE_APPROX  = 2,
};

static CompMode WORK_MODE = MODE_CASCADE;

inline void set_mode(CompMode m) { WORK_MODE = m; }
inline CompMode get_mode() { return WORK_MODE; }

static const float* BASE_PTR  = nullptr;
static const float* QUERY_PTR = nullptr;
static int   D_FULL = 0;
static int   D_HALF = 0;
static size_t N_BASE = 0, N_QUERY = 0;

static float MULT_HALF = 1.f;
static float MULT_FULL = 1.f;
static bool  USE_EPS_HALF = false;
static bool  USE_EPS_FULL = false;

static int CURRENT_QID = -1;
static bool LAST_PASSED = false;
static float LAST_PROJ_DIST = 0.f;

static std::vector<int> DIMS;

static unsigned long long _tot_dim = 0;
static unsigned long long _tot_full = 0;

inline void clear_counters() {
    _tot_dim = 0; _tot_full = 0; LAST_PASSED = false; LAST_PROJ_DIST = 0.f;
}
inline unsigned long long tot_dimension() { return _tot_dim; }
inline unsigned long long tot_full_dist() { return _tot_full; }
inline void inc_full() { _tot_full++; }
inline bool last_passed() { return LAST_PASSED; }
inline float last_proj_dist() { return LAST_PROJ_DIST; }

inline void bind_single(int d_full,
                        const float* base_ptr,
                        const float* query_ptr,
                        size_t n_base, size_t n_query,
                        float eps_half, float eps_full,
                        int d_half_override = -1) {
    D_FULL = d_full;
    D_HALF = (d_half_override > 0) ? d_half_override : (d_full / 2);
    if (D_HALF <= 0 || D_HALF > D_FULL) {
        fprintf(stderr, "otde::bind_single: bad d_half=%d (d_full=%d)\n",
                D_HALF, D_FULL);
        D_HALF = d_full / 2;
    }
    BASE_PTR = base_ptr;
    QUERY_PTR = query_ptr;
    N_BASE = n_base;
    N_QUERY = n_query;
    CURRENT_QID = -1;

    MULT_HALF = 1.f + eps_half;
    MULT_FULL = 1.f + eps_full;
    USE_EPS_HALF = (eps_half >= 0.f);
    USE_EPS_FULL = (eps_full >= 0.f);

    DIMS.clear();
    DIMS.push_back(D_HALF);
    DIMS.push_back(D_FULL);
}

inline void set_epsilons(float eps_half, float eps_full) {
    MULT_HALF = 1.f + eps_half;
    MULT_FULL = 1.f + eps_full;
    USE_EPS_HALF = (eps_half >= 0.f);
    USE_EPS_FULL = (eps_full >= 0.f);
}

inline void set_epsilons(const std::vector<float>& eps) {
    if (eps.size() >= 2) {
        set_epsilons(eps[0], eps[1]);
    } else if (eps.size() == 1) {
        set_epsilons(eps[0], eps[0]);
    } else {
        USE_EPS_HALF = USE_EPS_FULL = false;
        MULT_HALF = MULT_FULL = 1.f;
    }
}

inline void set_current_query(int qid) { CURRENT_QID = qid; }

static inline float partial_l2_early_exit(const float* q, const float* x,
                                          int start, int end,
                                          float thresh_sq,
                                          float init_acc) {
    float acc = init_acc;
    int i = start;

    const int aligned_end = start + ((end - start) / BLOCK_SIZE) * BLOCK_SIZE;
    for (; i < aligned_end; i += BLOCK_SIZE) {
        float block_acc = 0.f;
        #pragma GCC ivdep
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            float t = q[i + j] - x[i + j];
            block_acc += t * t;
        }
        acc += block_acc;
        if (acc >= thresh_sq) {
            return acc;
        }
    }

    for (; i < end; ++i) {
        float t = q[i] - x[i];
        acc += t * t;
    }
    return acc;
}

inline float dist_comp(float lowerBound, int candidate_id,
                       const void*,
                       float = 0.f, int = 0) {
    LAST_PASSED = false;

    if (CURRENT_QID < 0) {
        fprintf(stderr, "otde: CURRENT_QID not set!\n");
        return -1.f;
    }
    if (candidate_id < 0 || (size_t)candidate_id >= N_BASE) {
        fprintf(stderr, "otde: candidate_id %d out of range [0,%zu)\n",
                candidate_id, N_BASE);
        return -1.f;
    }
    if (BASE_PTR == nullptr || QUERY_PTR == nullptr) {
        fprintf(stderr, "otde: BASE_PTR/QUERY_PTR not bound!\n");
        return -1.f;
    }

    const float* q = QUERY_PTR + (size_t)CURRENT_QID  * D_FULL;
    const float* x = BASE_PTR  + (size_t)candidate_id * D_FULL;

    const float thresh_half = MULT_HALF * lowerBound;
    float acc_half = partial_l2_early_exit(q, x, 0, D_HALF, thresh_half, 0.f);
    _tot_dim += D_HALF;
    if (acc_half >= thresh_half) {
        return -acc_half;
    }

    const float thresh_full = MULT_FULL * lowerBound;
    float acc_full = partial_l2_early_exit(q, x, D_HALF, D_FULL,
                                           thresh_full, acc_half);
    _tot_dim += (D_FULL - D_HALF);
    if (acc_full >= thresh_full) {
        return -acc_full;
    }

    LAST_PASSED = true;
    LAST_PROJ_DIST = acc_full;

    switch (WORK_MODE) {
        case MODE_APPROX:
            return acc_full;
        case MODE_PURE:
        case MODE_CASCADE:
        default:
            return 0.f;
    }
}

inline void bind_levels(const std::vector<int>& dims,
                        const std::vector<const float*>& base_ptrs,
                        size_t n_base,
                        const std::vector<const float*>& query_ptrs,
                        size_t n_query,
                        const std::vector<float>& eps_per_level) {
    if (dims.size() < 2 || base_ptrs.size() < 2 || query_ptrs.size() < 2) {
        fprintf(stderr,
                "otde::bind_levels [compat]: need at least 2 levels, got %zu\n",
                dims.size());
        return;
    }
    const int d_full = dims.back();
    const int d_half = dims.front();
    const float* base_full  = base_ptrs.back();
    const float* query_full = query_ptrs.back();

    float eps_half = -1.f, eps_full = -1.f;
    if (eps_per_level.size() >= 2) {
        eps_half = eps_per_level.front();
        eps_full = eps_per_level.back();
    }
    bind_single(d_full, base_full, query_full, n_base, n_query,
                eps_half, eps_full, d_half);
}

}