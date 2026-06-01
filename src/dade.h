// src/dade.h
/*
The file is the core of the ADSampling&DADE algorithm.
Note that in the whole algorithm we do not calculate the square root of the distances.
*/

#pragma once
#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <iostream>
using namespace std;

namespace dade{

unsigned int D = 192;      // data dimensionality
float epsilon0 = 2.1f;     // recommended in [1.0,4.0]
unsigned int delta_d = 32; // step
bool USE_PCA = false;
vector<float> lmds;
vector<float> cdf_lmd;
vector<float> epsilon;
float significance = 0.1f;

bool FIX_DIM = false;
unsigned int fixed_d = 32;

long double distance_time = 0;
unsigned long long tot_dimension = 0;
unsigned long long tot_dist_calculation = 0;
unsigned long long tot_full_dist = 0;

inline void clear(){
    distance_time = 0;
    tot_dimension = 0;
    tot_dist_calculation = 0;
    tot_full_dist = 0;
}

inline void compute_cdf_lmd(){
    float sum = 0;
    cdf_lmd.clear();
    cdf_lmd.push_back(sum);
    for(unsigned i = 0; i < D; ++i){
        sum += lmds[i];
        cdf_lmd.push_back(sum);
    }
}

// ratio for DADE/PCA/random-projection
inline float ratio(const int &Dall, const int &i){
    if(i == Dall) return 1.0f;
    else if(USE_PCA){
        return cdf_lmd[i] / cdf_lmd[Dall] * (1.0f + epsilon[i]) * (1.0f + epsilon[i]);
    }else{
        return 1.0f * i / Dall * (1.0f + epsilon0 / std::sqrt((float)i)) * (1.0f + epsilon0 / std::sqrt((float)i));
    }
}

inline float dist_comp(const float& dis, const void *data, const void *query,
                       float res = 0, int i = 0)
{
    if (FIX_DIM){
        const float * q = (const float *) query;
        const float * d = (const float *) data;
        for(unsigned j = 1; j <= fixed_d; j++){
            float t = *d - *q;
            d++; q++; res += t * t;
        }
#ifdef COUNT_DIMENSION
        tot_dimension += fixed_d;
#endif
        if (res >= dis) return -res;
        else return res;
    } else {
        if(i && res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION
            tot_dimension += i;
#endif
            if(USE_PCA) return -res * cdf_lmd[D] / cdf_lmd[i];
            else return -res * D / i;
        }
        const float * q = (const float *) query;
        const float * d = (const float *) data;
        while((unsigned)i < D){
            int check = std::min((int)delta_d, (int)D - i);
            i += check;
            for(int j = 1; j <= check; j++){
                float t = *d - *q;
                d++; q++; res += t * t;
            }
            if(res >= dis * ratio(D, i)){
#ifdef COUNT_DIMENSION
                tot_dimension += i;
#endif
                if(USE_PCA) return -res * cdf_lmd[D] / cdf_lmd[i];
                else return -res * D / i;
            }
        }
#ifdef COUNT_DIMENSION
        tot_dimension += D;
#endif
        return res; // full exact
    }
}

} // namespace dade
