#pragma once
#include <limits>
#include <queue>
#include <vector>
#include <algorithm>
#include <map>
#include <dco_dispatch.h>
#include "dade.h"
#include "otde.h"
#include "matrix.h"
#include "utils.h"

class IVF{
public:
    size_t N;
    size_t D;
    size_t C;
    size_t d;

    float* L1_data;
    float* res_data;
    float* centroids;

    size_t* start;
    size_t* len;
    size_t* id;

    IVF();
    IVF(const Matrix<float> &X, const Matrix<float> &_centroids, int adaptive=0);
    ~IVF();

    ResultHeap search(float* query, size_t k, size_t nprobe, float distK = std::numeric_limits<float>::max()) const;
    void save(char* filename);
    void load(char* filename);
};

IVF::IVF(){
    N = D = C = d = 0;
    start = len = id = NULL;
    L1_data = res_data = centroids = NULL;
}

IVF::IVF(const Matrix<float> &X, const Matrix<float> &_centroids, int adaptive){

    N = X.n;
    D = X.d;
    C = _centroids.n;

    assert(D > 0);
    assert(adaptive != 1 || D > 32);
    std::cerr << "Dimensionality - " << D << std::endl;
    std::cerr << "Cardinality    - " << C << std::endl;
    start = new size_t [C];
    len   = new size_t [C];
    id    = new size_t [N];

    std::vector<size_t> * temp = new std::vector<size_t> [C];

    for(int i=0;i<X.n;i++){
        int belong = 0;
        float dist_min = X.dist(i, _centroids, 0);
        for(int j=1;j<C;j++){
            float dist = X.dist(i, _centroids, j);
            if(dist < dist_min){
                dist_min = dist;
                belong = j;
            }
        }
        if(i % 50000 == 0){
            std::cerr << "Processing - " << i << " / " << X.n  << std::endl;
        }
        temp[belong].push_back(i);
    }
    std::cerr << "Cluster Generated!" << std::endl;

    size_t sum = 0;
    for(int i=0;i<C;i++){
        len[i] = temp[i].size();
        start[i] = sum;
        sum += len[i];
        for(int j=0;j<len[i];j++){
            id[start[i] + j] = temp[i][j];
        }
    }

    if(adaptive == 1) d = 32;
    else if(adaptive == 0) d = D;
    else if(adaptive == 6) d = 32;
    else d = 0;

    L1_data   = new float [N * d + 1];
    res_data  = new float [N * (D - d) + 1];
    centroids = new float [C * D];

    for(int i=0;i<N;i++){
        int x = id[i];
        for(int j=0;j<D;j++){
            if(j < d) L1_data[i * d + j] = X.data[x * D + j];
            else res_data[i * (D-d) + j - d] = X.data[x * D + j];
        }
    }

    std::memcpy(centroids, _centroids.data, C * D * sizeof(float));
    delete [] temp;
}

IVF::~IVF(){
    if(id != NULL)delete [] id;
    if(len != NULL)delete [] len;
    if(start != NULL)delete [] start;
    if(L1_data != NULL)delete [] L1_data;
    if(res_data != NULL)delete [] res_data;
    if(centroids != NULL)delete [] centroids;
}

ResultHeap IVF::search(float* query, size_t k, size_t nprobe, float distK) const{
    nprobe = std::min(nprobe, C);
    Result* centroid_dist = new Result [C];

    for(int i=0;i<C;i++){
#ifdef COUNT_DIST_TIME
        StopW stopw = StopW();
#endif
        centroid_dist[i].first = sqr_dist(query, centroids+i*D, D);
#ifdef COUNT_DIST_TIME
        dade::distance_time += stopw.getElapsedTimeMicro();
#endif
        centroid_dist[i].second = i;
    }

    std::partial_sort(centroid_dist, centroid_dist + nprobe, centroid_dist + C);

    size_t ncan = 0;
    for(int i=0;i<nprobe;i++)
        ncan += len[centroid_dist[i].second];
    if(d == D)dade::tot_dimension += 1ll * ncan * D;
#ifdef COUNT_DIMENSION
    else if(d > 0 && d < D) dade::tot_dimension += 1ll * ncan * d;
#endif
    float * dist = new float [ncan];
    Result * candidates = new Result [ncan];
    int * obj= new int [ncan];

    int cur = 0;
    for(int i=0;i<nprobe;i++){
        int cluster_id = centroid_dist[i].second;
        for(int j=0;j<len[cluster_id];j++){
            size_t can = start[cluster_id] + j;
#ifdef COUNT_DIST_TIME
            StopW stopw = StopW();
#endif
            float tmp_dist = sqr_dist(query, L1_data + can * d, d);
#ifdef COUNT_DIST_TIME
            dade::distance_time += stopw.getElapsedTimeMicro();
#endif
            if(d > 0)dist[cur] = tmp_dist;
            else dist[cur] = 0;
            obj[cur] = can;
            cur ++;
        }
    }
    ResultHeap KNNs;

    if(d == D){
        for(int i=0;i<ncan;i++){
            candidates[i].first = dist[i];
            candidates[i].second = id[obj[i]];
        }
        std::partial_sort(candidates, candidates + k, candidates + ncan);
        for(int i=0;i<k;i++){
            KNNs.emplace(candidates[i].first, candidates[i].second);
        }
    }
    if(d < D){
        auto cur_dist = dist;
        for(int i=0;i<nprobe;i++){
            int cluster_id = centroid_dist[i].second;
            for(int j=0;j<len[cluster_id];j++){
                size_t can = start[cluster_id] + j;
#ifdef COUNT_DIST_TIME
                StopW stopw = StopW();
#endif
                float tmp_dist;

                if (dco::MODE == 5) {
                    float r = otde::dist_comp(distK, id[can], (const void*)query, 0.f, 0);

                    if (r < 0.f) {
                        cur_dist++;
                        continue;
                    }

                    otde::CompMode wm = otde::get_mode();
                    if (wm == otde::MODE_APPROX && r > 0.f) {
                        tmp_dist = r;
                        otde::inc_full();
                    } else if (wm == otde::MODE_CASCADE) {
                        tmp_dist = dade::dist_comp(distK,
                                  (const void*)(res_data + can * (D-d)),
                                  (const void*)(query+d), *cur_dist, d);
                        if (tmp_dist < 0) { cur_dist++; continue; }
                    } else {
                        float exact = *cur_dist;
                        const float* res = res_data + can * (D-d);
                        const float* q2  = query + d;
                        for (size_t kk = 0; kk < D - d; ++kk) {
                            float t = q2[kk] - res[kk];
                            exact += t * t;
                        }
                        otde::inc_full();
                        if (exact > distK) { cur_dist++; continue; }
                        tmp_dist = exact;
                    }
                } else {
                    tmp_dist = dco::dist_comp(distK, (int)can,
                              (const void*)(res_data + can * (D-d)),
                              (const void*)(query+d), *cur_dist, d);
                }

#ifdef COUNT_DIST_TIME
                dade::distance_time += stopw.getElapsedTimeMicro();
#endif
                if(tmp_dist > 0){
                    KNNs.emplace(tmp_dist, id[can]);
                    if(KNNs.size() > k) KNNs.pop();
                }
                if(KNNs.size() == k && KNNs.top().first < distK){
                    distK = KNNs.top().first;
                }
                cur_dist++;
            }
        }
    }

    delete [] centroid_dist;
    delete [] dist;
    delete [] candidates;
    delete [] obj;
    return KNNs;
}


void IVF::save(char * filename){
    std::ofstream output(filename, std::ios::binary);
    output.write((char *) &N, sizeof(size_t));
    output.write((char *) &D, sizeof(size_t));
    output.write((char *) &C, sizeof(size_t));
    output.write((char *) &d, sizeof(size_t));
    if(d > 0)output.write((char *) L1_data,  N * d       * sizeof(float));
    if(d < D)output.write((char *) res_data, N * (D - d) * sizeof(float));
    output.write((char *) centroids, C * D * sizeof(float));
    output.write((char *) start, C * sizeof(size_t));
    output.write((char *) len  , C * sizeof(size_t));
    output.write((char *) id   , N * sizeof(size_t));
    output.close();
}

void IVF::load(char * filename){
    std::ifstream input(filename, std::ios::binary);
    cerr << filename << endl;
    if (!input.is_open())
        throw std::runtime_error("Cannot open file");
    input.read((char *) &N, sizeof(size_t));
    input.read((char *) &D, sizeof(size_t));
    input.read((char *) &C, sizeof(size_t));
    input.read((char *) &d, sizeof(size_t));
    cerr << N << " " << D << " " << C << " " << d << endl;
    L1_data   = new float [N * d + 10];
    res_data  = new float [N * (D - d) + 10];
    centroids = new float [C * D];
    start = new size_t [C];
    len   = new size_t [C];
    id    = new size_t [N];
    if(d > 0)input.read((char *) L1_data,  N * d       * sizeof(float));
    if(d < D)input.read((char *) res_data, N * (D - d) * sizeof(float));
    input.read((char *) centroids, C * D * sizeof(float));
    input.read((char *) start, C * sizeof(size_t));
    input.read((char *) len  , C * sizeof(size_t));
    input.read((char *) id   , N * sizeof(size_t));
    input.close();
}