#define EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_VECTORIZE
#define COUNT_DIMENSION

#include <iostream>
#include <fstream>
#include <ctime>
#include <cmath>
#include <cstring>
#include <matrix.h>
#include <utils.h>
#include <hnswlib/hnswlib.h>
#include <dade.h>

#include <getopt.h>

using namespace std;
using namespace hnswlib;

const int MAXK = 100;

long double rotation_time = 0;

static void get_gt(unsigned int *massQA, float *massQ, size_t vecsize, size_t qsize,
                   L2Space &l2space, size_t vecdim,
                   vector<std::priority_queue<std::pair<float, labeltype >>> &answers,
                   size_t k, size_t subk, HierarchicalNSW<float> &appr_alg) {
    (vector<std::priority_queue<std::pair<float, labeltype >>>(qsize)).swap(answers);
    DISTFUNC<float> fstdistfunc_ = l2space.get_dist_func();
    for (int i = 0; i < (int)qsize; i++) {
        for (int j = 0; j < (int)subk; j++) {
            answers[i].emplace(appr_alg.fstdistfunc_(massQ + i * vecdim,
                                                     appr_alg.getDataByInternalId(massQA[k * i + j]),
                                                     appr_alg.dist_func_param_),
                               massQA[k * i + j]);
        }
    }
}

int recall(std::priority_queue<std::pair<float, labeltype >> &result,
           std::priority_queue<std::pair<float, labeltype >> &gt) {
    unordered_set<labeltype> g;
    int ret = 0;
    while (gt.size()) {
        g.insert(gt.top().second);
        gt.pop();
    }
    while (result.size()) {
        if (g.find(result.top().second) != g.end()) {
            ret++;
        }
        result.pop();
    }
    return ret;
}

static void test_approx(float *massQ, size_t vecsize, size_t qsize,
                        HierarchicalNSW<float> &appr_alg, size_t vecdim,
                        vector<std::priority_queue<std::pair<float, labeltype >>> &answers,
                        size_t k, int adaptive) {
    size_t correct = 0;
    size_t total = 0;
    long double total_time = 0;

    dade::clear();

    for (int i = 0; i < (int)qsize; i++) {
#ifndef WIN32
        float sys_t, usr_t;
        struct rusage run_start, run_end;
        GetCurTime(&run_start);
#endif
        std::priority_queue<std::pair<float, labeltype >> result =
            appr_alg.searchKnn(massQ + vecdim * i, k, adaptive);
#ifndef WIN32
        GetCurTime(&run_end);
        GetTime(&run_start, &run_end, &usr_t, &sys_t);
        total_time += usr_t * 1e6;
#endif
        std::priority_queue<std::pair<float, labeltype >> gt(answers[i]);
        total += gt.size();
        int tmp = recall(result, gt);
        correct += tmp;
    }
    long double time_us_per_query = total_time / qsize + rotation_time;
    long double rec = 1.0f * correct / total;

    cout << appr_alg.ef_ << " " << rec * 100.0 << " " << time_us_per_query
         << " " << dade::tot_dimension + dade::tot_full_dist * vecdim << endl;
}

static void test_vs_recall(float *massQ, size_t vecsize, size_t qsize,
                           HierarchicalNSW<float> &appr_alg, size_t vecdim,
                           vector<std::priority_queue<std::pair<float, labeltype >>> &answers,
                           size_t k, int adaptive) {
    vector<size_t> efs;
    for (int i = 1; i <= 30; ++i) {
        efs.push_back(i * 100);
    }
    for (size_t ef : efs) {
        appr_alg.setEf(ef);
        test_approx(massQ, vecsize, qsize, appr_alg, vecdim, answers, k, adaptive);
    }
}

int main(int argc, char * argv[]) {

    const struct option longopts[] = {
        {"help",                no_argument,       0, 'h'},
        {"randomized",          required_argument, 0, 'd'},
        {"k",                   required_argument, 0, 'k'},
        {"epsilon0",            required_argument, 0, 'e'},
        {"gap",                 required_argument, 0, 'p'},
        {"dataset",             required_argument, 0, 'n'},
        {"index_path",          required_argument, 0, 'i'},
        {"query_path",          required_argument, 0, 'q'},
        {"groundtruth_path",    required_argument, 0, 'g'},
        {"result_path",         required_argument, 0, 'r'},
        {"transformation_path", required_argument, 0, 't'},
        {"eigenvalue_path",     required_argument, 0, 'l'},
        {"epsilon_path",        required_argument, 0, 's'},
        {"ewca_lmd_path",       required_argument, 0, 1007},
        {"ewca_eps_path",       required_argument, 0, 1008},
        {0, 0, 0, 0}
    };

    int ind;
    int iarg = 0;
    opterr = 1;

    char index_path[256] = "";
    char query_path[256] = "";
    char groundtruth_path[256] = "";
    char result_path[256] = "";
    char dataset[256] = "";
    char transformation_path[256] = "";
    char eigenvalue_path[256] = "";
    char epsilon_path[256] = "";
    char ewca_lmd_path[512] = "";
    char ewca_eps_path[512] = "";

    int randomize = 0;
    int subk = 100;

    while (iarg != -1) {
        iarg = getopt_long(argc, argv, "d:i:q:g:r:t:n:k:e:p:l:s:", longopts, &ind);
        switch (iarg) {
            case 'd': if(optarg) randomize = atoi(optarg); break;
            case 'k': if(optarg) subk = atoi(optarg); break;
            case 'e': if(optarg) dade::epsilon0 = atof(optarg); break;
            case 'p': if(optarg) dade::delta_d = atoi(optarg); break;
            case 'i': if(optarg) strcpy(index_path, optarg); break;
            case 'q': if(optarg) strcpy(query_path, optarg); break;
            case 'g': if(optarg) strcpy(groundtruth_path, optarg); break;
            case 'r': if(optarg) strcpy(result_path, optarg); break;
            case 't': if(optarg) strcpy(transformation_path, optarg); break;
            case 'l': if(optarg) strcpy(eigenvalue_path, optarg); break;
            case 's': if(optarg) strcpy(epsilon_path, optarg); break;
            case 'n': if(optarg) strcpy(dataset, optarg); break;
            case 1007: if(optarg) strcpy(ewca_lmd_path, optarg); break;
            case 1008: if(optarg) strcpy(ewca_eps_path, optarg); break;
        }
    }

    Matrix<float> Q(query_path);
    Matrix<unsigned> G(groundtruth_path);

    freopen(result_path, "a", stdout);

    if (randomize == 6 || randomize == 7) {
        if (strlen(ewca_lmd_path) == 0) {
            cerr << "ERROR: randomize=6/7 requires --ewca_lmd_path <LMD_E*.fvecs>" << endl;
            return 1;
        }

        int ewca_variant = randomize;

        dade::D = Q.d;
        rotation_time = 0;

        Matrix<float> Lmd(ewca_lmd_path);
        if ((int)Lmd.d != (int)Q.d) {
            cerr << "ERROR: lmd dim (" << Lmd.d << ") != query dim (" << Q.d << ")\n"
                 << "       Please make sure --ewca_lmd_path and -q use the same d" << endl;
            return 1;
        }
        dade::lmds.clear();
        for (int i = 0; i < (int)Q.d; ++i)
            dade::lmds.push_back(Lmd.data[i]);

        dade::epsilon.clear();
        dade::epsilon.push_back(1.0e10f);
        if (strlen(ewca_eps_path) > 0) {
            Matrix<float> Eps(ewca_eps_path);
            for (int i = 0; i < (int)Q.d; ++i)
                dade::epsilon.push_back(Eps.data[i]);
            cerr << "[HNSW-SRGW-DADE] lmds=" << Q.d
                 << " epsilon=" << Q.d << endl;
        } else {
            for (int i = 0; i < (int)Q.d; ++i)
                dade::epsilon.push_back(0.0f);
            cerr << "[HNSW-SRGW-DADE] eps=0 (no --ewca_eps_path)" << endl;
        }
        dade::USE_PCA = true;
        dade::compute_cdf_lmd();

        randomize = (ewca_variant == 6) ? 1 : 2;
        cerr << "[HNSW-SRGW-DADE] D=" << Q.d
             << " delta_d=" << dade::delta_d
             << " variant=" << (ewca_variant == 6 ? "++ (top-k threshold)" : "+ (top-ef threshold)")
             << " adaptive=" << randomize
             << " (projection is precomputed offline; runtime multiplication is skipped)" << endl;
    }
    else if (randomize) {
        Matrix<float> P(transformation_path);
        Matrix<float> L(eigenvalue_path);
        Matrix<float> E(epsilon_path);

        StopW stopw = StopW();
        Q = mul(Q, P);
        rotation_time = stopw.getElapsedTimeMicro() / Q.n;
        dade::D = Q.d;

        if (randomize == 3 || randomize == 4) {
            dade::epsilon.push_back(1.0e10);
            for (int i = 0; i < (int)Q.d; ++i) {
                dade::lmds.push_back(L.data[0 * L.d + i]);
                dade::epsilon.push_back(E.data[0 * L.d + i]);
            }
            dade::USE_PCA = true;
            dade::compute_cdf_lmd();
            randomize -= 2;
        }
    }

    L2Space l2space(Q.d);
    HierarchicalNSW<float> *appr_alg =
        new HierarchicalNSW<float>(&l2space, index_path, false);

    size_t k = G.d;

    vector<std::priority_queue<std::pair<float, labeltype >>> answers;

    get_gt(G.data, Q.data, appr_alg->max_elements_, Q.n, l2space, Q.d, answers, k, subk, *appr_alg);
    test_vs_recall(Q.data, appr_alg->max_elements_, Q.n, *appr_alg, Q.d, answers, subk, randomize);

    return 0;
}