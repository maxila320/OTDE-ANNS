#define EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_VECTORIZE
#define COUNT_DIMENSION

#include <iostream>
#include <fstream>
#include <ctime>
#include <cmath>
#include <vector>
#include <string>
#include <cstring>

#include "matrix.h"
#include <utils.h>
#include <ivf/ivf.h>
#include "dco_dispatch.h"
#include "otde.h"
#include <getopt.h>

using namespace std;

const int MAXK = 100;
long double rotation_time = 0;

void test(const Matrix<float> &Q, const Matrix<unsigned> &G, const IVF &ivf, int k) {
    float sys_t, usr_t, total_time = 0;
    struct rusage run_start, run_end;

    vector<int> nprobes;
    for (int i = 1; i <= 15; ++i) {
        nprobes.push_back(20 * i);
    }

    for (auto nprobe : nprobes) {
        total_time = 0;
        dco::clear();
        int correct = 0;

        for (int i = 0; i < Q.n; i++) {
            if (dco::MODE == 5) {
                otde::set_current_query(i);
            }

            GetCurTime(&run_start);
            ResultHeap KNNs = ivf.search(Q.data + i * Q.d, k, nprobe);
            GetCurTime(&run_end);
            GetTime(&run_start, &run_end, &usr_t, &sys_t);
            total_time += usr_t * 1e6;

            while (KNNs.empty() == false) {
                int id = KNNs.top().second;
                KNNs.pop();
                for (int j = 0; j < k; j++)
                    if (id == G.data[i * G.d + j]) correct++;
            }
        }

        float time_us_per_query = total_time / Q.n + rotation_time;
        float recall = 1.0f * correct / (Q.n * k);

        cout << nprobe << " " << recall * 100.00 << " " << time_us_per_query
             << " " << dco::tot_dimension() + dco::tot_full_dist() * Q.d << endl;
    }
}

int main(int argc, char * argv[]) {

    const struct option longopts[] = {
        {"help",                no_argument,       0, 'h'},
        {"randomized",          required_argument, 0, 'd'},
        {"K",                   required_argument, 0, 'k'},
        {"epsilon0",            required_argument, 0, 'e'},
        {"delta_d",             required_argument, 0, 'p'},
        {"dataset",             required_argument, 0, 'n'},
        {"index_path",          required_argument, 0, 'i'},
        {"query_path",          required_argument, 0, 'q'},
        {"groundtruth_path",    required_argument, 0, 'g'},
        {"result_path",         required_argument, 0, 'r'},
        {"transformation_path", required_argument, 0, 't'},
        {"eigenvalue_path",     required_argument, 0, 'l'},
        {"epsilon_path",        required_argument, 0, 's'},
        {"ot_base_dir",         required_argument, 0, 1001},
        {"ot_query_dir",        required_argument, 0, 1002},
        {"ot_dtarget",          required_argument, 0, 1003},
        {"ot_sig",              required_argument, 0, 1004},
        {"ot_dhalf",            required_argument, 0, 1005},
        {"ot_submode",          required_argument, 0, 1006},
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

    int randomize = 0;
    int subk = 0;

    string ot_base_dir, ot_query_dir;
    int ot_dtarget = -1, ot_dhalf = -1;
    double ot_sig = -1.0;
    string ot_submode = "cascade";
    char ewca_lmd_path[512] = "";
    char ewca_eps_path[512] = "";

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

            case 1001: if(optarg) ot_base_dir  = optarg; break;
            case 1002: if(optarg) ot_query_dir = optarg; break;
            case 1003: if(optarg) ot_dtarget   = atoi(optarg); break;
            case 1004: if(optarg) ot_sig       = atof(optarg); break;
            case 1005: if(optarg) ot_dhalf     = atoi(optarg); break;
            case 1006: if(optarg) ot_submode   = optarg; break;
            case 1007: if(optarg) strcpy(ewca_lmd_path, optarg); break;
            case 1008: if(optarg) strcpy(ewca_eps_path, optarg); break;
        }
    }

    Matrix<float> Q(query_path);
    Matrix<unsigned> G(groundtruth_path);

    freopen(result_path, "a", stdout);

    if (randomize == 5) {
        dco::MODE = 5;

        if (ot_submode == "cascade") {
            otde::set_mode(otde::MODE_CASCADE);
            dade::D = Q.d;

            if (strlen(ewca_lmd_path) > 0) {
                Matrix<float> Lmd(ewca_lmd_path);
                dade::lmds.clear();
                for (int i = 0; i < (int)Q.d; ++i)
                    dade::lmds.push_back(Lmd.data[i]);

                dade::epsilon.clear();
                dade::epsilon.push_back(1.0e10f);
                if (strlen(ewca_eps_path) > 0) {
                    Matrix<float> Eps(ewca_eps_path);
                    for (int i = 0; i < (int)Q.d; ++i)
                        dade::epsilon.push_back(Eps.data[i]);
                    cerr << "[SRGW-DADE] loaded lmds=" << Q.d
                         << " epsilon=" << Q.d << " from files" << endl;
                } else {
                    for (int i = 0; i < (int)Q.d; ++i)
                        dade::epsilon.push_back(0.0f);
                    cerr << "[SRGW-DADE] WARN: --ewca_eps_path not set, eps=0 (exact threshold)" << endl;
                }
                dade::USE_PCA = true;
                dade::compute_cdf_lmd();
            } else {
                dade::USE_PCA = false;
                cerr << "[SRGW-DADE] WARN: --ewca_lmd_path not set, cascade L1 uses ADSampling formula" << endl;
            }
        } else if (ot_submode == "pure") {
            otde::set_mode(otde::MODE_PURE);
        } else if (ot_submode == "approx") {
            otde::set_mode(otde::MODE_APPROX);
        } else {
            cerr << "ERROR: bad --ot_submode=" << ot_submode << endl;
            return 1;
        }

        cerr << "OTDE-IVF submode=" << ot_submode << endl;

        if (ot_dtarget <= 0) {
            cerr << "ERROR: --ot_dtarget required" << endl;
            return 1;
        }
        if (ot_dhalf <= 0) ot_dhalf = ot_dtarget / 2;

        char bp[512], qp[512];
        snprintf(bp, sizeof(bp), "%s/GW%s_%d_base.fvecs",
                 ot_base_dir.c_str(), dataset, ot_dtarget);
        snprintf(qp, sizeof(qp), "%s/GW%s_%d_query.fvecs",
                 ot_query_dir.c_str(), dataset, ot_dtarget);

        ifstream test_base(bp), test_query(qp);
        if (!test_base.is_open() || !test_query.is_open()) {
            cerr << "ERROR: cannot open " << bp << " or " << qp << endl;
            return 1;
        }
        test_base.close(); test_query.close();

        Matrix<float>* base_mat  = new Matrix<float>(bp);
        Matrix<float>* query_mat = new Matrix<float>(qp);

        float eps_half_v = -1.f, eps_full_v = -1.f;
        if (ot_sig > 0) {
            char ep_half[512], ep_full[512];
            snprintf(ep_half, sizeof(ep_half), "%s/E_%d/half_%.2f.fvecs",
                     ot_base_dir.c_str(), ot_dtarget, ot_sig);
            snprintf(ep_full, sizeof(ep_full), "%s/E_%d/full_%.2f.fvecs",
                     ot_base_dir.c_str(), ot_dtarget, ot_sig);
            try { Matrix<float> Eh(ep_half); eps_half_v = Eh.data[0]; } catch(...) {}
            try { Matrix<float> Ef(ep_full); eps_full_v = Ef.data[0]; } catch(...) {}
        }

        otde::bind_single(ot_dtarget,
                          base_mat->data, query_mat->data,
                          base_mat->n,    query_mat->n,
                          eps_half_v, eps_full_v,
                          ot_dhalf);

        cerr << "[SRGW-IVF] bound: d_full=" << ot_dtarget << " d_half=" << ot_dhalf
             << " N_base=" << base_mat->n << " submode=" << ot_submode << endl;
    }

    else if (randomize == 6 || randomize == 7) {
        dade::D = Q.d;

        if (strlen(ewca_lmd_path) > 0) {
            Matrix<float> Lmd(ewca_lmd_path);
            dade::lmds.clear();
            for (int i = 0; i < (int)Q.d; ++i)
                dade::lmds.push_back(Lmd.data[i]);

            dade::epsilon.clear();
            dade::epsilon.push_back(1.0e10f);
            if (strlen(ewca_eps_path) > 0) {
                Matrix<float> Eps(ewca_eps_path);
                for (int i = 0; i < (int)Q.d; ++i)
                    dade::epsilon.push_back(Eps.data[i]);
                cerr << "[SRGW-DADE] lmds=" << Q.d << " epsilon=" << Q.d << endl;
            } else {
                for (int i = 0; i < (int)Q.d; ++i)
                    dade::epsilon.push_back(0.0f);
                cerr << "[SRGW-DADE] eps=0 (exact threshold, no --ewca_eps_path)" << endl;
            }
            dade::USE_PCA = true;
            dade::compute_cdf_lmd();
        } else {
            dade::USE_PCA = false;
            cerr << "[SRGW-DADE] WARN: no --ewca_lmd_path, fallback to ADSampling formula" << endl;
        }
        dco::MODE = 1;
        cerr << "[SRGW-DADE] D=" << Q.d << " delta_d=" << dade::delta_d
             << " variant=" << (randomize == 7 ? "++ (d=32 index)" : "+ (d=0 index)") << endl;
    }
    else if (randomize > 0) {
        Matrix<float> P(transformation_path);
        StopW stopw = StopW();
        Q = mul(Q, P);
        rotation_time = stopw.getElapsedTimeMicro() / Q.n;
        dade::D = Q.d;

        if (randomize == 3 || randomize == 4) {
            Matrix<float> L(eigenvalue_path);
            Matrix<float> E(epsilon_path);
            dade::epsilon.clear();
            dade::epsilon.push_back(1.0e10f);
            dade::lmds.clear();
            for (int i = 0; i < Q.d; ++i) {
                dade::lmds.push_back(L.data[0 * L.d + i]);
                dade::epsilon.push_back(E.data[0 * L.d + i]);
            }
            dade::USE_PCA = true;
            dade::compute_cdf_lmd();
            randomize -= 2;
        }
        dco::MODE = 1;
    }

    IVF ivf;
    ivf.load(index_path);

    test(Q, G, ivf, subk);

    return 0;
}