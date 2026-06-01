/*
SRGW-Enhanced DADE Algorithm Header
Extends the original DADE with SRGW support while maintaining full compatibility
*/

#pragma once

#include <cmath>
#include <limits>
#include <queue>
#include <vector>
#include <iostream>
#include <string>
#include <fstream>

using namespace std;

namespace dade {

// ==== Core DADE Parameters ====
unsigned int D = 960;           // Dataset dimensionality - MUST match your dataset
float epsilon0 = 2.1;           // epsilon0 for ADSampling mode
unsigned int delta_d = 32;      // Incremental hypothesis testing step size

// ==== SRGW Integration Parameters ====
bool USE_SRGW = false;          // Enable SRGW mode
bool USE_PCA = false;           // Enable PCA mode (original DADE)
string SRGW_MODE = "auto";      // "auto", "single_dim", "multi_dim"
unsigned int SRGW_TARGET_DIM = 64; // Default SRGW target dimension

// ==== Statistical Parameters ====
vector<float> lmds;             // Eigenvalues/pseudo-eigenvalues
vector<float> cdf_lmd;          // Cumulative distribution of eigenvalues
vector<float> epsilon;          // Epsilon values for hypothesis testing
float significance = 0.1;       // Significance level

// ==== Control Flags ====
bool FIX_DIM = false;           // Fixed dimension mode
unsigned int fixed_d = 32;      // Fixed dimension value

// ==== Performance Statistics ====
long double distance_time = 0;
unsigned long long tot_dimension = 0;
unsigned long long tot_dist_calculation = 0;
unsigned long long tot_full_dist = 0;

void clear() {
    distance_time = 0;
    tot_dimension = 0;
    tot_dist_calculation = 0;
    tot_full_dist = 0;
}

// ==== Core Functions ====

void compute_cdf_lmd() {
    // Compute cumulative distribution function of eigenvalues
    // Works for both PCA eigenvalues and SRGW pseudo-eigenvalues
    float sum = 0;
    cdf_lmd.clear();
    cdf_lmd.push_back(sum);
    
    for(int i = 0; i < D; ++i) {
        sum += lmds[i];
        cdf_lmd.push_back(sum);
    }
    
    cout << "CDF computed with " << cdf_lmd.size() << " values, total sum: " << sum << endl;
}

inline float ratio(const int &D, const int &i) {
    // Compute ratio for hypothesis testing
    // Supports both traditional ADSampling and SRGW/PCA modes
    if(i == D) return 1.0;
    
    if(USE_PCA || USE_SRGW) {
        // PCA/SRGW mode: use eigenvalue-based scaling
        if(cdf_lmd.empty() || i >= cdf_lmd.size() || D >= cdf_lmd.size()) {
            cout << "Warning: CDF not properly initialized" << endl;
            return 1.0 * i / D;  // Fallback to uniform scaling
        }
        
        float eigenvalue_ratio = cdf_lmd[i] / cdf_lmd[D];
        
        // Apply epsilon correction
        float epsilon_factor = 1.0;
        if(i < epsilon.size()) {
            epsilon_factor = (1.0 + epsilon[i]) * (1.0 + epsilon[i]);
        }
        
        return eigenvalue_ratio * epsilon_factor;
    }
    else {
        // Traditional ADSampling mode
        float dim_ratio = 1.0 * i / D;
        float epsilon_factor = (1.0 + epsilon0 / std::sqrt(i)) * (1.0 + epsilon0 / std::sqrt(i));
        return dim_ratio * epsilon_factor;
    }
}

inline float distance_scaling(const int &D, const int &i, const float &partial_distance) {
/*
    Scale partial distance to full distance estimate
    Different scaling for SRGW vs traditional methods
*/
    if(USE_PCA || USE_SRGW) {
        // Eigenvalue-based scaling
        if(i < D && i > 0 && !cdf_lmd.empty() && i < cdf_lmd.size() && D < cdf_lmd.size()) {
            return partial_distance * cdf_lmd[D] / cdf_lmd[i];
        }
    }
    
    // Fallback: uniform scaling
    if(i > 0 && i < D) {
        return partial_distance * D / i;
    }
    
    return partial_distance;
}

/*
Enhanced distance comparison function with SRGW support
This is the core function that DADE uses for adaptive distance computation
*/
float dist_comp(const float& dis, const void *data, const void *query, 
                    float res = 0, int i = 0) {
    
    if (FIX_DIM) {
        // Fixed dimension mode
        float * q = (float *) query;
        float * d = (float *) data;
        
        for(int j = 1; j <= fixed_d; j++) {
            float t = *d - *q;
            d++;
            q++;
            res += t * t;  
        }
        
#ifdef COUNT_DIMENSION            
        tot_dimension += fixed_d;
#endif                
        
        if (res >= dis) {
            return -res;
        } else {
            return res;
        }
    }
    else {
        // Adaptive dimension mode (core DADE algorithm)
        
        // If algorithm starts from non-zero dimension (IVF++ case), immediate hypothesis test
        if(i && res >= dis * ratio(D, i)) {
#ifdef COUNT_DIMENSION            
            tot_dimension += i;
#endif
            // Early termination: return scaled distance estimate
            return -distance_scaling(D, i, res);
        }
        
        float * q = (float *) query;
        float * d = (float *) data;
        
        // Incremental sampling with delta_d steps
        while(i < D) {
            // Continue sampling additional delta_d dimensions
            int check = std::min(delta_d, D-i);
            i += check;
            
            // Compute squared Euclidean distance for this chunk
            for(int j = 1; j <= check; j++) {
                float t = *d - *q;
                d++;
                q++;
                res += t * t;  
            }
            
            // Hypothesis test after each delta_d chunk
            if(res >= dis * ratio(D, i)) {
#ifdef COUNT_DIMENSION            
                tot_dimension += i;
#endif                
                // Reject null hypothesis: return approximate distance
                // Return -dis' to indicate this is a negative sample
                return -distance_scaling(D, i, res);
            }
        }
        
#ifdef COUNT_DIMENSION            
        tot_dimension += D;
#endif    
        
        // When we've sampled all dimensions, return exact distance
        return res;
    }
}

// ==== SRGW-Specific Functions ====

void configure_srgw_mode(bool enable_srgw, unsigned int target_dim = 0) {
    /*
    Configure SRGW mode for DADE
    */
    USE_SRGW = enable_srgw;
    
    if(enable_srgw) {
        USE_PCA = true;  // SRGW uses the same processing logic as PCA
        
        if(target_dim > 0) {
            SRGW_TARGET_DIM = target_dim;
            D = target_dim;  // Update global dimension
        }
        
        cout << "SRGW mode enabled, target dimension: " << SRGW_TARGET_DIM << endl;
    } else {
        cout << "SRGW mode disabled" << endl;
    }
}

void load_srgw_parameters(const vector<float>& srgw_eigenvalues, 
                         const vector<float>& srgw_epsilons,
                         unsigned int dimension) {
    /*
    Load SRGW-specific parameters
    */
    lmds = srgw_eigenvalues;
    epsilon = srgw_epsilons;
    D = dimension;
    
    compute_cdf_lmd();
    configure_srgw_mode(true, dimension);
    
    cout << "SRGW parameters loaded:" << endl;
    cout << "  - Dimension: " << D << endl;
    cout << "  - Eigenvalues: " << lmds.size() << endl;
    cout << "  - Epsilons: " << epsilon.size() << endl;
}

bool validate_srgw_config() {
    /*
    Validate SRGW configuration
    */
    vector<string> errors;
    
    if((USE_SRGW || USE_PCA) && lmds.empty()) {
        errors.push_back("SRGW/PCA mode requires eigenvalues");
    }
    
    if((USE_SRGW || USE_PCA) && epsilon.empty()) {
        errors.push_back("SRGW/PCA mode requires epsilon values");
    }
    
    if(D != lmds.size() && !lmds.empty()) {
        errors.push_back("Dimension D does not match eigenvalues size");
    }
    
    if(D != epsilon.size() && !epsilon.empty()) {
        errors.push_back("Dimension D does not match epsilon size");
    }
    
    if(cdf_lmd.empty() && (USE_SRGW || USE_PCA)) {
        errors.push_back("CDF not computed");
    }
    
    if(!errors.empty()) {
        cout << "SRGW configuration errors:" << endl;
        for(const auto& error : errors) {
            cout << "  - " << error << endl;
        }
        return false;
    }
    
    return true;
}

void print_srgw_config() {
    /*
    Print current SRGW configuration
    */
    cout << "=== DADE-SRGW Configuration ===" << endl;
    cout << "Dimension D: " << D << endl;
    cout << "Delta_d: " << delta_d << endl;
    cout << "Epsilon0: " << epsilon0 << endl;
    cout << "Significance: " << significance << endl;
    cout << "USE_SRGW: " << (USE_SRGW ? "true" : "false") << endl;
    cout << "USE_PCA: " << (USE_PCA ? "true" : "false") << endl;
    cout << "FIX_DIM: " << (FIX_DIM ? "true" : "false") << endl;
    
    if(FIX_DIM) {
        cout << "Fixed_d: " << fixed_d << endl;
    }
    
    cout << "Eigenvalues count: " << lmds.size() << endl;
    cout << "CDF count: " << cdf_lmd.size() << endl;
    cout << "Epsilon count: " << epsilon.size() << endl;
    
    if(USE_SRGW) {
        cout << "SRGW target dimension: " << SRGW_TARGET_DIM << endl;
        cout << "SRGW mode: " << SRGW_MODE << endl;
    }
    
    cout << "=========================" << endl;
}

// ==== File Loading Functions ====

bool load_eigenvalues_from_file(const string& filename) {
    /*
    Load eigenvalues from LMD.fvecs file
    */
    ifstream file(filename, ios::binary);
    if(!file.is_open()) {
        cout << "Cannot open eigenvalues file: " << filename << endl;
        return false;
    }
    
    // Read dimension
    int dim;
    file.read(reinterpret_cast<char*>(&dim), sizeof(int));
    
    if(dim <= 0) {
        cout << "Invalid dimension in eigenvalues file: " << dim << endl;
        return false;
    }
    
    // Read eigenvalues
    lmds.resize(dim);
    file.read(reinterpret_cast<char*>(lmds.data()), dim * sizeof(float));
    
    file.close();
    
    cout << "Loaded " << dim << " eigenvalues from " << filename << endl;
    return true;
}

bool load_epsilon_from_file(const string& filename) {
    /*
    Load epsilon values from E/{significance}.fvecs file
    */
    ifstream file(filename, ios::binary);
    if(!file.is_open()) {
        cout << "Cannot open epsilon file: " << filename << endl;
        return false;
    }
    
    // Read dimension
    int dim;
    file.read(reinterpret_cast<char*>(&dim), sizeof(int));
    
    if(dim <= 0) {
        cout << "Invalid dimension in epsilon file: " << dim << endl;
        return false;
    }
    
    // Read epsilon values
    epsilon.resize(dim);
    file.read(reinterpret_cast<char*>(epsilon.data()), dim * sizeof(float));
    
    file.close();
    
    cout << "Loaded " << dim << " epsilon values from " << filename << endl;
    return true;
}

// ==== Auto-configuration ====

bool auto_configure_srgw(const string& dataset_path, float sig = 0.1) {
    /*
    Automatically configure SRGW from dataset directory
    */
    cout << "Auto-configuring SRGW from: " << dataset_path << endl;
    
    // Load eigenvalues
    string lmd_file = dataset_path + "/LMD.fvecs";
    if(!load_eigenvalues_from_file(lmd_file)) {
        return false;
    }
    
    // Load epsilon values for given significance
    string epsilon_file = dataset_path + "/E/" + to_string(sig).substr(0, 4) + ".fvecs";
    if(!load_epsilon_from_file(epsilon_file)) {
        return false;
    }
    
    // Set dimension
    if(!lmds.empty()) {
        D = lmds.size();
    }
    
    // Set significance
    significance = sig;
    
    // Compute CDF
    compute_cdf_lmd();
    
    // Enable SRGW mode
    configure_srgw_mode(true);
    
    // Validate configuration
    if(!validate_srgw_config()) {
        cout << "SRGW auto-configuration failed validation" << endl;
        return false;
    }
    
    cout << "SRGW auto-configuration successful" << endl;
    print_srgw_config();
    
    return true;
}

}  // namespace dade

// ==== Original squared distance function (unchanged) ====
float sqr_dist(float* a, float* b, int D) {
    float ret = 0;
    for(int i = 0; i != D; i++) {
        float tmp = (*a - *b);
        ret += tmp * tmp;
        a++;
        b++;
    }    
    return ret;
}
