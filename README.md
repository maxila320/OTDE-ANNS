# OTDE: Optimal Transport based Distance Estimation for High-Dimensional Approximate Nearest Neighbor Search

## Introduction

This repository contains the official implementation of **OTDE**, a data-aware
distance comparison operation (DCO) for high-dimensional Approximate Nearest
Neighbor (AKNN) search.

Most modern AKNN algorithms can be decomposed into two components:
*candidate generation* and *distance comparison operations* (DCOs), where a DCO
checks whether the distance between the query and a candidate exceeds the
current K-th nearest-neighbor threshold. OTDE focuses on speeding up DCOs.

OTDE approximates the query–candidate distance in a lower-dimensional subspace
to save computation. The key idea is to learn a **data-aware orthogonal
transformation via optimal transport** (specifically a semi-relaxed
Gromov–Wasserstein formulation) that concentrates pairwise-distance information
into the leading coordinates better than PCA does. On top of this
transformation we adopt the incremental-scanning + hypothesis-testing scheme
of DADE: distance estimation starts from the first coordinate and additional
coordinates are added in steps of `delta_d`, with a per-prefix tolerance
`epsilon` that controls the early-termination probability.

OTDE is integrated into two widely used AKNN backbones, **HNSW** and **IVF**.
The DCO logic lives in `./src/dade.h`; the AKNN backbones live in
`./src/hnswlib/hnswalg.h` and `./src/ivf/ivf.h`.

## Repo Description

```
src/                         # C++ sources
  Search_ivf.cpp             # IVF search driver
  Search_hnsw.cpp            # HNSW search driver
  Index_*.cpp                # Index builders
  dade.h                     # DCO logic (DADE + OTDE)
  hnswlib/                   # HNSW backbone
  ivf/                       # IVF backbone
  Eigen/                     # (user-provided) Eigen 3.4.0

data/                        # Python preprocessing + dataset storage
  srgw_ot_tuned_dist.py      # OTDE: learn the OT-based orthogonal projection
  Getepsilon_srgw_tuned.py   # OTDE: per-prefix epsilon
  pca.py / randomized.py / getEpsilon.py / ivf.py
                             # DADE baselines (inherited)
  <dataset>/                 # one folder per dataset (see below)

script/                      # End-to-end shell drivers
  Index_ivf_otde.sh   Search_ivf_otde.sh
  Index_hnsw_otde.sh  Search_hnsw_otde.sh
  sweep_eps_parallel.sh      # hyper-parameter sweep utility

results/                     # Output logs (one line per search configuration)
```

## Prerequisites

Following ADSampling and DADE, we use Eigen during index construction.

* **Eigen == 3.4.0**
  1. Download from `https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz`.
  2. Unzip and move the `Eigen` folder to `./src/`.

* **C++ toolchain**: `g++` with C++17 and `-march=native` support.
* **Python**: 3.8+ with `numpy`, `scipy`, `scikit-learn`, and
  `POT` (Python Optimal Transport).

## Data Preparation

Datasets used in the paper (SIFT, GIST, Deep1M...) can be obtained from
`https://www.cse.cuhk.edu.hk/systems/hash/gqr/datasets.html`
and other public sources.

For each dataset `<ds>`, place the following three files under
`data/<ds>/`:

```
data/<ds>/<ds>_base.fvecs
data/<ds>/<ds>_query.fvecs
data/<ds>/<ds>_groundtruth.ivecs
```

`.fvecs` / `.ivecs` are the standard formats used by ADSampling and DADE.

## Reproduction

### 1. Preprocessing

OTDE computes a data-aware orthogonal projection via the semi-relaxed
Gromov–Wasserstein objective, then derives a per-prefix tolerance for
hypothesis testing:

```bash
cd ./data

# OTDE preprocessing
python srgw_ot_tuned_dist.py    # -> GW<ds>_<D>_base.fvecs,
                                #    GW<ds>_<D>_query.fvecs,
                                #    LMD_E<ds>_<D>.fvecs
python Getepsilon_srgw_tuned.py # -> E_<D>/full_<sig>.fvecs

# DADE / ADSampling baselines (optional, for comparison)
python randomized.py            # random orthogonal projection
python pca.py                   # PCA projection
python getEpsilon.py            # DADE per-prefix epsilon
python ivf.py                   # IVF clustering
```

### 2. Indexing

```bash
cd ../script

# IVF index (used by all -d modes; DCO logic is decoupled from the index)
bash Index_ivf_otde.sh

# HNSW index
ADAPTIVE=ewca bash Index_hnsw_otde.sh   # OTDE / EWCA-rotated base
ADAPTIVE=dade bash Index_hnsw_otde.sh   # DADE / PCA-rotated base
ADAPTIVE=baseline bash Index_hnsw_otde.sh
```

Indexing may take several hours per large dataset. No DCO speed-up is
applied at index time so that the index structure is identical across DCO
variants.

### 3. Search

```bash
# IVF
SUBMODE=baseline bash Search_ivf_otde.sh        # FDScanning baseline
SUBMODE=dade     bash Search_ivf_otde.sh        # OTDE (default)

# HNSW
SUBMODE=baseline   bash Search_hnsw_otde.sh
SUBMODE=adsampling bash Search_hnsw_otde.sh
SUBMODE=dade       bash Search_hnsw_otde.sh
SUBMODE=ewca_dade  bash Search_hnsw_otde.sh     # OTDE (default)
```

Both search scripts accept the following environment variables:

| variable    | default | meaning |
|-------------|---------|---------|
| `K`         | `100`   | number of nearest neighbors |
| `SIG_LIST`  | `0.10`  | sigma values used in epsilon (space-separated) |
| `DELTA_D`   | `32`    | DADE incremental scanning step |

Example: run K=20 and K=100 in sequence for OTDE on HNSW:

```bash
for k in 100 20; do
    K=$k SUBMODE=ewca_dade bash Search_hnsw_otde.sh
done
```

####  Hyper-parameter Sweep

`script/sweep_eps_all.sh` runs the full pipeline
(`srgw_ot_tuned_dist.py` → `Getepsilon_srgw_tuned.py` → index → search) for
a list of OT regularization strengths, in parallel across datasets and
serially over `eps` within each dataset.

## Result Format

Search results are written to `./results/`. File names follow

```
./{dataset}_{algorithm}_{parameters}_{mode}.log
```

where `{mode}` is the DCO variant:

| mode | name      | DCO method                                     |
|------|-----------|------------------------------------------------|
| 0    | AKNN      | FDScanning (full-dimension scan, no early stop)|
| 1    | AKNN++    | ADSampling                                     |
| 2    | AKNN+     | ADSampling + post-checking                     |
| 3    | AKNN**    | DADE (PCA-based)                               |
| 4    | AKNN\*    | DADE \*                                        |
| 6    | OTDE      | OT-based orthogonal projection  |

Each line of a log file contains four numbers:

1. search parameter (`Nef` for HNSW, `Nprobe` for IVF)
2. recall (%)
3. average running time per query (μs)
4. total evaluated dimensionality

## Acknowledgement

This repository builds on **DADE**
(`https://github.com/Ur-Eine/DADE`, VLDB 2025), which itself builds on
**ADSampling** (`https://github.com/gaoj0017/ADSampling`, SIGMOD 2023).
The IVF / HNSW backbones, the `dade.h` DCO scaffold, and parts of the
preprocessing scripts are inherited from these repositories. If you find
this work useful, please consider citing DADE and ADSampling as well.

## License

This repository follows the same license as DADE. Please refer to the
`LICENSE` file.
