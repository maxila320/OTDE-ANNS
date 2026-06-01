#!/bin/bash

set -euo pipefail
cd ..

echo ">>> Compiling index_ivf..."
g++ -o ./src/index_ivf ./src/index_ivf.cpp -I ./src/ -O3 -std=c++17

C="${C:-4096}"
D_FULL="${D_FULL:-960}"
DATA_ROOT="${DATA_ROOT:-../data}"
SKIP_CENTROID="${SKIP_CENTROID:-0}"

read -r -a DATASETS <<< "${DATASETS:-gist}"
if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "ERROR: DATASETS is empty. Please specify it with DATASETS=\"msong\"" >&2
    exit 1
fi

DIMENSIONS=("${D_FULL}")

IVF_VARIANT="${IVF_VARIANT:-+}"
if [ "${IVF_VARIANT}" = "++" ]; then
    ADAPTIVE=6
    INDEX_SUFFIX="ewca_pp"
else
    ADAPTIVE=5
    INDEX_SUFFIX="ewca"
fi

echo ""
echo "IVF_VARIANT = ${IVF_VARIANT}  -> adaptive=${ADAPTIVE}, index suffix=${INDEX_SUFFIX}"
echo "DATASETS    = ${DATASETS[*]}"
echo "D_FULL      = ${D_FULL}"
echo "C           = ${C}"
echo "DATA_ROOT   = ${DATA_ROOT}"
echo "SKIP_CENTROID = ${SKIP_CENTROID}"
echo ""

if [ "${SKIP_CENTROID}" != "1" ]; then
    echo ">>> Step 1: Computing centroids in the projected space (random sampling, C=${C})..."
    export OTDE_C="${C}"
    export OTDE_DATASETS="${DATASETS[*]}"
    export OTDE_DIMENSIONS="${D_FULL}"
    export OTDE_DATA_ROOT="${DATA_ROOT}"

    python3 - <<'EOFPYTHON'
import os, struct
import numpy as np

os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"]      = "4"
os.environ["MKL_NUM_THREADS"]      = "4"

def read_fvecs(fn):
    fv = np.fromfile(fn, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dim = fv.view(np.int32)[0]
    return fv.reshape(-1, 1 + dim)[:, 1:].copy()

def write_fvecs(fn, data):
    os.makedirs(os.path.dirname(fn) or ".", exist_ok=True)
    data = np.asarray(data, dtype=np.float32)
    with open(fn, "wb") as fp:
        for y in data:
            fp.write(struct.pack("I", y.shape[0]))
            fp.write(y.tobytes())

C          = int(os.environ["OTDE_C"])
DATASETS   = os.environ["OTDE_DATASETS"].split()
DIMENSIONS = [int(x) for x in os.environ["OTDE_DIMENSIONS"].split()]
DATA_ROOT  = os.environ["OTDE_DATA_ROOT"]

for dataset in DATASETS:
    for d in DIMENSIONS:
        data_file     = f"{DATA_ROOT}/{dataset}/GW{dataset}_{d}_base.fvecs"
        centroid_file = f"{DATA_ROOT}/{dataset}/GW{dataset}_{d}_centroid_{C}.fvecs"

        if not os.path.exists(data_file):
            print(f"  SKIP: {data_file} not found")
            continue
        if os.path.exists(centroid_file):
            print(f"  DELETE (rebuild): {centroid_file}")
            os.remove(centroid_file)

        Y = read_fvecs(data_file)
        N, D_proj = Y.shape
        print(f"  [{dataset} d={d}] N={N}, D={D_proj}")

        np.random.seed(0)
        idx = np.random.choice(N, min(C, N), replace=False)
        centroids = Y[idx].astype(np.float32)
        write_fvecs(centroid_file, centroids)
        print(f"    Saved: {centroid_file}  shape={centroids.shape}")

print("Centroid computation completed.")
EOFPYTHON
else
    echo ">>> Step 1: SKIPPED (SKIP_CENTROID=1, reusing existing centroids)"
fi

echo ""
echo ">>> Step 2: Building IVF index (adaptive=${ADAPTIVE})..."

for dataset in "${DATASETS[@]}"; do
    data_dir="${DATA_ROOT}/${dataset}"

    for d in "${DIMENSIONS[@]}"; do
        echo ""
        echo "  --- ${dataset}  d=${d} ---"

        data_file="${data_dir}/GW${dataset}_${d}_base.fvecs"
        centroid_file="${data_dir}/GW${dataset}_${d}_centroid_${C}.fvecs"
        index_file="${data_dir}/GW${dataset}_${d}_ivf_${C}_${INDEX_SUFFIX}.index"

        if [ ! -f "${data_file}" ]; then
            echo "  ERROR: ${data_file} does not exist"
            echo "    Please run first: OT_DATASETS=${dataset} python data/SRGW_OT_tuned.py"
            continue
        fi
        if [ ! -f "${centroid_file}" ]; then
            echo "  ERROR: ${centroid_file} does not exist. Step 1 failed, or SKIP_CENTROID=1 was used before centroids were built."
            continue
        fi
        if [ -f "${index_file}" ]; then
            echo "  DELETE (rebuild): ${index_file}"
            rm -f "${index_file}"
        fi

        echo "  data    : ${data_file}"
        echo "  centroid: ${centroid_file}"
        echo "  index   : ${index_file}"
        ./src/index_ivf \
            -d "${data_file}" \
            -c "${centroid_file}" \
            -i "${index_file}" \
            -a "${ADAPTIVE}"
        echo "  Done: ${index_file}"
    done
done

echo ""
echo "=========================================="
echo "SRGW IVF index construction completed (variant=${IVF_VARIANT}, suffix=${INDEX_SUFFIX})"
for dataset in "${DATASETS[@]}"; do
    ls -lh "${DATA_ROOT}/${dataset}/GW${dataset}_"*"_ivf_${C}_${INDEX_SUFFIX}.index" 2>/dev/null \
        || echo "  (${dataset}: ${INDEX_SUFFIX} index not found)"
done