#!/bin/bash

set -euo pipefail
cd ..

echo ">>> Compiling index_hnsw..."
g++ -o ./src/index_hnsw ./src/index_hnsw.cpp -I ./src/ -O3 -std=c++17

M="${M:-16}"
EF_CONSTRUCTION="${EF_CONSTRUCTION:-500}"
D_FULL="${D_FULL:-960}"
ADAPTIVE="${ADAPTIVE:-srgw}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
DATA_ROOT="${DATA_ROOT:-../data}"

read -r -a DATASETS <<< "${DATASETS:-gist}"
if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "ERROR: DATASETS is empty. Please specify it with DATASETS=\"msong\"" >&2
    exit 1
fi

echo ""
echo "DATASETS        = ${DATASETS[*]}"
echo "M               = ${M}"
echo "efConstruction  = ${EF_CONSTRUCTION}"
echo "ADAPTIVE        = ${ADAPTIVE}"
echo "D_FULL (srgw)   = ${D_FULL}"
echo "FORCE_REBUILD   = ${FORCE_REBUILD}"
echo "DATA_ROOT       = ${DATA_ROOT}"
echo ""

for dataset in "${DATASETS[@]}"; do
    data_dir="${DATA_ROOT}/${dataset}"

    echo ""
    echo "  --- ${dataset}  ADAPTIVE=${ADAPTIVE} ---"

    case "${ADAPTIVE}" in
        baseline)
            data_file="${data_dir}/${dataset}_base.fvecs"
            index_file="${data_dir}/${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            ;;
        adsampling)
            data_file="${data_dir}/O${dataset}_base.fvecs"
            index_file="${data_dir}/O${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            ;;
        dade)
            data_file="${data_dir}/P${dataset}_base.fvecs"
            index_file="${data_dir}/P${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            ;;
        srgw)
            data_file="${data_dir}/GW${dataset}_${D_FULL}_base.fvecs"
            index_file="${data_dir}/GW${dataset}_${D_FULL}_hnsw_M${M}_ef${EF_CONSTRUCTION}_srgw.index"
            ;;
        *)
            echo "ERROR: ADAPTIVE=${ADAPTIVE} is not supported"
            echo "       Valid values: baseline / adsampling / dade / srgw"
            exit 1
            ;;
    esac

    if [ ! -f "${data_file}" ]; then
        echo "  ERROR: ${data_file} does not exist"
        case "${ADAPTIVE}" in
            adsampling) echo "    Please generate O{ds}_base.fvecs first, i.e., data after random orthogonal rotation" ;;
            dade)       echo "    Please generate P{ds}_base.fvecs first, i.e., data after PCA rotation" ;;
            srgw)       echo "    Please run: OT_DATASETS=${dataset} python data/SRGW_OT_tuned.py" ;;
        esac
        continue
    fi

    if [ -f "${index_file}" ]; then
        if [ "${FORCE_REBUILD}" = "1" ]; then
            echo "  REBUILD (FORCE): rm ${index_file}"
            rm -f "${index_file}"
        else
            echo "  EXISTS (skip): ${index_file}"
            echo "    To rebuild, set FORCE_REBUILD=1 or remove ${index_file} first"
            continue
        fi
    fi

    echo "  data    : ${data_file}"
    echo "  index   : ${index_file}"
    ./src/index_hnsw \
        -d "${data_file}" \
        -i "${index_file}" \
        -m "${M}" \
        -e "${EF_CONSTRUCTION}"
    echo "  Done: ${index_file}"
done

echo ""
echo "=========================================="
echo "HNSW ${ADAPTIVE} index construction completed"