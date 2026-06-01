#!/bin/bash

set -euo pipefail
cd ..

echo ">>> Compiling search_ivf..."
g++ ./src/Search_ivf.cpp \
    -O3 -march=native -std=c++17 \
    -o ./src/Search_ivf -I ./src/

K="${K:-100}"
DELTA_D=32

SUBMODE="${SUBMODE:-dade}"
SIG_LIST="${SIG_LIST:-0.10}"

D_FULL="${D_FULL:-960}"
C="${C:-4096}"
DATA_ROOT="${DATA_ROOT:-../data}"

read -r -a DATASETS <<< "${DATASETS:-gist}"
if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "ERROR: DATASETS is empty. Please specify it with DATASETS=\"msong\"" >&2
    exit 1
fi

result_root="./results"
mkdir -p "${result_root}"

echo ""
echo "SUBMODE  = ${SUBMODE}"
echo "DATASETS = ${DATASETS[*]}"
echo "SIG_LIST = ${SIG_LIST}"
echo "D_FULL   = ${D_FULL}"
echo "C        = ${C}"
echo "DELTA_D  = ${DELTA_D}"
echo "DATA_ROOT= ${DATA_ROOT}"
echo ""

for dataset in "${DATASETS[@]}"; do
    data_dir="${DATA_ROOT}/${dataset}"

    if [ "${SUBMODE}" = "dade_pp" ]; then
        index="${data_dir}/GW${dataset}_${D_FULL}_ivf_${C}_ewca_pp.index"
    else
        index="${data_dir}/GW${dataset}_${D_FULL}_ivf_${C}_ewca.index"
    fi

    query="${data_dir}/GW${dataset}_${D_FULL}_query.fvecs"
    gnd="${data_dir}/${dataset}_groundtruth.ivecs"

    echo "================================================================"
    echo " Dataset=${dataset}  C=${C}  D_FULL=${D_FULL}  SUBMODE=${SUBMODE}"
    echo "================================================================"

    if [ ! -f "${index}" ]; then
        echo "  ERROR: ${index} does not exist"
        if [ "${SUBMODE}" = "dade_pp" ]; then
            echo "    Please run first: IVF_VARIANT=++ bash script/Index_ivf_otde.sh"
        else
            echo "    Please run first: IVF_VARIANT=+ bash script/Index_ivf_otde.sh"
        fi
        continue
    fi
    if [ ! -f "${query}" ]; then
        echo "  ERROR: ${query} does not exist"
        echo "    Please run first: OT_DATASETS=${dataset} python data/SRGW_OT_tuned.py"
        continue
    fi

    if [ "${SUBMODE}" = "baseline" ]; then
        res="${result_root}/${dataset}_SRGW_C${C}_K${K}_d${D_FULL}_baseline.log"
        : > "${res}"
        echo "  result: ${res}"
        ./src/Search_ivf \
            -d 0 \
            -i "${index}" \
            -q "${query}" \
            -g "${gnd}" \
            -r "${res}" \
            -k "${K}" \
            -p "${DELTA_D}"
        echo "  [nprobe recall(%) time(us) dims]"
        tail -5 "${res}" | awk '{printf "    %s\n", $0}'

    elif [ "${SUBMODE}" = "dade" ] || [ "${SUBMODE}" = "dade_pp" ]; then
        ewca_lmd="${data_dir}/LMD_E${dataset}_${D_FULL}.fvecs"

        if [ "${SUBMODE}" = "dade_pp" ]; then
            vtag="SRGW_DADE_pp"; d_flag=7
        else
            vtag="SRGW_DADE";    d_flag=6
        fi

        if [ ! -f "${ewca_lmd}" ]; then
            echo "  ERROR: ${ewca_lmd} does not exist"
            echo "    Please run first: OT_DATASETS=${dataset} python data/SRGW_OT_tuned.py"
            continue
        fi

        for sig in ${SIG_LIST}; do
            ewca_eps="${data_dir}/E_${D_FULL}/full_${sig}.fvecs"

            res="${result_root}/${dataset}_${vtag}_C${C}_K${K}_d${D_FULL}_sig${sig}.log"
            : > "${res}"

            eps_arg=""
            if [ -f "${ewca_eps}" ]; then
                eps_arg="--ewca_eps_path ${ewca_eps}"
            else
                echo "  WARN: ${ewca_eps} does not exist. Using eps=0 with the exact threshold and no relaxation."
                echo "    Optional: OT_DATASET=${dataset} python data/Getepsilon_srgw_tuned.py"
            fi

            echo "  result: ${res}  (sig=${sig}, variant=${SUBMODE}, -d ${d_flag})"
            ./src/Search_ivf \
                -d ${d_flag} \
                -i "${index}" \
                -q "${query}" \
                -g "${gnd}" \
                -r "${res}" \
                -k "${K}" \
                -p "${DELTA_D}" \
                --ewca_lmd_path "${ewca_lmd}" \
                ${eps_arg}

            echo "  [nprobe recall(%) time(us) dims_scanned]"
            tail -5 "${res}" | awk '{printf "    %s\n", $0}'
        done
    else
        echo "  ERROR: SUBMODE=${SUBMODE} is not supported. Please use baseline / dade / dade_pp"
    fi
done

echo ""
echo "=========================================="
echo "SRGW IVF search completed. Result directory: ${result_root}"