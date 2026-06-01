#!/bin/bash

set -euo pipefail
cd ..

echo ">>> Compiling Search_hnsw..."
g++ ./src/Search_hnsw.cpp \
    -O3 -march=native -std=c++17 \
    -o ./src/Search_hnsw -I ./src/

K="${K:-100}"
DELTA_D=32

SUBMODE="${SUBMODE:-srgw_dade}"
SIG_LIST="${SIG_LIST:-0.10}"

M="${M:-16}"
EF_CONSTRUCTION="${EF_CONSTRUCTION:-500}"
D_FULL="${D_FULL:-960}"
DATA_ROOT="${DATA_ROOT:-../data}"

read -r -a DATASETS <<< "${DATASETS:-gist}"
if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "ERROR: DATASETS is empty. Please specify it with DATASETS=\"msong\"" >&2
    exit 1
fi

result_root="./results"
mkdir -p "${result_root}"

echo ""
echo "SUBMODE     = ${SUBMODE}"
echo "DATASETS    = ${DATASETS[*]}"
echo "SIG_LIST    = ${SIG_LIST}"
echo "D_FULL      = ${D_FULL}"
echo "DELTA_D     = ${DELTA_D}"
echo "M           = ${M}  efC = ${EF_CONSTRUCTION}"
echo "DATA_ROOT   = ${DATA_ROOT}"
echo ""

for dataset in "${DATASETS[@]}"; do
    data_dir="${DATA_ROOT}/${dataset}"
    query="${data_dir}/${dataset}_query.fvecs"
    gnd="${data_dir}/${dataset}_groundtruth.ivecs"

    [ -f "${query}" ] || { echo "ERROR: ${query} does not exist"; exit 1; }
    [ -f "${gnd}" ]   || { echo "ERROR: ${gnd} does not exist"; exit 1; }
    [ -x ./src/Search_hnsw ] || { echo "ERROR: ./src/Search_hnsw does not exist. Compilation may have failed."; exit 1; }

    echo "================================================================"
    echo " Dataset=${dataset}  SUBMODE=${SUBMODE}"
    echo "================================================================"

    case "${SUBMODE}" in
        baseline)
            index="${data_dir}/${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            [ -f "${index}" ] || { echo "  ERROR: ${index} does not exist"
                                   echo "    Please run first: ADAPTIVE=baseline bash script/Index_hnsw_otde.sh"; continue; }

            res="${result_root}/${dataset}_HNSW_baseline_M${M}_ef${EF_CONSTRUCTION}_K${K}.log"
            : > "${res}"
            ./src/Search_hnsw \
                -d 0 \
                -i "${index}" \
                -q "${query}" \
                -g "${gnd}" \
                -r "${res}" \
                -k "${K}" \
                -p "${DELTA_D}"
            echo "  [ef recall(%) time(us) dims]"
            tail -5 "${res}" | awk '{printf "    %s\n", $0}'
            ;;

        adsampling)
            index="${data_dir}/O${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            P_file="${data_dir}/${dataset}_orth_matrix.fvecs"
            [ -f "${index}" ]  || { echo "  ERROR: ${index} does not exist"
                                    echo "    Please run first: ADAPTIVE=adsampling bash script/Index_hnsw_otde.sh"; continue; }
            [ -f "${P_file}" ] || { echo "  ERROR: ${P_file} does not exist (random orthogonal matrix)"; continue; }

            res="${result_root}/${dataset}_HNSW_ADS_M${M}_ef${EF_CONSTRUCTION}_K${K}.log"
            : > "${res}"
            ./src/Search_hnsw \
                -d 1 \
                -i "${index}" \
                -q "${query}" \
                -g "${gnd}" \
                -r "${res}" \
                -t "${P_file}" \
                -k "${K}" \
                -p "${DELTA_D}"
            echo "  [ef recall(%) time(us) dims]"
            tail -5 "${res}" | awk '{printf "    %s\n", $0}'
            ;;

        dade)
            index="${data_dir}/P${dataset}_hnsw_M${M}_ef${EF_CONSTRUCTION}.index"
            P_file="${data_dir}/${dataset}_pca_matrix.fvecs"
            L_file="${data_dir}/${dataset}_pca_lmd.fvecs"
            E_file="${data_dir}/${dataset}_pca_eps.fvecs"
            [ -f "${index}" ]  || { echo "  ERROR: ${index} does not exist"
                                    echo "    Please run first: ADAPTIVE=dade bash script/Index_hnsw_otde.sh"; continue; }
            [ -f "${P_file}" ] || { echo "  ERROR: ${P_file} does not exist (PCA matrix)"; continue; }
            [ -f "${L_file}" ] || { echo "  ERROR: ${L_file} does not exist (PCA eigenvalues)"; continue; }
            [ -f "${E_file}" ] || { echo "  ERROR: ${E_file} does not exist (PCA per-prefix epsilon)"; continue; }

            res="${result_root}/${dataset}_HNSW_DADE_M${M}_ef${EF_CONSTRUCTION}_K${K}.log"
            : > "${res}"
            ./src/Search_hnsw \
                -d 3 \
                -i "${index}" \
                -q "${query}" \
                -g "${gnd}" \
                -r "${res}" \
                -t "${P_file}" \
                -l "${L_file}" \
                -s "${E_file}" \
                -k "${K}" \
                -p "${DELTA_D}"
            echo "  [ef recall(%) time(us) dims]"
            tail -5 "${res}" | awk '{printf "    %s\n", $0}'
            ;;

        srgw_dade | srgw_dade_plus)
            index="${data_dir}/GW${dataset}_${D_FULL}_hnsw_M${M}_ef${EF_CONSTRUCTION}_srgw.index"
            srgw_query="${data_dir}/GW${dataset}_${D_FULL}_query.fvecs"
            srgw_lmd="${data_dir}/LMD_E${dataset}_${D_FULL}.fvecs"

            if [ "${SUBMODE}" = "srgw_dade_plus" ]; then
                d_flag=7; vtag="SRGW_DADE_plus"
            else
                d_flag=6; vtag="SRGW_DADE"
            fi

            [ -f "${index}" ]      || { echo "  ERROR: ${index} does not exist"
                                        echo "    Please run first: ADAPTIVE=srgw bash script/Index_hnsw_otde.sh"; continue; }
            [ -f "${srgw_query}" ] || { echo "  ERROR: ${srgw_query} does not exist"
                                        echo "    Please run first: OT_DATASETS=${dataset} python data/SRGW_OT_tuned.py"; continue; }
            [ -f "${srgw_lmd}" ]   || { echo "  ERROR: ${srgw_lmd} does not exist. SRGW_OT_tuned.py should generate it."; continue; }

            for sig in ${SIG_LIST}; do
                srgw_eps="${data_dir}/E_${D_FULL}/full_${sig}.fvecs"

                res="${result_root}/${dataset}_HNSW_${vtag}_M${M}_ef${EF_CONSTRUCTION}_K${K}_d${D_FULL}_sig${sig}.log"
                : > "${res}"

                eps_arg=""
                if [ -f "${srgw_eps}" ]; then
                    eps_arg="--ewca_eps_path ${srgw_eps}"
                else
                    echo "  WARN: ${srgw_eps} does not exist. Using eps=0 with the exact threshold; recall is unaffected."
                    echo "    Optional: OT_DATASET=${dataset} python data/Getepsilon_srgw_tuned.py"
                fi

                echo "  result: ${res}  (sig=${sig}, variant=${SUBMODE}, -d ${d_flag})"
                ./src/Search_hnsw \
                    -d ${d_flag} \
                    -i "${index}" \
                    -q "${srgw_query}" \
                    -g "${gnd}" \
                    -r "${res}" \
                    -k "${K}" \
                    -p "${DELTA_D}" \
                    --ewca_lmd_path "${srgw_lmd}" \
                    ${eps_arg}

                echo "  [ef recall(%) time(us) dims_scanned]"
                tail -5 "${res}" | awk '{printf "    %s\n", $0}'
            done
            ;;

        *)
            echo "  ERROR: SUBMODE=${SUBMODE} is not supported"
            echo "         Valid values: baseline / adsampling / dade / srgw_dade / srgw_dade_plus"
            exit 1
            ;;
    esac
done

echo ""
echo "=========================================="
echo "HNSW ${SUBMODE} search completed. Result directory: ${result_root}"