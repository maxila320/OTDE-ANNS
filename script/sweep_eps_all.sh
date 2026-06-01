#!/bin/bash

set -u
set -o pipefail

EPS_LIST="${EPS_LIST:-0.3 0.8 0.01 0.05}"
DATASETS="${DATASETS:-sift}"
SIG_LIST="${SIG_LIST:-0.10}"
K_LIST="${K_LIST:-100 20}"

MAX_PARALLEL="${MAX_PARALLEL:-8}"
THREADS_PER_JOB="${THREADS_PER_JOB:-30}"
SEARCH_SERIAL="${SEARCH_SERIAL:-1}"
C_IVF="${C_IVF:-4096}"

IVF_VARIANTS="${IVF_VARIANTS:-+ ++}"
HNSW_SUBMODES="${HNSW_SUBMODES:-srgw_dade srgw_dade_plus}"

PROJECT_ROOT="${PROJECT_ROOT:-../}"

declare -A DIM_MAP
DIM_MAP["sift"]=128


SKIP_SRGW="${SKIP_SRGW:-0}"
SKIP_GETEPS="${SKIP_GETEPS:-0}"
SKIP_IVF="${SKIP_IVF:-0}"
SKIP_HNSW="${SKIP_HNSW:-0}"

DATA_PY_DIR="../data"
SCRIPT_DIR="./"
RESULT_SRC="../results"
SWEEP_OUT="../results/results_sweep_2"

SRGW_PY_NAME="${SRGW_PY_NAME:-srgw_ot_tuned_dist.py}"
GETEPS_PY_NAME="${GETEPS_PY_NAME:-Getepsilon_srgw_tuned.py}"

SRGW_PY="${DATA_PY_DIR}/${SRGW_PY_NAME}"
GETEPS_PY="${DATA_PY_DIR}/${GETEPS_PY_NAME}"
IVF_INDEX_SH="${SCRIPT_DIR}/Index_ivf_otde.sh"
IVF_SEARCH_SH="${SCRIPT_DIR}/Search_ivf_otde.sh"
HNSW_INDEX_SH="${SCRIPT_DIR}/Index_hnsw_otde.sh"
HNSW_SEARCH_SH="${SCRIPT_DIR}/Search_hnsw_otde.sh"

for f in "${SRGW_PY}" "${GETEPS_PY}" \
         "${IVF_INDEX_SH}" "${IVF_SEARCH_SH}" \
         "${HNSW_INDEX_SH}" "${HNSW_SEARCH_SH}"; do
    if [ ! -f "${f}" ]; then
        echo "ERROR: missing file ${f}"
        exit 1
    fi
done

mkdir -p "${SWEEP_OUT}" "${RESULT_SRC}"

SEARCH_LOCK="${SWEEP_OUT}/.search.lock"
: > "${SEARCH_LOCK}"

GLOBAL_SUMMARY="${SWEEP_OUT}/sweep_summary.log"
GLOBAL_FAIL="${SWEEP_OUT}/sweep_failures.log"
: > "${GLOBAL_SUMMARY}"
: > "${GLOBAL_FAIL}"

run_dataset() {
    local ds="$1"
    local d="${DIM_MAP[${ds}]}"
    local d_list="${d}"

    local dslog="${SWEEP_OUT}/${ds}"
    mkdir -p "${dslog}"
    local LOG="${dslog}/run.log"
    local FAIL="${dslog}/failures.log"
    local archive_dir="${dslog}"
    : > "${LOG}"
    : > "${FAIL}"

    export OMP_NUM_THREADS="${THREADS_PER_JOB}"
    export OPENBLAS_NUM_THREADS="${THREADS_PER_JOB}"
    export MKL_NUM_THREADS="${THREADS_PER_JOB}"
    export NUMEXPR_NUM_THREADS="${THREADS_PER_JOB}"

    say()  { echo "$(date '+%H:%M:%S') [$ds] $*" | tee -a "${LOG}"; }
    fail() { echo "FAIL ds=$ds eps=$1 step=$2 rc=$3" | tee -a "${FAIL}" >> "${GLOBAL_FAIL}"; }

    say "=== START ds=${ds} D=${d} ==="

    local eps
    for eps in ${EPS_LIST}; do
        local t0; t0=$(date +%s)
        say "--- eps=${eps} ---"

        if [ "${SKIP_SRGW}" != "1" ]; then
            say "  [1] SRGW"
            ( cd "${DATA_PY_DIR}" && \
              OT_DATASETS="${ds}" OT_DMAX="${d}" OT_DLIST="${d_list}" OT_EPS="${eps}" \
              python3 "${SRGW_PY_NAME}" ) >> "${LOG}" 2>&1
            rc=$?; [ $rc -ne 0 ] && { fail "${eps}" SRGW $rc; continue; }
        fi

        if [ "${SKIP_GETEPS}" != "1" ]; then
            say "  [2] Getepsilon"
            ( cd "${DATA_PY_DIR}" && \
              OT_DATASET="${ds}" OT_DTARGETS="${d}" \
              python3 "${GETEPS_PY_NAME}" ) >> "${LOG}" 2>&1
            rc=$?; [ $rc -ne 0 ] && { fail "${eps}" Getepsilon $rc; continue; }
        fi

        if [ "${SKIP_IVF}" != "1" ]; then
            local rc_ivf=0
            local first_ivf=1
            local v
            for v in ${IVF_VARIANTS}; do
                local vlabel skip_centroid search_sub
                if [ "${v}" = "++" ]; then
                    vlabel="++"; search_sub="dade_pp"
                else
                    vlabel="+";  search_sub="dade"
                fi

                if [ "${first_ivf}" = "1" ]; then skip_centroid=0; else skip_centroid=1; fi

                say "  [3-idx] IVF index ${vlabel} (adaptive, skip_centroid=${skip_centroid})"
                ( cd "${SCRIPT_DIR}" && \
                  IVF_VARIANT="${v}" DATASETS="${ds}" D_FULL="${d}" C="${C_IVF}" \
                  SKIP_CENTROID="${skip_centroid}" \
                  bash "${IVF_INDEX_SH}" ) >> "${LOG}" 2>&1
                rc=$?; [ $rc -ne 0 ] && { fail "${eps}" IVF_index_${vlabel} $rc; rc_ivf=$rc; first_ivf=0; continue; }
                first_ivf=0

                say "  [3-srch] IVF search ${vlabel} (SUBMODE=${search_sub})"
                local k
                for k in ${K_LIST}; do
                    say "      IVF search ${vlabel} K=${k}"
                    run_search "${IVF_SEARCH_SH}" \
                        "DATASETS=\"${ds}\" D_FULL=${d} C=${C_IVF} SUBMODE=${search_sub} K=${k} SIG_LIST=\"${SIG_LIST}\""
                    rc=$?; [ $rc -ne 0 ] && { fail "${eps}" IVF_search_${vlabel}_K${k} $rc; rc_ivf=$rc; }
                done
            done
            [ $rc_ivf -ne 0 ] && continue
        fi

        if [ "${SKIP_HNSW}" != "1" ]; then
            say "  [4-idx] HNSW index (srgw, shared by +/++)"
            ( cd "${SCRIPT_DIR}" && \
              DATASETS="${ds}" D_FULL="${d}" ADAPTIVE=srgw FORCE_REBUILD=1 \
              bash "${HNSW_INDEX_SH}" ) >> "${LOG}" 2>&1
            rc=$?; [ $rc -ne 0 ] && { fail "${eps}" HNSW_index $rc; continue; }

            local rc_hnsw=0
            local sub
            for sub in ${HNSW_SUBMODES}; do
                say "  [4-srch] HNSW search ${sub}"
                local k
                for k in ${K_LIST}; do
                    say "      HNSW search ${sub} K=${k}"
                    run_search "${HNSW_SEARCH_SH}" \
                        "DATASETS=\"${ds}\" D_FULL=${d} SUBMODE=${sub} K=${k} SIG_LIST=\"${SIG_LIST}\""
                    rc=$?; [ $rc -ne 0 ] && { fail "${eps}" HNSW_search_${sub}_K${k} $rc; rc_hnsw=$rc; }
                done
            done
            [ $rc_hnsw -ne 0 ] && continue
        fi

        archive_round "${ds}" "${eps}" "${archive_dir}"

        local t1; t1=$(date +%s)
        say "  eps=${eps} DONE ($((t1-t0))s)"
    done

    say "=== END ds=${ds} ==="
}

run_search() {
    local script="$1" envs="$2"
    if [ "${SEARCH_SERIAL}" = "1" ]; then
        ( flock 9
          cd "${SCRIPT_DIR}" && eval "${envs} bash \"${script}\""
        ) 9>"${SEARCH_LOCK}" >> "${LOG}" 2>&1
    else
        ( cd "${SCRIPT_DIR}" && eval "${envs} bash \"${script}\"" ) >> "${LOG}" 2>&1
    fi
}

archive_round() {
    local ds="$1" eps="$2" dst="$3"
    local moved=0 f base
    shopt -s nullglob
    for f in "${RESULT_SRC}/${ds}"_SRGW_DADE_*.log \
             "${RESULT_SRC}/${ds}"_SRGW_C*_baseline.log \
             "${RESULT_SRC}/${ds}"_HNSW_*.log; do
        base="$(basename "${f}" .log)"
        mv "${f}" "${dst}/${base}_eps${eps}.log"
        moved=$((moved+1))
    done
    shopt -u nullglob
    echo "$(date '+%H:%M:%S') [$ds]   archived ${moved} log(s) eps=${eps}" | tee -a "${LOG}"
}

{
    echo "=================================================="
    echo " parallel eps sweep (IVF +/++ & HNSW ++/+)"
    echo " DATASETS        = ${DATASETS}"
    echo " EPS_LIST        = ${EPS_LIST}"
    echo " SIG_LIST        = ${SIG_LIST}"
    echo " K_LIST          = ${K_LIST}"
    echo " C_IVF           = ${C_IVF}"
    echo " IVF_VARIANTS    = ${IVF_VARIANTS}"
    echo " HNSW_SUBMODES   = ${HNSW_SUBMODES}"
    echo " MAX_PARALLEL    = ${MAX_PARALLEL}"
    echo " THREADS_PER_JOB = ${THREADS_PER_JOB}"
    echo " SEARCH_SERIAL   = ${SEARCH_SERIAL} (1=serialized search for cleaner timing)"
    echo " SRGW_PY         = ${SRGW_PY_NAME}"
    echo " GETEPS_PY       = ${GETEPS_PY_NAME}"
    echo " started at      = $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================================="
} | tee "${GLOBAL_SUMMARY}"

TOTAL_START=$(date +%s)

running=0
pids=()
for ds in ${DATASETS}; do
    if [ -z "${DIM_MAP[${ds}]+x}" ]; then
        echo "ERROR: no dimensionality mapping for ${ds}; skipped" | tee -a "${GLOBAL_SUMMARY}"
        echo "FAIL ds=${ds} eps=- step=preflight rc=no-dim" >> "${GLOBAL_FAIL}"
        continue
    fi

    run_dataset "${ds}" &
    pids+=($!)
    echo "$(date '+%H:%M:%S') launched ${ds} (pid $!)" | tee -a "${GLOBAL_SUMMARY}"

    running=$((running+1))
    if [ "${running}" -ge "${MAX_PARALLEL}" ]; then
        wait -n
        running=$((running-1))
    fi
done

wait

TOTAL_END=$(date +%s)
{
    echo ""
    echo "=================================================="
    echo " sweep finished"
    echo " total time = $((TOTAL_END - TOTAL_START))s"
    echo " failures   = $(wc -l < "${GLOBAL_FAIL}") (see ${GLOBAL_FAIL})"
    echo " per-dataset logs: ${SWEEP_OUT}/<ds>/run.log"
    echo " archived results: ${SWEEP_OUT}/<ds>/*_eps*.log"
    echo " ended at   = $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=================================================="
} | tee -a "${GLOBAL_SUMMARY}"

[ -s "${GLOBAL_FAIL}" ] && exit 2
exit 0