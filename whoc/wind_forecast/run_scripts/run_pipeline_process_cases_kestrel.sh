#!/bin/bash
# Combined processing pass (no simulations) over every case family in CASE_SAVE_DIR, so the
# "relative to persistence" results, plots and wind-variability tables compare the ML families
# (15-18) with the baselines (19, 20, 22) and the persistence baseline (23).
#
# Called at the end of run_pipeline_ml_gpu_kestrel.sh and run_pipeline_baselines_cpu_kestrel.sh with
# the job ids of their case-study jobs; can also be run on its own, once both pipelines finished:
#   bash run_pipeline_process_cases_kestrel.sh                # process now
#   bash run_pipeline_process_cases_kestrel.sh <jid> ...      # process after these jobs end
#
# Each call records its job ids in ${CASE_SAVE_DIR}/.case_study_jobids, cancels a still-pending
# processing job from an earlier call, and submits a new one that waits (afterany) for every recorded
# case-study job still in the queue. So whichever pipeline is submitted last, a single processing job
# runs after the case studies of both.
#
# Environment variables: WF_ROOT, WHOC_ROOT, FILTER_TIME_CONST, CASE_SAVE_DIR as in the pipelines;
#   PROCESS_CASE_IDS  [15 16 17 18 19 20 22 23]
#   MODEL_CONFIG      any config on the filtered data (only its data is read) [generated SVR config]
#   DRY_RUN=1         print the sbatch command, submit nothing

set -euo pipefail

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
WHOC_ROOT=${WHOC_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller}
FILTER_TIME_CONST=${FILTER_TIME_CONST:-30}
TAG=lpf${FILTER_TIME_CONST}s
CASE_SAVE_DIR=${CASE_SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies_${TAG}/}
PROCESS_CASE_IDS=${PROCESS_CASE_IDS:-"15 16 17 18 19 20 22 23"}
MODEL_CONFIG=${MODEL_CONFIG:-${WF_ROOT}/config/training/kestrel_fixes/training_inputs_kestrel_awaken_pred_svr_${TAG}.yaml}
CGS='10,32,566,578,636,645,646,660,664,666,672,673,674,677,679,683,685,710,719,742,745,746,752,753,759,760,777,779,1010,1180'
JOB_NAME=process_cases_${TAG}
JOBIDS_LOG=${CASE_SAVE_DIR%/}/.case_study_jobids

mkdir -p "${CASE_SAVE_DIR}"
for jid in "$@"; do echo "${jid}" >> "${JOBIDS_LOG}"; done

if [ "${DRY_RUN:-0}" = "1" ]; then
    WAIT_FOR=("$@")
else
    # cancel an earlier, still-pending processing job; keep only case-study jobs still in the queue
    scancel --name="${JOB_NAME}" --state=PENDING --user="${USER}" || true
    WAIT_FOR=()
    if [ -f "${JOBIDS_LOG}" ]; then
        while read -r jid; do
            if [ -n "${jid}" ] && [ -n "$(squeue -h -j "${jid}" -o %i 2>/dev/null)" ]; then
                WAIT_FOR+=("${jid}")
            fi
        done < <(sort -u "${JOBIDS_LOG}")
    fi
fi

DEP=()
if [ ${#WAIT_FOR[@]} -gt 0 ]; then
    DEP=(--dependency="afterany:$(IFS=:; echo "${WAIT_FOR[*]}")")
fi

cmd=(sbatch "${DEP[@]}" --job-name="${JOB_NAME}" --time=24:00:00
     --export="ALL,CASE_IDS=${PROCESS_CASE_IDS},SAVE_DIR=${CASE_SAVE_DIR},RUN_FLAGS=none"
     bash_script_kestrel_cpu.sh "${MODEL_CONFIG}"
     -ps -rps -ras -cgs "${CGS}"
     -co "use_lut_filtered_wind_mag=false" -co "model_checkpoint=latest")

cd "${WHOC_ROOT}/whoc/case_studies"
if [ "${DRY_RUN:-0}" = "1" ]; then
    printf 'DRY_RUN: (cd %q &&' "$PWD"; printf ' %q' "${cmd[@]}"; echo ")"
else
    jid=$("${cmd[0]}" --parsable "${cmd[@]:1}")
    echo "=== processing job ${jid} (case families ${PROCESS_CASE_IDS}) after: ${WAIT_FOR[*]:-nothing} -> ${CASE_SAVE_DIR}"
fi
