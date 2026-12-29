#!/bin/bash
#SBATCH --job-name=pipeline_process_cases
#SBATCH --account=mppoc
#SBATCH --partition=standard
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.out
# CPU machine. Submitter only: queues the processing job and exits.
#   sbatch run_pipeline_process_cases_kestrel.sh   (or bash ... on a CPU login node)
# Combined processing pass (no simulations) over every case family in CASE_SAVE_DIR, so the
# "relative to persistence" results, plots and wind-variability tables compare the ML families
# (15-18) with the baselines (19, 20, 22) and the persistence baseline (23).
#
# CPU job. Called at the end of run_pipeline_baselines_cpu_kestrel.sh with its case-study job ids;
# run_pipeline_ml_gpu_kestrel.sh (GPU machine) only records its case-study job ids in the same file.
# Can also be run on its own on the CPU machine, e.g. once the GPU case studies finished:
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

if [ -n "${SLURM_JOB_ID:-}" ]; then
    for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
fi

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
WHOC_ROOT=${WHOC_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller}
FILTER_TIME_CONST=${FILTER_TIME_CONST:-30}
TAG=lpf${FILTER_TIME_CONST}s
if [ "${PREDICTION_LENGTH:-30}/${CONTEXT_LENGTH:-600}/${RESAMPLE_FREQ:-30}" = "60/1200/15" ]; then RES_TAG=${TAG}; else RES_TAG=${TAG}_pred${PREDICTION_LENGTH:-30}s_ctx${CONTEXT_LENGTH:-600}s_f${RESAMPLE_FREQ:-30}s; fi   # result folders per model settings
CASE_SAVE_DIR=${CASE_SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies_${RES_TAG}/}
PROCESS_CASE_IDS=${PROCESS_CASE_IDS:-"15 16 17 18 19 20 22 23"}
MODEL_CONFIG=${MODEL_CONFIG:-${WF_ROOT}/config/training/kestrel_fixes/training_inputs_kestrel_awaken_pred_svr_${TAG}.yaml}
CGS='10,32,566,578,636,645,646,660,664,666,672,673,674,677,679,683,685,710,719,742,745,746,752,753,759,760,777,779,1010,1180'
JOB_NAME=process_cases_${TAG}
JOBIDS_LOG=${CASE_SAVE_DIR%/}/.case_study_jobids

mkdir -p "${CASE_SAVE_DIR}"
if [ "${DRY_RUN:-0}" != "1" ]; then
    for jid in "$@"; do echo "${jid}" >> "${JOBIDS_LOG}"; done
fi

NOT_QUEUED=()
if [ "${DRY_RUN:-0}" = "1" ]; then
    WAIT_FOR=("$@")
else
    # cancel an earlier, still-pending processing job; keep only case-study jobs still in the queue
    scancel --name="${JOB_NAME}" --state=PENDING --user="${USER}" || true
    WAIT_FOR=()
    if [ -f "${JOBIDS_LOG}" ]; then
        while read -r jid; do
            [ -n "${jid}" ] || continue
            if [ -n "$(squeue -h -j "${jid}" -o %i 2>/dev/null)" ]; then
                WAIT_FOR+=("${jid}")
            else
                NOT_QUEUED+=("${jid}")
            fi
        done < <(sort -u "${JOBIDS_LOG}")
    fi
fi

if [ ${#NOT_QUEUED[@]} -gt 0 ]; then
    echo "Recorded case-study jobs not in this machine's queue (finished, or not visible from here): ${NOT_QUEUED[*]}"
    echo "If GPU case studies are still running, run this script again after they finish."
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
LOG_DIR=${PIPELINE_LOG_DIR:-${CASE_SAVE_DIR%/}/slurm_logs}
mkdir -p "${LOG_DIR}"
cmd=("${cmd[0]}" --output="${LOG_DIR}/%x_%j.out" "${cmd[@]:1}")

cd "${WHOC_ROOT}/whoc/case_studies"
if [ "${DRY_RUN:-0}" = "1" ]; then
    printf 'DRY_RUN: (cd %q &&' "$PWD"; printf ' %q' "${cmd[@]}"; echo ")"
else
    jid=$("${cmd[0]}" --parsable "${cmd[@]:1}")
    echo "=== processing job ${jid} (case families ${PROCESS_CASE_IDS}) after: ${WAIT_FOR[*]:-nothing} -> ${CASE_SAVE_DIR}"
    echo "    log: ${LOG_DIR}/${JOB_NAME}_${jid}.out"
fi
