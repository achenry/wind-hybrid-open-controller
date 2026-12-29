#!/bin/bash
#SBATCH --job-name=pipeline_ml_gpu
#SBATCH --account=mppoc
#SBATCH --partition=gpu-h100s
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.out
# GPU machine; submits only GPU jobs. Submitter only: this job just runs sbatch for the pipeline's jobs (a few minutes) and exits.
#   sbatch run_pipeline_ml_gpu_kestrel.sh            (or: bash run_pipeline_ml_gpu_kestrel.sh on a login node; DRY_RUN=1 to print commands only)
# GPU pipeline on Kestrel for Informer, Autoformer, Spacetimeformer and TACTiS, all on the low-pass
# filtered unsmoothed AWAKEN data:
#
#   1. retraining   wind-forecasting/.../train_latest_configs_kestrel.sh --filtered
#                   (most recent config + checkpoint hyperparameters per model, fixes branch)
#   2. validation I run_wind_forecasting_gpu.sh <model> <generated config>   (run_forecaster_validation.py)
#   3. validation II bash_script_kestrel_gpu.sh <case idx> <generated config> (run_case_studies.py)
#                   case families 15 informer, 16 autoformer, 17 spacetimeformer, 18 tactis, with
#                   -co model_config_path=<generated config>
#                   -co model_checkpoint=latest  (family 18 otherwise points at the old Storm TACTiS file)
#                   -co use_lut_filtered_wind_mag=false
#                   -rrs, and the generated config as -mcnf, so the simulated wind is the filtered data
#   4. processing   NOT here (CPU job): the case-study job ids are recorded for the CPU side's
#                   run_pipeline_process_cases_kestrel.sh
#
# Only GPU jobs are submitted. The filtered parquet and the models' train/val/test split files must
# already exist (otherwise each training job spends hours building them on its GPU node): the CPU
# pipeline (run_pipeline_baselines_cpu_kestrel.sh, step 0b) builds them; this script stops with a list
# of missing files if they are not there yet.
#
# "latest" means the newest checkpoint under <log_dir>/<project_name>_<model>; the generated configs
# have a project_name ending in _fixes_lpf<T>s, so that folder only holds checkpoints from step 1.
# Steps 2 and 3 start when the model's training job ends (afterany: a 200-epoch run may hit the
# 48 h limit, in which case the latest checkpoint is used). Results go to separate folders
# (VAL_SAVE_DIR, CASE_SAVE_DIR) so nothing from the earlier runs is overwritten.
# The CPU counterpart is run_pipeline_baselines_cpu_kestrel.sh (same folders, same filtered data).
#
# Partitions: training gpu-h100 (48 h), validation I/II gpu-h100l (72/96 h), this
# submitter gpu-h100s. Each model trains with DDP on all 4 GPUs of its own node (GPUS_ALL /
# GPUS_<MODEL> to change), so the four models train in parallel on four nodes.
# Case family 23 (perfect0, the persistence baseline) runs at the start of the CPU pipeline.
#
# Usage (Kestrel login node, from anywhere):
#   bash run_pipeline_ml_gpu_kestrel.sh                     # all four models
#   bash run_pipeline_ml_gpu_kestrel.sh informer tactis     # subset
#   DRY_RUN=1 bash run_pipeline_ml_gpu_kestrel.sh           # print every sbatch command, submit nothing
#   TEST_RUN=1 sbatch run_pipeline_ml_gpu_kestrel.sh        # 4-GPU smoke test: 1 short epoch per model, no validation
#
# Environment variables (defaults in brackets):
#   WF_ROOT            wind-forecasting checkout           [$HOME/toolboxes/wind_forecasting_env/wind-forecasting]
#   WHOC_ROOT          wind-hybrid-open-controller checkout [$HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller]
#   FILTER_TIME_CONST  low-pass filter time constant in s   [30]
#   VAL_PARTITION      validation I/II partition           [gpu-h100l]
#   GPUS_ALL, GPUS_<MODEL>, TRAIN_PARTITION  passed through to train_latest_configs_kestrel.sh
#   PREDICTION_LENGTH, CONTEXT_LENGTH, RESAMPLE_FREQ [30, 600, 30 s], TUNE [1], TUNE_TIME [96:00:00], TUNE_WORKERS [4],
#                      TUNE_PARTITION, USE_TUNED: passed through; each model is tuned first (4 Optuna workers on 4 GPUs),
#                      then trained with the tuned parameters; validation waits for the training job
#   PIPELINE_LOG_DIR   Slurm logs of every submitted job          [<VAL_SAVE_DIR>/slurm_logs]
#   VAL_SAVE_DIR       validation I results                [/projects/awaken/ahenry/wind_forecasting/logging/lpf<T>s]
#   CASE_SAVE_DIR      validation II results               [/projects/awaken/ahenry/whoc/floris_case_studies_lpf<T>s/]
#   CKPT_LOG_DIR, EXTRACT_SCRIPT  passed through to train_latest_configs_kestrel.sh

set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    # submitted with sbatch: drop this job's SLURM_* variables so the jobs it submits (which get
    # --export=ALL) don't inherit e.g. its memory or task settings
    echo "Pipeline submitter running in job ${SLURM_JOB_ID} on $(hostname)"
    for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
fi

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
WHOC_ROOT=${WHOC_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller}
FILTER_TIME_CONST=${FILTER_TIME_CONST:-30}
TAG=lpf${FILTER_TIME_CONST}s
if [ "${PREDICTION_LENGTH:-30}/${CONTEXT_LENGTH:-600}/${RESAMPLE_FREQ:-30}" = "60/1200/15" ]; then RES_TAG=${TAG}; else RES_TAG=${TAG}_pred${PREDICTION_LENGTH:-30}s_ctx${CONTEXT_LENGTH:-600}s_f${RESAMPLE_FREQ:-30}s; fi   # result folders per model settings
VAL_SAVE_DIR=${VAL_SAVE_DIR:-/projects/awaken/ahenry/wind_forecasting/logging/${RES_TAG}}
CASE_SAVE_DIR=${CASE_SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies_${RES_TAG}/}
PIPELINE_LOG_DIR=${PIPELINE_LOG_DIR:-${VAL_SAVE_DIR}/slurm_logs}   # every submitted job logs here as <job-name>_<jobid>.out
export PIPELINE_LOG_DIR
FIX_BRANCH=fix/critical-forecasting-bugs
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(informer autoformer spacetimeformer tactis)
declare -A CASE_IDX=([informer]=15 [autoformer]=16 [spacetimeformer]=17 [tactis]=18)
VAL_PARTITION=${VAL_PARTITION:-gpu-h100l}   # validation I (72 h) and II (96 h) run > 2 days

for repo in "${WF_ROOT}" "${WHOC_ROOT}"; do
    branch=$(git -C "${repo}" branch --show-current)
    if [ "${branch}" != "${FIX_BRANCH}" ]; then
        echo "ERROR: ${repo} is on '${branch}', expected '${FIX_BRANCH}'" >&2
        exit 1
    fi
done
mkdir -p "${VAL_SAVE_DIR}" "${CASE_SAVE_DIR}" "${PIPELINE_LOG_DIR}"

submit() {  # submit <sbatch args...>; prints the job id, reports the job's log file on stderr
    local name="" a jid
    for a in "$@"; do case "$a" in --job-name=*) name=${a#--job-name=} ;; esac; done
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf 'DRY_RUN: (cd %q &&' "$PWD" >&2; printf ' %q' sbatch --output="${PIPELINE_LOG_DIR}/%x_%j.out" "$@" >&2; echo ")" >&2
        echo "DRYRUN_$RANDOM"
    else
        jid=$(sbatch --parsable --output="${PIPELINE_LOG_DIR}/%x_%j.out" "$@")
        echo "    log: ${PIPELINE_LOG_DIR}/${name}_${jid}.out" >&2
        echo "${jid}"
    fi
}

# 1) retraining on the filtered data
JOBIDS_FILE=$(mktemp)
trap 'rm -f "${JOBIDS_FILE}"' EXIT
echo "=== 1) training (${MODELS[*]}) on ${TAG} data"
FILTERED_DATA=1 NO_FILTER_JOB=1 REQUIRE_SPLITS=1 FILTER_TIME_CONST=${FILTER_TIME_CONST} JOBIDS_FILE=${JOBIDS_FILE} WF_ROOT=${WF_ROOT} \
    bash "${WF_ROOT}/wind_forecasting/run_scripts/train_scripts/train_latest_configs_kestrel.sh" "${MODELS[@]}"

if [ "${TEST_RUN:-0}" = "1" ]; then
    echo "=== TEST_RUN: training smoke-test jobs submitted (gpu-h100s, 1 epoch); no validation jobs."
    exit 0
fi

# 2) + 3) validation I and II after each model's training job
CASE_JIDS=()

while read -r m train_jid cfg; do
    echo "=== ${m}: training job ${train_jid}, config ${cfg}"

    cd "${WHOC_ROOT}/whoc/wind_forecast/run_scripts"
    v1=$(submit --dependency="afterany:${train_jid}" --job-name="val1_${m}_${TAG}" --partition="${VAL_PARTITION}" \
                --export="ALL,SAVE_DIR=${VAL_SAVE_DIR}" \
                run_wind_forecasting_gpu.sh "${m}" "${cfg}")
    echo "    validation I : job ${v1} -> ${VAL_SAVE_DIR}/validation_results"

    cd "${WHOC_ROOT}/whoc/case_studies"
    v2=$(submit --dependency="afterany:${train_jid}" --job-name="val2_${m}_${TAG}" --partition="${VAL_PARTITION}" \
                --export="ALL,SAVE_DIR=${CASE_SAVE_DIR}" \
                bash_script_kestrel_gpu.sh "${CASE_IDX[$m]}" "${cfg}" \
                -co "model_config_path=${cfg}" -co "model_checkpoint=latest" \
                -co "use_lut_filtered_wind_mag=false" -rrs)
    CASE_JIDS+=("${v2}")
    echo "    validation II: job ${v2} (case family ${CASE_IDX[$m]}) -> ${CASE_SAVE_DIR}"
done < "${JOBIDS_FILE}"

# 4) the combined processing pass over all case families is a CPU job, so it is submitted from the
#    CPU side (run_pipeline_baselines_cpu_kestrel.sh / run_pipeline_process_cases_kestrel.sh). Record
#    the case-study job ids in the shared case folder so that job can wait for them.
if [ "${DRY_RUN:-0}" != "1" ]; then
    for jid in "${CASE_JIDS[@]}"; do echo "${jid}" >> "${CASE_SAVE_DIR%/}/.case_study_jobids"; done
fi
echo "=== GPU case-study jobs recorded in ${CASE_SAVE_DIR%/}/.case_study_jobids; on the CPU machine run"
echo "    sbatch run_pipeline_baselines_cpu_kestrel.sh   (or, if that already ran: sbatch run_pipeline_process_cases_kestrel.sh)"
