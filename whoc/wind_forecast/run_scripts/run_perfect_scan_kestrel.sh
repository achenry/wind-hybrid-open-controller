#!/bin/bash
#SBATCH --job-name=perfect_scan
#SBATCH --account=mppoc
#SBATCH --partition=standard
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.out
# CPU machine. Submitter only: runs sbatch for one case-study job per prediction time (a few seconds).
# Perfect-forecast scan (case family 22, PerfectForecast with greedy and lookup-table controllers) over the
# prediction time, on the low-pass filtered wind, to find the best prediction time.
#   bash run_perfect_scan_kestrel.sh           (or: sbatch run_perfect_scan_kestrel.sh)
#   DRY_RUN=1 bash run_perfect_scan_kestrel.sh # print every sbatch command, submit nothing
#
# One job per prediction time, each with its own results folder (<SCAN_SAVE_ROOT>/pred_<T>s), because the
# case-family folder is shared by all jobs that write to the same save dir. Each job simulates and
# post-processes (default -rs -rrs, plus -ps -rps -ras); results: <SCAN_SAVE_ROOT>/pred_<T>s/baseline_controllers_perfect_forecaster_awaken.
# Logs: <SCAN_SAVE_ROOT>/slurm_logs/perfect_scan_pred<T>s_<jobid>.out
#
# Environment variables (defaults in brackets):
#   WF_ROOT, WHOC_ROOT, FILTER_TIME_CONST  as in the pipelines
#   PRED_TIMES       prediction times in s                     ["0 30 45 60 75 90 105 120 135 150 165 180"]
#   MODEL_CONFIG     config on the filtered data (only its data is read) [generated lpf<T>s SVR config]
#   SCAN_SAVE_ROOT   [/projects/awaken/ahenry/whoc/floris_case_studies_lpf<T>s_perfect_scan]
#   SCAN_TIME        per-job time limit [1-00:00:00] (standby QOS maximum)

set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "Scan submitter running in job ${SLURM_JOB_ID} on $(hostname)"
    for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
fi

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
WHOC_ROOT=${WHOC_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller}
FILTER_TIME_CONST=${FILTER_TIME_CONST:-30}
TAG=lpf${FILTER_TIME_CONST}s
PRED_TIMES=${PRED_TIMES:-"0 30 45 60 75 90 105 120 135 150 165 180"}
MODEL_CONFIG=${MODEL_CONFIG:-${WF_ROOT}/config/training/kestrel_fixes/training_inputs_kestrel_awaken_pred_svr_${TAG}.yaml}
SCAN_SAVE_ROOT=${SCAN_SAVE_ROOT:-/projects/awaken/ahenry/whoc/floris_case_studies_${TAG}_perfect_scan}
SCAN_TIME=${SCAN_TIME:-1-00:00:00}
LOG_DIR=${SCAN_SAVE_ROOT}/slurm_logs
CGS='10,32,566,578,636,645,646,660,664,666,672,673,674,677,679,683,685,710,719,742,745,746,752,753,759,760,777,779,1010,1180'

[ -f "${MODEL_CONFIG}" ] || { echo "ERROR: ${MODEL_CONFIG} not found (run run_pipeline_baselines_cpu_kestrel.sh first, or set MODEL_CONFIG)" >&2; exit 1; }
mkdir -p "${LOG_DIR}"

cd "${WHOC_ROOT}/whoc/case_studies"
for t in ${PRED_TIMES}; do
    name="perfect_scan_pred${t}s"
    save_dir="${SCAN_SAVE_ROOT}/pred_${t}s"
    cmd=(sbatch --parsable --job-name="${name}" --time="${SCAN_TIME}" --output="${LOG_DIR}/%x_%j.out"
         --export="ALL,CASE_IDS=22,SAVE_DIR=${save_dir}"
         bash_script_kestrel_cpu.sh "${MODEL_CONFIG}"
         -ps -rps -ras -cgs "${CGS}"
         -co "model_config_path=${MODEL_CONFIG}" -co "use_lut_filtered_wind_mag=false" -co "use_lut_filtered_wind_dir=false" -co "prediction_timedelta=${t}")
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf 'DRY_RUN: (cd %q &&' "$PWD"; printf ' %q' "${cmd[@]}"; echo ")"
        continue
    fi
    mkdir -p "${save_dir}"
    jid=$("${cmd[@]}")
    echo "=== prediction time ${t} s: job ${jid} -> ${save_dir}"
    echo "    log: ${LOG_DIR}/${name}_${jid}.out"
done
