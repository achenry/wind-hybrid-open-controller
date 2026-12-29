#!/bin/bash
#SBATCH --job-name=pipeline_baselines_cpu
#SBATCH --account=mppoc
#SBATCH --partition=standard
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.out
# CPU machine; submits only CPU jobs. Submitter only: this job just runs sbatch for the pipeline's jobs (a few minutes) and exits.
#   sbatch run_pipeline_baselines_cpu_kestrel.sh            (or: bash run_pipeline_baselines_cpu_kestrel.sh on a login node; DRY_RUN=1 to print commands only)
# CPU pipeline on Kestrel for the baseline forecasters, all on the low-pass filtered unsmoothed
# AWAKEN data (same data and result folders as run_pipeline_ml_gpu_kestrel.sh):
#
#   0. filtered data  wind-forecasting/.../filter_wind_components_kestrel.sh, standard node (only if the parquet is missing)
#   0b. ML data       train/val/test split files for the GPU models (train_latest_configs_kestrel.sh
#                     PREPARE_DATA=1: run_model.py --mode dataset, one CPU job per dataset variant)
#   1. SVR config     copy of training_inputs_kestrel_awaken_pred_smoothed_svr.yaml with
#                     data_path -> filtered parquet, normalization consts -> unsmoothed, and
#                     run_name -> <run_name>_lpf<T>s (new Optuna study and new SVR model folder)
#   1b. perfect0      bash_script_kestrel_cpu.sh, case family 23 (persistence baseline for all
#                     "relative to persistence" results), submitted straight away
#   2. SVR tuning     run_tuning_kestrel.sh svr <config>
#   3. SVR training   run_training_kestrel.sh svr <config> --retrain_models
#   4. validation I   run_wind_forecasting_cpu.sh <config>  (kf, persistence, sf, svr)
#   5. validation II  bash_script_kestrel_cpu.sh <config>   case families 19 (SVR, spatial filter,
#                     persistence, perfect), 20 (Kalman filter), 22 (perfect). With
#                     -co model_config_path=<config> -co use_lut_filtered_wind_mag=false, the same
#                     30 continuity groups as the GPU case studies, and <config> as -mcnf so the
#                     simulated wind is the filtered data
#   6. processing     run_pipeline_process_cases_kestrel.sh: one processing pass over families 15-23
#
# Each step waits for the previous one (tuning -> training uses afterany, because the tuning job
# normally ends at its time limit; everything else afterok).
#
# Usage (Kestrel login node):
#   bash run_pipeline_baselines_cpu_kestrel.sh
#   DRY_RUN=1 bash run_pipeline_baselines_cpu_kestrel.sh    # print every sbatch command, submit nothing
#   SKIP_TUNING=1 ...                                        # train with an existing ..._lpf<T>s study
#
# Environment variables (defaults in brackets):
#   WF_ROOT, WHOC_ROOT, FILTER_TIME_CONST, VAL_SAVE_DIR, CASE_SAVE_DIR  as in run_pipeline_ml_gpu_kestrel.sh
#   CASE_IDS           case families for validation II [19 20 22]
#   RUN_PERFECT0=0     do not submit case family 23 (perfect0) in step 1b
#   SKIP_TUNING=1      skip step 2
#   SKIP_ML_DATA=1     skip step 0b
#   PREDICTION_LENGTH, CONTEXT_LENGTH, RESAMPLE_FREQ  model horizon, context and step in seconds [30, 600, 30]; used
#                      for the SVR config (step 1) and the GPU models' splits (step 0b), same as train_latest_configs_kestrel.sh.
#                      Non-60/1200/15 settings add _pred<P>s_ctx<C>s_f<F>s to the SVR run_name (new study and model folder).
#                      The case studies' prediction_timedelta (60 s) is reset to the model horizon (30 s) automatically.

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
export PREDICTION_LENGTH=${PREDICTION_LENGTH:-30} CONTEXT_LENGTH=${CONTEXT_LENGTH:-600} RESAMPLE_FREQ=${RESAMPLE_FREQ:-30}
TAG=lpf${FILTER_TIME_CONST}s
if [ "${PREDICTION_LENGTH:-30}/${CONTEXT_LENGTH:-600}/${RESAMPLE_FREQ:-30}" = "60/1200/15" ]; then RES_TAG=${TAG}; else RES_TAG=${TAG}_pred${PREDICTION_LENGTH:-30}s_ctx${CONTEXT_LENGTH:-600}s_f${RESAMPLE_FREQ:-30}s; fi   # result folders per model settings
VAL_SAVE_DIR=${VAL_SAVE_DIR:-/projects/awaken/ahenry/wind_forecasting/logging/${RES_TAG}}
CASE_SAVE_DIR=${CASE_SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies_${RES_TAG}/}
PIPELINE_LOG_DIR=${PIPELINE_LOG_DIR:-${VAL_SAVE_DIR}/slurm_logs}   # every submitted job logs here as <job-name>_<jobid>.out
export PIPELINE_LOG_DIR
CASE_IDS=${CASE_IDS:-"19 20 22"}   # 23 (perfect0) is submitted separately, at the start (step 1b)
CGS='10,32,566,578,636,645,646,660,664,666,672,673,674,677,679,683,685,710,719,742,745,746,752,753,759,760,777,779,1010,1180'
FIX_BRANCH=fix/critical-forecasting-bugs
CFG_DIR=${WF_ROOT}/config/training
OUT_CFG_DIR=${CFG_DIR}/kestrel_fixes
SVR_SRC=${CFG_DIR}/training_inputs_kestrel_awaken_pred_smoothed_svr.yaml
UNSMOOTHED_REF=${CFG_DIR}/training_inputs_kestrel_awaken_pred_unsmoothed.yaml
FILTER_SCRIPT=${WF_ROOT}/wind_forecasting/preprocessing/filter_wind_components.py
SVR_CFG=${OUT_CFG_DIR}/training_inputs_kestrel_awaken_pred_svr_${TAG}.yaml

for repo in "${WF_ROOT}" "${WHOC_ROOT}"; do
    branch=$(git -C "${repo}" branch --show-current)
    if [ "${branch}" != "${FIX_BRANCH}" ]; then
        echo "ERROR: ${repo} is on '${branch}', expected '${FIX_BRANCH}'" >&2
        exit 1
    fi
done
mkdir -p "${VAL_SAVE_DIR}" "${CASE_SAVE_DIR}" "${PIPELINE_LOG_DIR}" "${OUT_CFG_DIR}"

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
dep() { [ -n "$2" ] && echo "--dependency=$1:$2"; }  # dep afterok <jid> -> --dependency=... (or nothing)

activate_env() {
    # Tolerate errors from module/conda scripts (e.g. "module purge" unloading an anaconda3 module
    # inherited from the submitting shell runs "conda deactivate", which fails in a batch shell),
    # then check that the env really is active.
    set +eu
    module purge
    ml anaconda3
    eval "$(mamba shell hook --shell bash)"
    mamba activate wind_forecasting_env
    set -eu
    if [ "$(basename "${CONDA_PREFIX:-none}")" != "wind_forecasting_env" ]; then
        echo "ERROR: could not activate wind_forecasting_env (CONDA_PREFIX=${CONDA_PREFIX:-unset})" >&2
        exit 1
    fi
    echo "Activated ${CONDA_PREFIX} ($(python --version 2>&1))"
}
activate_env

# 0) filtered data
read -r UNSMOOTHED_DATA UNSMOOTHED_CONSTS < <(python -c "import yaml,sys; d=yaml.safe_load(open(sys.argv[1]))['dataset']; print(d['data_path'], d['normalization_consts_path'])" "${UNSMOOTHED_REF}")
FILTERED_DATA=$(python "${FILTER_SCRIPT}" --input "${UNSMOOTHED_DATA}" --time_const "${FILTER_TIME_CONST}" --print_output_path)
FILTER_JID=""
if [ ! -f "${FILTERED_DATA}" ]; then
    FILTER_JID=$(submit --job-name="filter_wind_${TAG}" \
        --export="ALL,WF_ROOT=${WF_ROOT},INPUT=${UNSMOOTHED_DATA},OUTPUT=${FILTERED_DATA}" \
        "${WF_ROOT}/wind_forecasting/run_scripts/filter_wind_components_kestrel.sh" "${FILTER_TIME_CONST}")
    echo "=== 0) filtering job ${FILTER_JID} -> ${FILTERED_DATA}"
else
    echo "=== 0) filtered data exists: ${FILTERED_DATA}"
fi

# 0b) train/val/test split files for the GPU models (informer/autoformer/spacetimeformer share one
#     dataset variant, TACTiS has its own): built here on CPU nodes so the GPU training jobs only load
#     them. Skipped for variants whose files exist. SKIP_ML_DATA=1 skips this step.
if [ "${SKIP_ML_DATA:-0}" != "1" ]; then
    echo "=== 0b) GPU models' training data"
    PREPARE_DATA=1 FILTERED_DATA=1 AFTER_JOB=${FILTER_JID} FILTER_TIME_CONST=${FILTER_TIME_CONST} WF_ROOT=${WF_ROOT} \
        bash "${WF_ROOT}/wind_forecasting/run_scripts/train_scripts/train_latest_configs_kestrel.sh" \
        || echo "WARNING: preparing the GPU models' data failed (see above); continuing with the baselines" >&2
fi

# 1) SVR config on the filtered data
python - "${SVR_SRC}" "${SVR_CFG}" "${FILTERED_DATA}" "${UNSMOOTHED_CONSTS}" "${TAG}" "${PREDICTION_LENGTH}" "${CONTEXT_LENGTH}" "${RESAMPLE_FREQ}" <<'EOF'
import sys, yaml
src_path, out_path, data_path, consts_path, tag, pred, ctx, freq = sys.argv[1:]
pred, ctx, freq = int(pred), int(ctx), int(freq)
assert pred % freq == 0 and ctx % freq == 0, "prediction/context length must be multiples of the step"
cfg = yaml.safe_load(open(src_path))
cfg["dataset"]["prediction_length"] = pred
cfg["dataset"]["context_length"] = ctx
cfg["dataset"]["resample_freq"] = f"{freq}s"
if "optuna" in cfg:
    cfg["optuna"]["resample_freq_choices"] = [freq]
if (pred, ctx, freq) != (60, 1200, 15):
    tag = f"{tag}_pred{pred}s_ctx{ctx}s_f{freq}s"
cfg["dataset"]["data_path"] = data_path
cfg["dataset"]["normalization_consts_path"] = consts_path
cfg["experiment"]["run_name"] = f"{cfg['experiment']['run_name']}_{tag}"
with open(out_path, "w") as fp:
    fp.write(f"# Generated from {src_path} by run_pipeline_baselines_cpu_kestrel.sh\n")
    yaml.safe_dump(cfg, fp, sort_keys=False)
print(f"=== 1) SVR config {out_path} (run_name {cfg['experiment']['run_name']})")
EOF

# 1b) perfect0 (case family 23): the persistence baseline every "relative to persistence" result
#     needs (ML families too). It uses no trained model, so it starts now (after the filter job, if any).
P0_JID=""
if [ "${RUN_PERFECT0:-1}" = "1" ]; then
    cd "${WHOC_ROOT}/whoc/case_studies"
    P0_JID=$(submit $(dep afterok "${FILTER_JID}") --job-name="val2_perfect0_${TAG}" \
        --export="ALL,CASE_IDS=23,SAVE_DIR=${CASE_SAVE_DIR}" \
        bash_script_kestrel_cpu.sh "${SVR_CFG}" -co "use_lut_filtered_wind_mag=false" -cgs "${CGS}")
    echo "=== 1b) perfect0 (case family 23) job ${P0_JID} -> ${CASE_SAVE_DIR}"
fi

cd "${WHOC_ROOT}/whoc/wind_forecast/run_scripts"
# 2) SVR tuning
TUNE_JID=""
if [ "${SKIP_TUNING:-0}" != "1" ]; then
    TUNE_JID=$(submit $(dep afterok "${FILTER_JID}") --job-name="tune_svr_${TAG}" run_tuning_kestrel.sh svr "${SVR_CFG}")
    echo "=== 2) SVR tuning job ${TUNE_JID}"
fi

# 3) SVR training (fresh models; tuning job usually ends at its time limit -> afterany)
if [ -n "${TUNE_JID}" ]; then TRAIN_DEP=$(dep afterany "${TUNE_JID}"); else TRAIN_DEP=$(dep afterok "${FILTER_JID}"); fi
TRAIN_JID=$(submit ${TRAIN_DEP} --job-name="train_svr_${TAG}" run_training_kestrel.sh svr "${SVR_CFG}" --retrain_models)
echo "=== 3) SVR training job ${TRAIN_JID}"

# 4) validation I: kf, persistence, sf, svr
V1_JID=$(submit --dependency="afterok:${TRAIN_JID}" --job-name="val1_baselines_${TAG}" \
    --export="ALL,MODELS=kf persistence sf svr,SAVE_DIR=${VAL_SAVE_DIR}" \
    run_wind_forecasting_cpu.sh "${SVR_CFG}")
echo "=== 4) validation I job ${V1_JID} -> ${VAL_SAVE_DIR}/validation_results"

# 5) validation II: case studies
cd "${WHOC_ROOT}/whoc/case_studies"
V2_JID=$(submit --dependency="afterok:${TRAIN_JID}" --job-name="val2_baselines_${TAG}" \
    --export="ALL,CASE_IDS=${CASE_IDS},SAVE_DIR=${CASE_SAVE_DIR}" \
    bash_script_kestrel_cpu.sh "${SVR_CFG}" \
    -co "model_config_path=${SVR_CFG}" -co "use_lut_filtered_wind_mag=false" -cgs "${CGS}")
echo "=== 5) validation II job ${V2_JID} (case families ${CASE_IDS}) -> ${CASE_SAVE_DIR}"

# 6) one combined processing pass over all case families in CASE_SAVE_DIR, after these case studies
#    (and those of the other pipeline, if still queued): see run_pipeline_process_cases_kestrel.sh
WF_ROOT=${WF_ROOT} WHOC_ROOT=${WHOC_ROOT} FILTER_TIME_CONST=${FILTER_TIME_CONST} CASE_SAVE_DIR=${CASE_SAVE_DIR} MODEL_CONFIG=${SVR_CFG} \
    bash "${WHOC_ROOT}/whoc/wind_forecast/run_scripts/run_pipeline_process_cases_kestrel.sh" "${V2_JID}" ${P0_JID}
