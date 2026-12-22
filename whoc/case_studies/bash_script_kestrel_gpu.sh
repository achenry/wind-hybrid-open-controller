#!/bin/bash
#SBATCH --job-name=transfo_floris_case_studies.py
#SBATCH --output=%j_%x.out
#SBATCH --time=96:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=40G
#SBATCH --account=mppoc

# salloc --account=mppoc --time=01:00:00 --nodes=1 --ntasks-per-node=2 --gres=gpu:2 --mem-per-cpu=85G --account=mppoc --partition=debug

module purge
#ml cuda
ml oneapi/2025.3.1 intel-oneapi-mpi/2021.17.2
ml anaconda3
#eval "$(mamba shell.bash hook)"
eval "$(mamba shell hook --shell bash)"
mamba activate wind_forecasting_env
# MPI for run_case_studies.py --multiprocessor mpi: Intel MPI launched by srun through Cray PMI2
# (tested on Kestrel 2026-12-05). mpi4py in the env must be installed with these modules loaded.
export I_MPI_PMI=pmi2
export I_MPI_PMI_LIBRARY=/opt/cray/pe/pmi/default/lib/libpmi2.so

devices=$SLURM_JOB_GPUS
n_devices=$((${#devices}/2 + 1))
echo "N_GPU_DEVICES=${n_devices}"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $(($n_devices-1)))
# usage: sbatch [--export=ALL,SAVE_DIR=...] bash_script_kestrel_gpu.sh <case_idx> [model_config] [extra run_case_studies.py flags]
export CASE_IDX=$1
export MODEL_CONFIG_PATH=${2:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_awaken_pred_smoothed.yaml}
export SAVE_DIR=${SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies/}
export EXTRA_FLAGS="${@:3}"

# Create the range string
echo "Using GPUs ${CUDA_VISIBLE_DEVICES}"

# taskset -c $start_core-$end_core 
srun --mpi=cray_shasta python run_case_studies.py $CASE_IDX --multiprocessor mpi -rs --ram_limit 75 --wf_source scada \
        -sd ${SAVE_DIR} \
       -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml \
       -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_awaken_new.yaml \
       -mcnf ${MODEL_CONFIG_PATH} -st auto -ns 30 \
       -cgs '10,32,566,578,636,645,646,660,664,666,672,673,674,677,679,683,685,710,719,742,745,746,752,753,759,760,777,779,1010,1180' ${EXTRA_FLAGS} # --stoptime 10400 #-stmp #-rrs 
