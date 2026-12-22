#!/bin/bash
#SBATCH --job-name=cpu_floris_case_studies.py
#SBATCH --output=%j_%x.out
#SBATCH --time=72:00:00
##SBATCH --time=48:00:00
#SBATCH --mem=0
##SBATCH --exclusive
##SBATCH --nodes=1
#SBATCH --nodes=1
#SBATCH --partition=medmem
#SBATCH --ntasks-per-node=104
#SBATCH --account=mppoc

# salloc --account=mppoc --time=01:00:00 --partition=debug --nodes=1 --ntasks-per-node=104
# usage: sbatch [--export=ALL,CASE_IDS="19 20 22",SAVE_DIR=...] bash_script_kestrel_cpu.sh [model_config] [extra run_case_studies.py flags]
export CASE_IDS=${CASE_IDS:-"19 20 22"}
export MODEL_CONFIG_PATH=${1:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_awaken_pred_smoothed_svr.yaml}
export SAVE_DIR=${SAVE_DIR:-/projects/awaken/ahenry/whoc/floris_case_studies/}
export EXTRA_FLAGS="${@:2}"
# RUN_FLAGS (default "-rs -rrs"): RUN_FLAGS=none for a processing-only job (pass -ps -rps -ras as extra flags)
RUN_FLAGS=${RUN_FLAGS:--rs -rrs}
if [ "${RUN_FLAGS}" = "none" ]; then RUN_FLAGS=""; fi

module purge
ml oneapi/2025.3.1 intel-oneapi-mpi/2021.17.2
ml anaconda3
eval "$(mamba shell hook --shell bash)"
mamba activate wind_forecasting_env
# MPI for run_case_studies.py --multiprocessor mpi: Intel MPI launched by srun through Cray PMI2
# (tested on Kestrel 2026-12-05). mpi4py in the env must be installed with these modules loaded.
export I_MPI_PMI=pmi2
export I_MPI_PMI_LIBRARY=/opt/cray/pe/pmi/default/lib/libpmi2.so
export PYTHONPATH=$(which python)
#module load conda
#eval "$(conda shell.bash hook)"
module list

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/projects/awaken/ahenry/conda/envs/wind_forecasting_env/lib
echo $SLURM_NTASKS


srun --mpi=cray_shasta $PYTHONPATH run_case_studies.py ${CASE_IDS} --multiprocessor mpi ${RUN_FLAGS} --ram_limit 65 --wf_source scada -st auto -ns 30 -sd ${SAVE_DIR} -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_awaken_new.yaml -mcnf ${MODEL_CONFIG_PATH} ${EXTRA_FLAGS}


#srun python run_case_studies.py 21 --multiprocessor mpi -rs --ram_limit 65 --wf_source scada -st auto -ns auto -sd /projects/awaken/ahenry/whoc/floris_case_studies/ -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_flasc.yaml -mcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_flasc.yaml -rrs

#srun $PYTHONPATH run_case_studies.py 28 --include_controller_signals --multiprocessor mpi -rs --ram_limit 65 --wf_source scada -st auto -ns 1 -sd /projects/awaken/ahenry/whoc/floris_case_studies/ -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_awaken_new.yaml -mcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_awaken_predGreedy.yaml #-rrs


#srun $PYTHONPATH run_case_studies.py 19 20 --multiprocessor mpi -rs -ps -rps -ras --ram_limit 35 --wf_source scada -st auto -ns 30 -sd /projects/awaken/ahenry/whoc/floris_case_studies/ -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_awaken_new.yaml -mcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_awaken_pred_smoothed_svr.yaml #-rrs

#srun python run_case_studies.py 27 --multiprocessor mpi -rs -rrs --ram_limit 65 --wf_source scada -st auto -ns 10 -sd /projects/awaken/ahenry/whoc/floris_case_studies/ -wcnf $HOME/toolboxes/wind_forecasting_env/wind-hybrid-open-controller/examples/hercules_input_001.yaml -dcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/preprocessing/preprocessing_inputs_kestrel_awaken_new.yaml -mcnf $HOME/toolboxes/wind_forecasting_env/wind-forecasting/config/training/training_inputs_kestrel_awaken_predGreedy.yaml
