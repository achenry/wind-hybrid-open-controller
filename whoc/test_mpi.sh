#!/bin/bash
#SBATCH --job-name=test_mpi.py
#SBATCH --time=00:20:00
#SBATCH --mem=0
##SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=104
#SBATCH --account=mppoc
#SBATCH --partition=debug

# salloc --account=mppoc --time=01:00:00 --partition=debug --nodes=1 --ntasks-per-node=104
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

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/projects/ssc/ahenry/conda/envs/wind_forecasting_env/lib
echo $SLURM_NTASKS

srun --mpi=cray_shasta $PYTHONPATH test_mpi.py
