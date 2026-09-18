#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf30-single-f64
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/30bus_precision/single_float64/slurm-%j.out

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

srun --unbuffered python slurm/opf30_float64_runner.py
status=$?
if [ "$status" -eq 75 ]; then
  sbatch slurm/run_30bus_single_float64.sh
  exit $?
fi
exit "$status"
