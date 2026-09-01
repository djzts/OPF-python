#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --job-name=Sympy_OPF_LALM_class_muti_coarse_3bus
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/logs/slurm-%j.out

source ~/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux

cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

hostname
nvidia-smi

python Sympy_OPF_LALM_mu_final_3bus.py \
  --resume auto \
  --checkpoint checkpoints/3bus-standard-merit-diverse-v2/latest.pkl \
  --max-runtime-hours 22.5