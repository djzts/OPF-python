#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --job-name=Sympy_OPF_LALM_class_notebook_mu0605
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/logs/slurm-%j.out

source ~/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux

cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

hostname
nvidia-smi

python Sympy_OPF_LALM_mu_final_2bus_QCE_server.py