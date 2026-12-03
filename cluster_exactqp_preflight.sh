#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=exactqp-verify
#SBATCH --output=cluster_logs/preflight-%j.log
set -euo pipefail
source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -c 'import torch; print(torch.cuda.get_device_name(0)); assert "A100" in torch.cuda.get_device_name(0)'
python cluster_exactqp_probe.py
python run_exactqp_ablation.py --prepare
python run_exactqp_ablation.py --regression
python verify_exactqp_resume.py
python verify_exactqp_policy_c.py
