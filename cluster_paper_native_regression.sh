#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=paper-native-regression
#SBATCH --output=results/paper_revision_20261129/cluster_logs/native-regression-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
exec /direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python -u verify_paper_native_precision.py
