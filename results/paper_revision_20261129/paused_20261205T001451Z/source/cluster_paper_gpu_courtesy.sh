#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --job-name=paper-gpu-courtesy
#SBATCH --output=results/paper_revision_20261129/deployment/gpu_courtesy/controller-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec /direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python -u paper_gpu_courtesy.py --interval 30
