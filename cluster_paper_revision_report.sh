#!/bin/bash
# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --job-name=paper-repeat-report
#SBATCH --output=results/paper_revision_20261129/cluster_logs/report-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
exec /direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python -u paper_revision_server_report.py
