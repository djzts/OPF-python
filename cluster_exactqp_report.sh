#!/bin/bash
# HANDOVER-NOTE: Result processing: read experiment records, compute metrics, and generate tables, figures, or reports.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=exactqp-report
#SBATCH --output=cluster_logs/report-%j.log
set -euo pipefail
source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python -c 'from pathlib import Path; p=Path("results/ablation_exactqp/runs"); assert len(list(p.glob("*bus/*/init_*/result.json")))==200, "Matrix is incomplete"'
python summarize_exactqp_ablation.py
# Immutable completion marker for monitoring and local collection.
python -c 'from pathlib import Path; import json; p=Path("results/ablation_exactqp/MATRIX_COMPLETE.json"); p.open("x").write(json.dumps({"completed_runs":200,"report":"SUMMARY.md"})+"\n")'
