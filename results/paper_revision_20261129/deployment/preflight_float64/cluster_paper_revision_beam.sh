#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@7200
#SBATCH --job-name=paper-beam-repeat
#SBATCH --output=results/paper_revision_20261129/cluster_logs/beam-%A_%a.log
#SBATCH --open-mode=append
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python -u paper_revision_benchmarks.py beam "$SLURM_ARRAY_TASK_ID" &
worker=$!
trap 'kill -USR1 "$worker" 2>/dev/null || true' USR1
while true; do
    wait "$worker"
    status=$?
    kill -0 "$worker" 2>/dev/null || break
done
if [ "$status" -eq 75 ]; then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit $?
fi
exit "$status"
