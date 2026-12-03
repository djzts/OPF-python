#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@7200
#SBATCH --job-name=exactqp-ablation
#SBATCH --output=cluster_logs/array-%A_%a.log
#SBATCH --open-mode=append
set -uo pipefail
source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u cluster_exactqp_task.py "$@" &
worker=$!
trap 'kill -USR1 "$worker" 2>/dev/null || true' USR1
while true; do
    wait "$worker"
    status=$?
    kill -0 "$worker" 2>/dev/null || break
done
if [ "$status" -eq 75 ]; then
    # Scheduled interruption, not a crashed-run retry; continue the checkpoint.
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit $?
fi
exit "$status"
