#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --array=0-2%2
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200
#SBATCH --job-name=opf14-threshold
#SBATCH --output=reports/14bus_threshold_seed202_20261005/array-%A_%a.out
set -u
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
variants=(A B C)
trap 'scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true' USR1
srun --unbuffered python slurm/opf14_threshold_runner.py "${variants[$SLURM_ARRAY_TASK_ID]}" &
pid=$!
status=0
while kill -0 "$pid" 2>/dev/null; do
  wait "$pid"
  status=$?
done
if [ "$status" -eq 75 ]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
fi
exit "$status"
