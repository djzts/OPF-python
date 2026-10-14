#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --array=0-24%5
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200
#SBATCH --job-name=opf-two-stage
#SBATCH --output=QR_logs/two_stage_C_20261012/array-%A_%a.out
set -u
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
BUSES=(2 3 5 9 14)
SEEDS=(101 202 303 404 505)
n_bus=${BUSES[$((SLURM_ARRAY_TASK_ID % 5))]}
seed=${SEEDS[$((SLURM_ARRAY_TASK_ID / 5))]}
variant="${n_bus}bus/seed_${seed}"
trap 'scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true' USR1
srun --unbuffered python slurm/opf_two_stage_C.py \
  --n-bus "$n_bus" --seed "$seed" &
pid=$!
status=0
while kill -0 "$pid" 2>/dev/null; do
  wait "$pid"
  status=$?
done
if [ "$status" -eq 75 ]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit $?
fi
exit "$status"
