#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --array=0-14%2
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200
#SBATCH --job-name=opf-ms
#SBATCH --output=QR_logs/multiseed_1e-4/array-%A_%a.out

set -u

BUSES=(14 9 5)
SEEDS=(101 202 303 404 505)
bus_index=$((SLURM_ARRAY_TASK_ID % ${#BUSES[@]}))
seed_index=$((SLURM_ARRAY_TASK_ID / ${#BUSES[@]}))
n_bus=${BUSES[$bus_index]}
seed=${SEEDS[$seed_index]}
variant="${n_bus}bus/seed_${seed}"

forward_usr1() {
  echo "[slurm] forwarding USR1 to job step ${SLURM_JOB_ID}.0"
  scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true
}
trap forward_usr1 USR1

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

mkdir -p "QR_logs/multiseed_1e-4/${variant}"
mkdir -p "logs/multiseed_1e-4/${variant}"

echo "[slurm] array_task=${SLURM_ARRAY_TASK_ID} bus=${n_bus} seed=${seed}"
srun --unbuffered python slurm/opf_multiseed_runner.py \
  --n-bus "${n_bus}" \
  --seed "${seed}" \
  --log-folder "logs/multiseed_1e-4/${variant}" \
  --checkpoint "checkpoints/multiseed_1e-4/${variant}/latest.pkl" \
  --resume auto \
  --max-runtime-hours 21.5 &
srun_pid=$!

while kill -0 "${srun_pid}" 2>/dev/null; do
  wait "${srun_pid}"
  status=$?
  if kill -0 "${srun_pid}" 2>/dev/null; then
    continue
  fi
  break
done

if [ "${status}" -eq 75 ]; then
  echo "[slurm] safe checkpoint reached; requeueing array element"
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
fi

exit "${status}"
