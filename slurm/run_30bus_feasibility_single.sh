#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200

set -u
: "${OPF_VARIANT:?OPF_VARIANT is required}"
: "${OPF_SEED:?OPF_SEED is required}"
: "${OPF_ALPHA:?OPF_ALPHA is required}"
: "${OPF_RHO:?OPF_RHO is required}"

forward_usr1() {
  echo "[slurm] forwarding USR1 to job step ${SLURM_JOB_ID}.0"
  scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true
}
trap forward_usr1 USR1

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

mkdir -p "QR_logs/30bus_feasibility_first/${OPF_VARIANT}"

srun --unbuffered python Sympy_OPF_LALM_mu_final_14bus.py \
  --n-bus 30 \
  --beam-width 1 \
  --beam-keep 1 \
  --beam-refine-limit 1 \
  --early-stop-patience 50 \
  --candidate-ranking-mode feasibility_first \
  --feasibility-first-threshold 1e-2 \
  --feasibility-objective-weight 1e-3 \
  --rho-max 4096 \
  --rho-plateau-multiplier 2 \
  --plateau-window 6 \
  --adaptive-qhd-stages \
  --simbi-seed "${OPF_SEED}" \
  --alpha "${OPF_ALPHA}" \
  --rho "${OPF_RHO}" \
  --log-folder "logs/30bus_feasibility_first/${OPF_VARIANT}" \
  --resume auto \
  --checkpoint "checkpoints/30bus-feasibility-${OPF_VARIANT}/latest.pkl" \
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
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
fi

exit "${status}"
