#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200
#SBATCH --job-name=opf30-ff-b-r40
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/30bus_feasibility_first/seed202_a3_r128_r40/slurm-%j.out

set -u

forward_usr1() {
  echo "[slurm] forwarding USR1 to job step ${SLURM_JOB_ID}.0"
  scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true
}
trap forward_usr1 USR1

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

mkdir -p QR_logs/30bus_feasibility_first/seed202_a3_r128_r40
mkdir -p logs/30bus_feasibility_first/seed202_a3_r128_r40

srun --unbuffered python slurm/opf30_feasibility_b_r40_runner.py &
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
