#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@7200
#SBATCH --job-name=opf30-escape-c
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/logs/30bus_feasibility_first/escape_c_v2/slurm/slurm-%j.out

set -u
forward_usr1() {
  echo "[slurm] forwarding USR1 to job step ${SLURM_JOB_ID}.0"
  scancel --signal=USR1 "${SLURM_JOB_ID}.0" 2>/dev/null || true
}
trap forward_usr1 USR1

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
mkdir -p logs/30bus_feasibility_first/escape_c_v2/slurm

srun --unbuffered python slurm/opf30_escape_runner.py --strategy c &
srun_pid=$!
while kill -0 "${srun_pid}" 2>/dev/null; do
  wait "${srun_pid}"
  status=$?
  if kill -0 "${srun_pid}" 2>/dev/null; then continue; fi
  break
done
if [ "${status}" -eq 75 ]; then
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
fi
exit "${status}"
