#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf30-v1-single
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/30bus_improved/single/slurm-%j.out

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

srun --unbuffered python Sympy_OPF_LALM_mu_final_14bus.py \
  --n-bus 30 \
  --beam-width 1 \
  --beam-keep 1 \
  --beam-refine-limit 1 \
  --early-stop-patience 50 \
  --log-folder logs/30bus_improved/single \
  --resume auto \
  --checkpoint checkpoints/30bus-improved-single/latest.pkl \
  --max-runtime-hours 22.5
status=$?
if [ "$status" -eq 75 ]; then
  sbatch "$(readlink -f "$0")"
  exit $?
fi
exit "$status"
