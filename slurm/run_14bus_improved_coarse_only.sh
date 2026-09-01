#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf14-v2-coarse
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/14bus_improved/coarse_only/slurm-%j.out

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

srun --unbuffered python Sympy_OPF_LALM_mu_final_14bus.py \
  --beam-width 10 \
  --beam-keep 10 \
  --beam-refine-limit 3 \
  --no-beam-refine \
  --log-folder logs/14bus_improved/coarse_only \
  --resume auto \
  --checkpoint checkpoints/14bus-improved-coarse-only/latest.pkl \
  --max-runtime-hours 22.5
status=$?
if [ "$status" -eq 75 ]; then
  sbatch "$(readlink -f "$0")"
  exit $?
fi
exit "$status"
