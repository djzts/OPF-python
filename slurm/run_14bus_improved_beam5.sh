#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf14-v2-beam5
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/14bus_improved/beam5/slurm-%j.out

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

srun --unbuffered python Sympy_OPF_LALM_mu_final_14bus_muti_state_beam.py \
  --beam-width 5 \
  --beam-keep 5 \
  --beam-refine-limit 3 \
  --log-folder logs/14bus_improved/beam5 \
  --resume auto \
  --checkpoint checkpoints/14bus-improved-beam5/latest.pkl \
  --max-runtime-hours 22.5
status=$?
if [ "$status" -eq 75 ]; then
  sbatch "$(readlink -f "$0")"
  exit $?
fi
exit "$status"
