#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf30-v1-beam2
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/30bus_improved/beam2/slurm-%j.out

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

srun --unbuffered python Sympy_OPF_LALM_mu_final_14bus_muti_state_beam.py \
  --n-bus 30 \
  --beam-width 2 \
  --beam-keep 2 \
  --beam-refine-limit 2 \
  --early-stop-patience 50 \
  --log-folder logs/30bus_improved/beam2 \
  --resume auto \
  --checkpoint checkpoints/30bus-improved-beam2/latest.pkl \
  --max-runtime-hours 22.5
status=$?
if [ "$status" -eq 75 ]; then
  sbatch "$(readlink -f "$0")"
  exit $?
fi
exit "$status"
