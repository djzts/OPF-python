#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=USR1@3600
#SBATCH --job-name=opf30-s-r50-s099
#SBATCH --output=/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/QR_logs/30bus_improved/single_r50_shrink099/slurm-%j.out

# Exact reproducible launcher for the resolution-50, shrink-0.99 experiment.
# The source transform is executed in memory; the resolution-25 baseline file is not modified.
# This script was created by sbatch --wrap.

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh; conda activate qhd_linux; cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python; srun --unbuffered python -c "import sys; from pathlib import Path; p=Path('Sympy_OPF_LALM_mu_final_14bus.py'); s=p.read_text(); old='        residual_improved = (\n            prev_norm_h is not None\n            and norm_h <= prev_norm_h * (1.0 - config.improve_tol)\n        )'; assert s.count('    simbi_resolution: int = 25') == 1; assert s.count('    bound_shrink_factor: float = 0.5') == 1; assert s.count(old) == 1; s=s.replace('    simbi_resolution: int = 25','    simbi_resolution: int = 50',1).replace('    bound_shrink_factor: float = 0.5','    bound_shrink_factor: float = 0.99',1).replace(old,'        residual_improved = norm_h < best_residual - 1e-12',1); sys.argv=['Sympy_OPF_LALM_mu_final_14bus.py','--n-bus','30','--beam-width','1','--beam-keep','1','--beam-refine-limit','1','--early-stop-patience','50','--log-folder','logs/30bus_improved/single_r50_shrink099','--resume','auto','--checkpoint','checkpoints/30bus-single-r50-shrink099/latest.pkl','--max-runtime-hours','22.5']; exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p)})"; status=$?; if [ "$status" -eq 75 ]; then scontrol requeue "$SLURM_JOB_ID"; exit 0; fi; exit "$status"
