#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=00:30:00
#SBATCH --job-name=opf-two-report
#SBATCH --output=QR_logs/two_stage_C_20261012/report-%j.out
set -euo pipefail
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python analysis/summarize_two_stage_C.py
