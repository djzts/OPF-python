#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=00:15:00
#SBATCH --job-name=opf14-compare
#SBATCH --output=reports/14bus_threshold_seed202_20261005/report-%j.out
set -euo pipefail
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python analysis/summarize_14bus_threshold.py
