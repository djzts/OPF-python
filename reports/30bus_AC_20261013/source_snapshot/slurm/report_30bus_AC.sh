#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=00:15:00
#SBATCH --job-name=opf30-compare
#SBATCH --output=reports/30bus_AC_20261013/report-%j.out
set -euo pipefail
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python analysis/summarize_30bus_AC.py
