#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=00:30:00
#SBATCH --job-name=opf-C-report
#SBATCH --output=QR_logs/multiseed_C_20261007/report-%j.out
set -euo pipefail
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python analysis/summarize_multiseed_C.py
