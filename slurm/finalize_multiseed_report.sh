#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --time=00:30:00
#SBATCH --job-name=opf-ms-report
#SBATCH --output=QR_logs/multiseed_1e-4/report-%j.out

set -euo pipefail

source /direct/sdcc+u/zzhao3/Software/miniforge3/etc/profile.d/conda.sh
conda activate qhd_linux
cd /direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python

python analysis/summarize_multiseed.py --require-complete
