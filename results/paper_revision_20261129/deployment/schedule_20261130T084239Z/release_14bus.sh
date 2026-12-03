#!/bin/bash
# HANDOVER-NOTE: Shell/Slurm entry point configuring the working directory, environment, resources, and experiment command.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --job-name=paper-release-14bus
set -euo pipefail
cd "/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7"
/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python - <<'PY'
from pathlib import Path
import json
root=Path('results/paper_revision_20261129/beam_legacy')
for bus in (2,3,5,9):
    for i in range(5):
        p=root/f'{bus}bus'/'w1_on'/f'init_{i}'/'result.json'
        row=json.loads(p.read_text())
        assert row['bus']==bus and row['initial_index']==i
print('All 20 small-system SB runs complete; releasing 14-bus checkpoints.')
PY
for i in $(seq 0 24); do scontrol release "443198_${i}"; done
