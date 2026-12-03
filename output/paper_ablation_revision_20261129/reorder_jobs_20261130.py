# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: call.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Authorized scheduling change only; keep all scientific settings and results."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import subprocess

ROOT = Path('/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7')
OUT = ROOT/'results/paper_revision_20261129'
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
DEST = OUT/'deployment'/('schedule_'+STAMP)
DEST.mkdir()
events = []

def call(args):
    result = subprocess.run(args, capture_output=True, text=True)
    events.append(dict(command=args, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    (DEST/'events.json').write_text(json.dumps(events, indent=2))
    if result.returncode:
        raise RuntimeError(events[-1])
    return result.stdout.strip()

# Preserve the last completed generations before requesting scheduler requeue.
saved = []
for path in sorted((OUT/'beam_legacy'/'14bus').rglob('latest.pkl')):
    target = DEST/'checkpoints'/path.relative_to(OUT/'beam_legacy')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    saved.append(dict(path=str(path), backup=str(target), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
(DEST/'checkpoints.json').write_text(json.dumps(saved, indent=2))

first = list(range(26,35))  # remaining 2-bus and all 3-bus starts; task25 already complete
second = list(range(35,45)) # 5-bus and 9-bus
dependency = 'afterok:' + ':'.join(f'443198_{i}' for i in first)
for i in second:
    call(['scontrol','update',f'JobId=443198_{i}',f'Dependency={dependency}'])

# Gate uses one CPU only and releases the held 14-bus runs after every small case.
script = DEST/'release_14bus.sh'
script.write_text('''#!/bin/bash
#SBATCH -p csi
#SBATCH -A csibnl
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --job-name=paper-release-14bus
set -euo pipefail
cd "'''+str(ROOT)+'''"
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
''')
all_small = 'afterok:' + ':'.join(f'443198_{i}' for i in first+second)
gate = call(['sbatch','--parsable',f'--dependency={all_small}',f'--output={DEST}/release_14bus.log',str(script)])
(DEST/'PLAN.json').write_text(json.dumps(dict(authorization='User: 2/3 first, 5/9 next, 14 last; scheduling only',
    gate_job=gate,first=first,second=second,last=list(range(25)),gpu_cap=16,
    checkpoint_note='Resume from last completed generation; partial generation may be discarded as in scheduled requeue.'),indent=2))

for i in range(16,25):
    call(['scontrol','hold',f'443198_{i}'])
for i in range(16):
    call(['scontrol','requeuehold',f'443198_{i}'])
print(json.dumps(dict(schedule_folder=str(DEST),gate_job=gate,checkpoint_backups=len(saved))))
