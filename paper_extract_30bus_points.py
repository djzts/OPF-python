# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Read-only extraction of the two existing 30-bus continuation endpoints."""
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np
old=Path('/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python/reports/30bus_AC_20261013')
rows=[]
for variant in ('A','C'):
    path=old/variant/'latest.pkl';data=path.read_bytes();state=pickle.loads(data)['state'];row=state['metric_history'][-1]
    rows.append(dict(bus=30,variant=variant,source=str(path),source_sha256=hashlib.sha256(data).hexdigest(),
        x=np.asarray(state['xk']).tolist(),objective=row['objective'],r2=row['l2_norm_h'],rinf=row['max_abs_h']))
target=Path(__file__).resolve().parent/'results/paper_revision_20261129/legacy_30bus_points.json'
with target.open('x',encoding='utf-8') as stream:json.dump(rows,stream,indent=2)
print('Extracted two existing 30-bus endpoints')
