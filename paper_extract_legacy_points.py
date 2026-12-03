# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Read-only extraction of the existing five-seed final points on BNL."""
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np

OLD=Path('/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF-python')
NEW=Path(__file__).resolve().parent/'results/paper_revision_20261129/legacy_multiseed_points.json'
rows=[]
for bus in (2,3,5,9,14):
    for seed in (101,202,303,404,505):
        p=OLD/'checkpoints/two_stage_C_20261012'/f'{bus}bus'/f'seed_{seed}'/'latest.pkl'
        data=p.read_bytes();s=pickle.loads(data)['state'];h=s['metric_history'][-1]
        rows.append(dict(bus=bus,seed=seed,source=str(p),source_sha256=hashlib.sha256(data).hexdigest(),
            x=np.asarray(s['xk']).tolist(),lambda_vec=np.asarray(s['lambda_vec']).tolist(),
            objective=h['objective'],r2=h['l2_norm_h'],rinf=h['max_abs_h']))
with NEW.open('x',encoding='utf-8') as stream: json.dump(rows,stream,indent=2)
print(f'Extracted {len(rows)} archived final points without changing original checkpoints')
