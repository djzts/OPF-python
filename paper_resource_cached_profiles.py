# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Anchor offline resource counts to the two EXISTING profiled hardware grids."""
from pathlib import Path
import hashlib
import json
import numpy as np
import paper_resource_analysis as analysis

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/paper_revision_20261129/resources_cached_profiles'
OUT.mkdir(exist_ok=True)
sources=[(2,2,Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean\hardware_evidence\plan.json'),'energies'),
    (3,4,Path(r'E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results\qlalm_3bus_r4_20261112\round-2.json'),'values')]
for bus,d,path,key in sources:
    target=OUT/f'{bus}bus.json'
    if target.exists():continue
    values=np.asarray(json.loads(path.read_text())[key][:4**d],dtype=float)
    values=10*(values-values.min())/np.ptp(values)
    q=2*d
    bits=np.arange(2**q)
    parity=np.array([int(v).bit_count()%2 for v in bits])
    basis=1-2*parity[bits[:,None]&bits]
    coeff=basis.T@values/len(values)
    retained=np.array([int(mask).bit_count()<=1 for mask in bits])
    projected=basis[:,retained]@coeff[retained]
    error=float(np.linalg.norm(values-projected)/np.linalg.norm(values-values.mean()))
    walsh,dense=analysis.circuits(4,d,values,coeff)
    row=dict(bus=bus,M=4,d=d,qubits=q,steps=analysis.STEPS,dense=analysis.counts(dense),walsh=analysis.counts(walsh),
        centered_relative_projection_error=error,source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        qiskit_version=analysis.qiskit.__version__,normalization='Exact cached potential span normalized to 10 before projection; uniform comparison, not a rerun of a sampling experiment',
        hardware_jobs_submitted=0,optimization_level=1,seed_transpiler=19,logical_all_to_all=True)
    with target.open('x',encoding='utf-8') as f:json.dump(row,f,indent=2)
    print(bus,'dense',row['dense']['depth'],row['dense']['two_qubit'],'Walsh',row['walsh']['depth'],row['walsh']['two_qubit'],'projection error',error,flush=True)
