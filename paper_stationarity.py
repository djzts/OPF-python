# HANDOVER-NOTE: First-order KKT diagnostics for original nonlinear ACOPF endpoints: primal feasibility, stationarity, and complementarity.
# Reading entry points: audit, main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Post-hoc first-order KKT audit at FIXED original-model points.

Fits duals by a minimax LP, including complementarity for every engineering
bound, without selecting an active-set tolerance or modifying any primal point.
This is an estimated first-order diagnostic, never a global certificate.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from paper_revision_benchmarks import OUT, ABLATION, native_functions
from ablation_experiment import sha, write_json

CACHE={}

def audit(bus,x):
    if bus not in CACHE: CACHE[bus]=native_functions(bus)
    _,f,g,h,j,bounds=CACHE[bus]
    x=np.asarray(x,dtype=float)
    gf=np.asarray(g(x),dtype=float).reshape(-1)
    residual=np.asarray(h(x),dtype=float).reshape(-1)
    jac=np.asarray(j(x),dtype=float)
    n=len(x);m=len(residual)
    assert jac.shape==(m,n)
    identity=sparse.eye(n,format='csr')
    normal=sparse.hstack([sparse.csr_matrix(jac.T),-identity,identity],format='csr')
    ones=-np.ones((n,1))
    stat_plus=sparse.hstack([normal,ones],format='csr')
    stat_minus=sparse.hstack([-normal,ones],format='csr')
    zero=sparse.csr_matrix((n,m))
    comp_lower=sparse.hstack([zero,sparse.diags(abs(x-bounds[:,0])),sparse.csr_matrix((n,n)),ones],format='csr')
    comp_upper=sparse.hstack([zero,sparse.csr_matrix((n,n)),sparse.diags(abs(bounds[:,1]-x)),ones],format='csr')
    A=sparse.vstack([stat_plus,stat_minus,comp_lower,comp_upper],format='csr')
    b=np.concatenate([-gf,gf,np.zeros(2*n)])
    cost=np.zeros(m+2*n+1);cost[-1]=1.
    solution=linprog(cost,A_ub=A,b_ub=b,bounds=[(None,None)]*m+[(0,None)]*(2*n+1),
        method='highs',options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not solution.success: raise RuntimeError(f'KKT dual-fit LP failed: {bus}-bus {solution.message}')
    lam=solution.x[:m];lower=solution.x[m:m+n];upper=solution.x[m+n:m+2*n]
    stationarity=float(np.max(abs(gf+jac.T@lam-lower+upper)))
    complementarity=float(max(np.max(abs(lower*(x-bounds[:,0]))),np.max(abs(upper*(bounds[:,1]-x)))))
    primal=float(np.max(abs(residual)))
    bound_violation=float(max(0.,np.max(bounds[:,0]-x),np.max(x-bounds[:,1])))
    assert stationarity<=solution.fun+2e-7,(stationarity,solution.fun)
    assert complementarity<=solution.fun+2e-7
    return dict(objective=float(f(x)),primal_rinf=primal,primal_r2=float(np.linalg.norm(residual)),
        bound_violation=bound_violation,stationarity_inf=stationarity,complementarity_inf=complementarity,
        kkt_inf=max(primal,bound_violation,stationarity,complementarity),dual_fit_t=float(solution.fun),
        equality_multipliers=lam,lower_bound_multipliers=lower,upper_bound_multipliers=upper,
        dual_fit_solver='scipy.optimize.linprog/HiGHS',lp_status=int(solution.status),
        note='Post-hoc best-fit first-order residual at a fixed primal point, not the algorithm-produced multiplier residual or a global certificate.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('collection',choices=('references','ablation','tnc','beam'))
    args=p.parse_args()
    folder=OUT/'stationarity'/args.collection
    folder.mkdir(parents=True,exist_ok=True)
    if args.collection=='references': paths=sorted((ABLATION/'reference').glob('*bus.json'))
    elif args.collection=='ablation': paths=sorted((ABLATION/'runs').glob('*bus/*/init_*/result.json'))
    else: paths=sorted((OUT/args.collection).glob('**/result.json'))
    for path in paths:
        row=json.loads(path.read_text())
        # Immutable outputs are keyed by the exact source bytes.
        digest=sha(path)
        target=folder/(str(row['bus'])+'bus_'+digest[:16]+'.json')
        if target.exists(): continue
        result=audit(row['bus'],row['x'] if args.collection=='references' else row['final_x'])
        result.update(bus=row['bus'],source=str(path),source_sha256=digest,collection=args.collection,
            audited_utc=datetime.now(timezone.utc).isoformat(),source_metadata={k:row[k] for k in ('proposal','refine','width','initial_index') if k in row})
        if args.collection=='references': assert result['kkt_inf']<1e-6,result['kkt_inf']
        write_json(target,result,exclusive=True)
        print(f'{args.collection} {row["bus"]}-bus {path.parent.name}: stat={result["stationarity_inf"]:.3e}, KKT={result["kkt_inf"]:.3e}',flush=True)

if __name__=='__main__': main()
