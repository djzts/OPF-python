# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: check_sources, prepare, load_legacy_solver, points, run_beam.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Paired legacy-protocol beam/TNC repeats; never mutate the exact-QP matrix."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import minimize
from ablation_experiment import ROOT, OUT as ABLATION, BASELINE, load_module, read_checkpoint, sha, write_json

OUT = ROOT / 'results' / 'paper_revision_20261129'
BEAM_TASKS = [(14,w,r,i) for w,r in ((10,'off'),(1,'on'),(2,'on'),(5,'on'),(10,'on')) for i in range(5)]
BEAM_TASKS += [(b,1,'on',i) for b in (2,3,5,9) for i in range(5)]
TNC_TASKS = [(b,i) for b in (2,3,5,9,14) for i in range(5)]
PENALTIES = (128.,512.,2048.,8192.,32768.,131072.,524288.)

def check_sources():
    manifest = json.loads((OUT/'manifest_legacy_precision.json').read_text())
    for name,digest in manifest['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError(f'Frozen source changed: {name}')
    if sha(ABLATION/'initial_points.json') != manifest['initial_points_sha256']:
        raise ValueError('Paired initial points changed')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    parent = json.loads((ABLATION/'manifest.json').read_text())
    sources = dict(parent['source_sha256'])
    sources['paper_revision_benchmarks.py'] = sha(Path(__file__))
    manifest = dict(source_sha256=sources,initial_points_sha256=sha(ABLATION/'initial_points.json'),
        beam_tasks=BEAM_TASKS,tnc_tasks=TNC_TASKS,penalties=PENALTIES,
        protocol='Legacy single-stage SB defaults and native numerical path (NO float64 bridge): rho_max512, fixed r25/4096 agents/42000 steps, seed42, no policy C; width=retained count, TNC limit min(width,3). TNC baseline: seven published penalty stages, 1800 maxfun each, gtol1e-8 ftol1e-12 xtol1e-10; stop on best rinf<=1e-5. Paired starts reused verbatim from exact-QP matrix; bound clipping for TNC is recorded.',
        authorization='User approved legacy single-stage protocol for Table III on 2026-11-29; no new hardware jobs.',
        tnc_wall_time='Solve wall time excludes model compilation; instrumented function/gradient calls counted.',
        sb_wall_time='Sum of instrumented complete outer-round wall times; queueing, setup, checkpoint serialization and discarded interrupted work excluded.')
    write_json(OUT/'manifest_legacy_precision.json',manifest,exclusive=True)

def load_legacy_solver():
    """Keep the native backend defaults; reuse only the logging helper."""
    os.chdir(ROOT)
    import matplotlib
    matplotlib.use('Agg')
    helper=load_module('paper_legacy_logging',BASELINE/'slurm/opf_multiseed_runner.py')
    solver=load_module('paper_legacy_solver',ROOT/'Sympy_OPF_LALM_mu_final_14bus.py')
    helper.install_compact_logging(solver.__dict__)
    assert not hasattr(__import__('qhdopt').QHD,'_paper_precision_override')
    return solver

def points(bus):
    return np.asarray(json.loads((ABLATION/'initial_points.json').read_text())['cases'][str(bus)]['points'])

def run_beam(index):
    check_sources()
    bus,width,refine,initial = BEAM_TASKS[index]
    folder = OUT/'beam_legacy'/f'{bus}bus'/f'w{width}_{refine}'/f'init_{initial}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists(): return 0
    import torch
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Supplementary SB repeats require the authorized A100 allocation')
    solver = load_legacy_solver()
    cfg = solver.SolverConfig()
    cfg.n_bus=bus
    cfg.n_linearization_points=cfg.beam_refine_keep=width
    cfg.beam_refine_limit=min(width,3)
    cfg.refine=refine
    cfg.qhd_refine=cfg.beam_refine_candidates=(refine=='on')
    cfg.initial_point=points(bus)[initial].tolist()
    cfg.ablation_diagnostics=True
    cfg.show_plot=cfg.qhd_verbose=cfg.print_to_console=False
    cfg.compact_logging=True
    cfg.max_runtime_seconds=21.5*3600
    assert cfg.rho_max==512. and not cfg.adaptive_qhd_stages and cfg.simbi_seed==42
    assert cfg.simbi_resolution==25 and cfg.simbi_agents==4096 and cfg.simbi_max_steps==42000
    attempt=0
    while (folder/f'attempt_{attempt}').exists(): attempt+=1
    cfg.log_folder=str(folder/f'attempt_{attempt}')
    Path(cfg.log_folder).mkdir()
    if not (folder/'config.json').exists(): write_json(folder/'config.json',asdict(cfg),exclusive=True)
    checkpoint=folder/'latest.pkl'
    state=read_checkpoint(checkpoint) if checkpoint.exists() else None
    model=solver.build_model(bus)
    solver.apply_reference_voltage_bounds(model)
    if state is not None:
        state['log_file']=solver.initialize_qhd_acopf_log(model,folder=cfg.log_folder,option=cfg.option,qhd_solver=cfg.qhd_solver)
    stop=solver.StopController();stop.install()
    outcome=solver.run_linear_alm(model,cfg,checkpoint,state,stop)
    state=read_checkpoint(checkpoint)
    history=state['metric_history']
    write_json(folder/'history.json',history)
    if outcome.get('restart_required'): return 75
    best=min(history,key=lambda r:(r['max_abs_h'],r['l2_norm_h']))
    final=history[-1]
    result=dict(bus=bus,width=width,refine=refine,initial_index=initial,seed=42,
        rounds=len(history),best_rinf=best['max_abs_h'],best_r2=best['l2_norm_h'],
        best_objective=best['objective'],best_x=best['x'],final_rinf=final['max_abs_h'],
        final_r2=final['l2_norm_h'],final_objective=final['objective'],final_x=final['x'],
        final_lambda=state['lambda_vec'],solve_seconds=sum(r['wall_seconds'] for r in history),
        tnc_nfev=sum(r['tnc_nfev'] for r in history),
        first_rinf_1e4=next((r['iter']+1 for r in history if r['max_abs_h']<=1e-4),None),
        first_rinf_1e5=next((r['iter']+1 for r in history if r['max_abs_h']<=1e-5),None),
        history_sha256=sha(folder/'history.json'),checkpoint_sha256=sha(checkpoint))
    write_json(folder/'result.json',result,exclusive=True)
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('_x') and k!='final_lambda'}),flush=True)
    return 0

def native_functions(bus):
    from reference_exactqp_ipopt import reference_model_helpers
    helper=reference_model_helpers()
    model=helper.build_model(bus)
    helper.apply_reference_voltage_bounds(model)
    f,g=helper._lambdify_scalar_and_grad(model._build_objective_expr(),model.variable_list)
    h,j=helper._lambdify_constraints_and_jac(model.build_h_symbolic(ref_bus_id=None),model.variable_list)
    return model,f,g,h,j,np.asarray(model.Var_bound_list,dtype=float)

def run_tnc(index):
    check_sources()
    bus,initial=TNC_TASKS[index]
    folder=OUT/'tnc'/f'{bus}bus'/f'init_{initial}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists(): return 0
    model,f,g,h,j,bounds=native_functions(bus)
    from opf_checkpoint import StopController
    stop=StopController();stop.install()
    supplied=points(bus)[initial]
    x=np.clip(supplied,bounds[:,0],bounds[:,1])
    history=[];stages=[];nfev=nit=0;elapsed=0.
    def metrics(z):
        residual=np.asarray(h(z),dtype=float).reshape(-1)
        return float(f(z)),float(np.linalg.norm(residual)),float(np.max(abs(residual)))
    best_x=x.copy();best=metrics(x)
    stage_start=0
    checkpoint=folder/'checkpoint.json'
    if checkpoint.exists():
        state=json.loads(checkpoint.read_text())
        x=np.asarray(state['x']);best_x=np.asarray(state['best_x']);best=tuple(state['best'])
        history=state['history'];stages=state['stages'];stage_start=len(stages)
        nfev=state['nfev'];nit=state['nit'];elapsed=state['elapsed']
    for penalty in PENALTIES[stage_start:]:
        tick=time.perf_counter();calls=0
        def fun_grad(z):
            nonlocal calls
            calls+=1
            residual=np.asarray(h(z),dtype=float).reshape(-1)
            return float(f(z))+.5*penalty*(residual@residual),np.asarray(g(z),dtype=float).reshape(-1)+penalty*np.asarray(j(z),dtype=float).T@residual
        def callback(z):
            nonlocal nit,best,best_x
            nit+=1
            obj,r2,rinf=metrics(z)
            history.append(dict(iteration=nit,stage_rho=penalty,x=z.tolist(),objective=obj,r2=r2,rinf=rinf,nfev=nfev+calls,seconds=elapsed+time.perf_counter()-tick))
            if (rinf,r2)<(best[2],best[1]): best=(obj,r2,rinf);best_x=z.copy()
        result=minimize(fun_grad,x,jac=True,method='TNC',bounds=list(map(tuple,bounds)),callback=callback,
            options=dict(maxfun=1800,ftol=1e-12,gtol=1e-8,xtol=1e-10))
        elapsed+=time.perf_counter()-tick
        assert result.nfev==calls,(result.nfev,calls)
        nfev+=calls
        x=np.clip(result.x,bounds[:,0],bounds[:,1])
        current=metrics(x)
        if (current[2],current[1])<(best[2],best[1]): best=current;best_x=x.copy()
        stages.append(dict(penalty=penalty,status=int(result.status),message=str(result.message),nfev=calls,nit=int(result.nit),final_objective=current[0],final_r2=current[1],final_rinf=current[2]))
        write_json(checkpoint,dict(x=x,best_x=best_x,best=best,history=history,stages=stages,nfev=nfev,nit=nit,elapsed=elapsed))
        print(f'{bus}-bus init{initial} rho{penalty:g} rinf{current[2]:.3e} calls{calls}',flush=True)
        if best[2]<=1e-5: break
        if stop.requested: return 75
    write_json(folder/'history.json',history,exclusive=True)
    final=metrics(x)
    import scipy
    summary=dict(bus=bus,initial_index=initial,method='TNC_penalty',scipy_version=scipy.__version__,
        supplied_start=supplied,actual_start=np.clip(supplied,bounds[:,0],bounds[:,1]),
        start_clipping_inf=float(np.max(abs(supplied-np.clip(supplied,bounds[:,0],bounds[:,1])))),
        best_objective=best[0],best_r2=best[1],best_rinf=best[2],best_x=best_x,
        final_objective=final[0],final_r2=final[1],final_rinf=final[2],final_x=x,
        solve_seconds=elapsed,tnc_nfev=nfev,iterations=nit,stages=stages,
        first_rinf_1e4=next((r['iteration'] for r in history if r['rinf']<=1e-4),None),
        first_rinf_1e5=next((r['iteration'] for r in history if r['rinf']<=1e-5),None),
        history_sha256=sha(folder/'history.json'))
    write_json(folder/'result.json',summary,exclusive=True)
    print(f'TNC COMPLETE {bus}-bus init{initial}',flush=True)
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('prepare','beam','tnc'))
    p.add_argument('index',type=int,nargs='?',default=0)
    args=p.parse_args()
    if args.kind=='prepare': prepare();return 0
    return run_beam(args.index) if args.kind=='beam' else run_tnc(args.index)

if __name__=='__main__': raise SystemExit(main())
