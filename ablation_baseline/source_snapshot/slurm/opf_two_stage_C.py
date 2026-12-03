#!/usr/bin/env python3
"""Original multi-seed warmup followed by exactly 30 C polishing rounds."""
import argparse
import hashlib
import json
import pickle
import sys
import types
from pathlib import Path
from opf_multiseed_runner import ROOT, enable_float64_qhd, install_compact_logging
NAME='two_stage_C_20261012'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n-bus',type=int,choices=(2,3,5,9,14),required=True)
    p.add_argument('--seed',type=int,choices=(101,202,303,404,505),required=True)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    folder=ROOT/'checkpoints'/NAME/f'{a.n_bus}bus/seed_{a.seed}'
    folder.mkdir(parents=True,exist_ok=True)
    warm=folder/'warmup.pkl'
    if not warm.with_suffix('.done.json').exists():
        if a.prepare_only:
            print('[prepare] warmup required');return 0
        import opf_multiseed_runner
        sys.argv=['opf_multiseed_runner.py','--n-bus',str(a.n_bus),'--seed',str(a.seed),
            '--strategy','original','--checkpoint',str(warm),'--log-folder',
            str(ROOT/'logs'/NAME/f'{a.n_bus}bus/seed_{a.seed}/warmup'),'--max-runtime-hours','21.5']
        status=opf_multiseed_runner.main()
        # Start polish in a fresh allocation so its wall-time budget is intact.
        return 75 if status in (0,75) else status
    raw=warm.read_bytes()
    marker=json.loads(warm.with_suffix('.done.json').read_text())
    assert marker['checkpoint_sha256']==hashlib.sha256(raw).hexdigest()
    payload=pickle.loads(raw)
    assert payload['n_bus']==a.n_bus and payload['config']['simbi_seed']==a.seed
    assert payload['config']['candidate_ranking_mode']=='feasibility_first'
    enable_float64_qhd()
    path=ROOT/'Sympy_OPF_LALM_mu_final_14bus.py'
    source=path.read_text()
    old='if check_flag or (norm_h < config.tol and step_norm < config.tol):'
    assert source.count(old)==1
    source=source.replace(old,'if False:  # fixed 30-round polishing budget')
    module=types.ModuleType('opf_two_stage_solver');module.__file__=str(path)
    sys.modules[module.__name__]=module
    ns=module.__dict__;exec(compile(source,str(path),'exec'),ns)
    install_compact_logging(ns)
    config=ns['SolverConfig'](**payload['config'])
    state=payload['state'];start=int(state['next_iteration'])
    config.candidate_ranking_mode='residual_only'
    config.rho=config.rho_min=config.rho_max=4096.0
    config.max_outer=start+30;config.early_stop_patience=0
    config.max_runtime_seconds=21.5*3600
    config.log_folder=str(ROOT/'logs'/NAME/f'{a.n_bus}bus/seed_{a.seed}/polish')
    model=ns['build_model'](a.n_bus);ns['apply_reference_voltage_bounds'](model)
    initial=folder/'polish_initial.pkl';latest=folder/'latest.pkl'
    if not initial.exists():
        state['rho']=4096.0
        state['log_file']=ns['initialize_qhd_acopf_log'](model,folder=config.log_folder,
            option=config.option,qhd_solver=config.qhd_solver)
        ns['save_checkpoint'](initial,state,n_bus=a.n_bus,mode='coarse_beam',config=config)
    state=ns['load_checkpoint'](latest if latest.exists() else initial,n_bus=a.n_bus,mode='coarse_beam')
    assert state['rho']==4096.0
    metadata=dict(n_bus=a.n_bus,seed=a.seed,start=start,stop=start+30,
        warmup_sha256=marker['checkpoint_sha256'],ranking='residual_only',rho=4096,
        switch_rule='original solver termination',preserve_current_point_and_window=True)
    (folder/'transition.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('[polish]',metadata,flush=True)
    if a.prepare_only:return 0
    control=ns['StopController']();control.install()
    result=ns['run_linear_alm'](model,config,latest,state,control)
    if result.get('restart_required'):return 75
    final=ns['load_checkpoint'](latest,n_bus=a.n_bus,mode='coarse_beam')
    assert final['next_iteration']==start+30
    latest.with_suffix('.done.json').write_text(json.dumps(dict(metadata,
        checkpoint_sha256=hashlib.sha256(latest.read_bytes()).hexdigest()),indent=2)+'\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
