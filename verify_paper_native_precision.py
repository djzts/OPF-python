# HANDOVER-NOTE: Validation script checking encoding, solver policies, numerical results, or reproducibility.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Bitwise two-round regression with the original native SB precision path."""
from pathlib import Path
import json
import os
import numpy as np
from ablation_experiment import ROOT,BASELINE,load_module,read_checkpoint,write_json
from paper_revision_benchmarks import OUT

os.chdir(ROOT)
folder=OUT/'verification/native_precision_regression'
folder.mkdir(parents=True,exist_ok=True)
helper=load_module('paper_native_regression_logging',BASELINE/'slurm/opf_multiseed_runner.py')
import qhdopt
assert qhdopt.QHD.__name__=='QHD', 'The float64 bridge must not be installed'
states=[]
for name,path in (('original',BASELINE/'Sympy_OPF_LALM_mu_final_14bus.py'),('modified',ROOT/'Sympy_OPF_LALM_mu_final_14bus.py')):
    mod=load_module('paper_native_'+name,path)
    helper.install_compact_logging(mod.__dict__)
    cfg=mod.SolverConfig();cfg.n_bus=2;cfg.max_outer=2
    cfg.show_plot=cfg.qhd_verbose=cfg.print_to_console=False;cfg.compact_logging=True
    cfg.log_folder=str(folder/name);Path(cfg.log_folder).mkdir()
    if hasattr(cfg,'ablation_diagnostics'):cfg.ablation_diagnostics=True
    model=mod.build_model(2);mod.apply_reference_voltage_bounds(model)
    checkpoint=folder/(name+'.pkl');assert not checkpoint.exists()
    mod.run_linear_alm(model,cfg,checkpoint)
    states.append(read_checkpoint(checkpoint))
count=0
for key in ('xk','lambda_vec','qhd_var_bound_list','linearization_points','alpha','rho'):
    a,b=(np.asarray(s[key]) for s in states);assert a.dtype==b.dtype and a.shape==b.shape
    assert a.tobytes()==b.tobytes(),key
    count+=a.size
for a,b in zip(states[0]['metric_history'],states[1]['metric_history']):
    for key in ('objective','max_abs_h','l2_norm_h'):
        assert np.float64(a[key]).tobytes()==np.float64(b[key]).tobytes(),key
        count+=1
write_json(folder/'PASS.json',dict(rounds=2,seed=42,bitwise_values_checked=int(count),
    native_qhd_class=qhdopt.QHD.__name__,precision_override_used=False),exclusive=True)
print('PASS native precision regression',count,flush=True)
