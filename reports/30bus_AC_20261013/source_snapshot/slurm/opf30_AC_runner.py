#!/usr/bin/env python3
"""Controlled 30-round continuation of the frozen seed303 checkpoint."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from opf_multiseed_runner import ROOT, enable_float64_qhd, install_compact_logging

OUT = ROOT / 'reports/30bus_AC_20261013'
SOURCE = OUT / 'source.pkl'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['A', 'C'])
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    enable_float64_qhd()
    path = ROOT / 'Sympy_OPF_LALM_mu_final_14bus.py'
    source = path.read_text()
    old = 'if check_flag or (norm_h < config.tol and step_norm < config.tol):'
    assert source.count(old) == 1
    source = source.replace(old, 'if False:  # fixed-budget experiment: record feasibility, continue all 30 rounds')
    ns = {'__name__': 'opf30_AC_solver', '__file__': str(path)}
    # Dataclasses require an importable module while executing the solver source.
    import types
    module = types.ModuleType(ns['__name__'])
    module.__dict__.update(ns)
    sys.modules[module.__name__] = module
    ns = module.__dict__
    exec(compile(source, str(path), 'exec'), ns)
    install_compact_logging(ns)
    payload = pickle.loads(SOURCE.read_bytes())
    state = payload['state']
    start = int(state['next_iteration'])
    config = ns['SolverConfig'](**payload['config'])
    config.max_outer = start + 30
    config.early_stop_patience = 0
    config.print_to_console = False
    config.qhd_verbose = False
    config.show_plot = False
    config.compact_logging = True
    config.max_runtime_seconds = 21.5 * 3600
    folder = OUT / args.variant
    folder.mkdir(exist_ok=True)
    config.log_folder = str(folder)
    model = ns['build_model'](30)
    ns['apply_reference_voltage_bounds'](model)
    if args.variant == 'C':
        state['rho'] = config.rho = config.rho_min = config.rho_max = 4096.0
        config.candidate_ranking_mode = 'residual_only'
    ns['validate_config'](config)
    checkpoint = folder / 'latest.pkl'
    initial = folder / 'initial.pkl'
    if not initial.exists():
        state['log_file'] = ns['initialize_qhd_acopf_log'](
            model, folder=str(folder), option=config.option, qhd_solver=config.qhd_solver)
        ns['save_checkpoint'](initial, state, n_bus=30, mode='coarse_beam', config=config)
    state = ns['load_checkpoint'](checkpoint if checkpoint.exists() else initial,
                                  n_bus=30, mode='coarse_beam')
    metadata = dict(variant=args.variant, start=start, stop=start+30,
                    source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    ranking='residual_only' if args.variant == 'C' else config.candidate_ranking_mode,
                    window_policy='preserve checkpoint bounds and original shrink rule',
                    convergence_stop_disabled=True)
    (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('[experiment]', metadata, flush=True)
    if args.prepare_only:
        return 0
    controller = ns['StopController']()
    controller.install()
    result = ns['run_linear_alm'](model, config, checkpoint, state, controller)
    if result.get('restart_required'):
        return 75
    final = ns['load_checkpoint'](checkpoint, n_bus=30, mode='coarse_beam')
    assert final['next_iteration'] == start + 30, final['next_iteration']
    checkpoint.with_suffix('.done.json').write_text(json.dumps(dict(
        variant=args.variant, next_iteration=final['next_iteration'],
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()),indent=2)+'\n')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
