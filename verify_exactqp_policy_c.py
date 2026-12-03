# HANDOVER-NOTE: Validation script checking encoding, solver policies, numerical results, or reproducibility.
# Reading entry points: main, compare.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Full 2-bus original-search + 30-round C bitwise SB regression on one host."""
from __future__ import annotations
import sys
import types
import numpy as np
from ablation_experiment import (ROOT, OUT, BASELINE, configuration, load_module,
                                 load_solver, read_checkpoint, write_json, sha)
from run_exactqp_ablation import regression


def main():
    folder = OUT / "verification" / "full_policy_c"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "PASS.json").exists(): return
    regression(OUT, 2000)
    states = []
    for baseline in (True, False):
        tag = "original" if baseline else "modified"
        if baseline:
            path = BASELINE / "Sympy_OPF_LALM_mu_final_14bus.py"
            source = path.read_text()
            old = "if check_flag or (norm_h < config.tol and step_norm < config.tol):"
            assert source.count(old) == 1
            # Exactly the transformation in the archived Policy C driver.
            source = source.replace(old, "if False:  # fixed 30-round polishing budget")
            solver = types.ModuleType("original_policy_c")
            solver.__file__ = str(path)
            sys.modules[solver.__name__] = solver
            exec(compile(source, str(path), "exec"), solver.__dict__)
            helper = load_module("policy_c_logging", BASELINE / "slurm" / "opf_multiseed_runner.py")
            helper.install_compact_logging(solver.__dict__)
        else:
            solver = load_solver()
        config = configuration(solver, 2)
        state = read_checkpoint(OUT / "verification" / "regression_2000" / f"{tag}.pkl")
        start = int(state["next_iteration"])
        config.candidate_ranking_mode = "residual_only"
        config.rho = config.rho_min = config.rho_max = 4096.
        config.max_outer, config.early_stop_patience = start+30, 0
        if not baseline: config.fixed_polish = True
        logs = folder / tag
        logs.mkdir(exist_ok=True)
        config.log_folder = str(logs)
        model = solver.build_model(2)
        solver.apply_reference_voltage_bounds(model)
        state["rho"] = 4096.
        state["log_file"] = solver.initialize_qhd_acopf_log(model, folder=str(logs), option=1, qhd_solver="simbi")
        checkpoint = folder / f"{tag}.pkl"
        if not checkpoint.exists(): solver.run_linear_alm(model, config, checkpoint, state)
        states.append(read_checkpoint(checkpoint))
    count = [0]
    def compare(a, b, key="state"):
        if isinstance(a, dict):
            for k in a:
                if k != "log_file": compare(a[k], b[k], key+"."+k)
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), key
            for i,v in enumerate(a): compare(v,b[i],f"{key}[{i}]")
        elif isinstance(a, np.ndarray):
            assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),key
            count[0] += a.size
        elif isinstance(a, float):
            assert np.float64(a).tobytes()==np.float64(b).tobytes(),key
            count[0] += 1
        else: assert a==b,key
    compare(*states)
    write_json(folder / "PASS.json", dict(bus=2, seed=101, total_rounds=states[0]["next_iteration"],
        polish_rounds=30, bitwise_values_checked=count[0],
        baseline_sha256=sha(folder / "original.pkl"), modified_sha256=sha(folder / "modified.pkl")), exclusive=True)
    print("Full SB Policy C bitwise regression: PASS", flush=True)


if __name__ == "__main__": main()
