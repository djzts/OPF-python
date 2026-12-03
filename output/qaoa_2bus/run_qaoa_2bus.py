# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: parse_args, enable_verbose_qaoa, main, ibmq_setup_verbose.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""2-bus QHD-QAOA experiment runner.

Runs Sympy_OPF_LALM_mu_final_2bus_muti_state_beam.py's beam-search linear ALM
with qhd_solver="ibmq" (QAOA on the Qiskit Aer simulator) without editing the
main script. Run from the repo root with the QAOA venv:

    .venv_ibmq_poc/Scripts/python.exe output/qaoa_2bus/run_qaoa_2bus.py --tag smoke --max-outer 2

Helper modules: `Sympy_OPF_LALM_class` and `opf_beam_selection` are taken from
the sibling OPF-python-SC repo (the main script here is that repo's script plus
the ibmq option); `qhdopt` (with the ibmq backend) is taken from this repo.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SC_REPO = REPO_ROOT.parents[1] / "OPF-python-SC"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(1, str(SC_REPO))

import matplotlib

matplotlib.use("Agg")

import Sympy_OPF_LALM_class as lalm_class  # noqa: E402

lalm_class._open_file_in_vscode = lambda *args, **kwargs: None

import Sympy_OPF_LALM_mu_final_2bus_muti_state_beam as opf  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--solver", default="ibmq", choices=["ibmq", "gurobi", "simbi", "openjij"])
    parser.add_argument("--max-outer", type=int, default=200)
    parser.add_argument("--max-runtime", type=float, default=4 * 60 * 60)
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--beam", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose-qaoa", action="store_true",
                        help="print per-COBYLA-evaluation energy/RSS from the ibmq backend")
    return parser.parse_args()


def enable_verbose_qaoa():
    from qhdopt import QHD

    original_setup = QHD.ibmq_setup

    def ibmq_setup_verbose(self, *args, **kwargs):
        kwargs["verbose_progress"] = True
        return original_setup(self, *args, **kwargs)

    QHD.ibmq_setup = ibmq_setup_verbose


def main():
    args = parse_args()
    if args.verbose_qaoa:
        enable_verbose_qaoa()
    out_dir = REPO_ROOT / "output" / "qaoa_2bus" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    config = opf.SolverConfig(
        n_bus=2,
        qhd_solver=args.solver,
        max_outer=args.max_outer,
        max_runtime_seconds=args.max_runtime,
        n_linearization_points=args.beam,
        ibmq_resolution_bits=args.bits,
        ibmq_shots=args.shots,
        ibmq_reps=args.reps,
        ibmq_maxiter=args.maxiter,
        ibmq_seed=args.seed,
        ibmq_use_simulator=True,
        show_plot=False,
        log_folder=str(out_dir / "logs"),
    )
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))

    model = opf.build_model(config.n_bus)
    ref_bus_id = opf.apply_reference_voltage_bounds(model)
    print("variables:", [str(v) for v in model.variable_list])
    print("reference bus:", ref_bus_id)

    t0 = time.monotonic()
    result = opf.run_linear_alm(model, config)
    elapsed = time.monotonic() - t0
    print(f"\n[runner] total wall time: {elapsed:.1f} s")

    summary = {"tag": args.tag, "wall_seconds": elapsed}
    if isinstance(result, dict):
        for key, value in result.items():
            try:
                json.dumps(value)
                summary[key] = value
            except TypeError:
                summary[key] = repr(value)
    else:
        summary["result_repr"] = repr(result)[:5000]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
