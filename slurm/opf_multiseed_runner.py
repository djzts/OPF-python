#!/usr/bin/env python3
"""Run one reproducible float64 OPF multi-seed benchmark member."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def enable_float64_qhd() -> None:
    """Apply the tested float64 bridge before importing the OPF solver."""
    import jax
    import jax.numpy as jnp
    import qhdopt
    import torch
    from simulated_bifurcation.optimizer.symplectic_integrator import (
        SymplecticIntegrator,
    )

    jax.config.update("jax_enable_x64", True)

    def sample_spins_float64(self):
        one = torch.ones_like(self.position)
        return torch.where(self.position >= 0.0, one, -one)

    SymplecticIntegrator.sample_spins = sample_spins_float64
    qhd_base = qhdopt.QHD

    class QHDFloat64(qhd_base):
        def fun_eval(self, x):
            return self.lambda_numpy(*jnp.asarray(x, dtype=jnp.float64))

        def simbi_setup(self, *args, **kwargs):
            kwargs["dtype"] = torch.float64
            return super().simbi_setup(*args, **kwargs)

        def optimize(self, *args, **kwargs):
            response = super().optimize(*args, **kwargs)
            dtype = getattr(
                self.qhd_base.backend.simbi_solution_vector, "dtype", "unknown"
            )
            print(f"[precision] simbi_solution={dtype}", flush=True)
            return response

    qhdopt.QHD = QHDFloat64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-bus", type=int, choices=(2, 3, 5, 9, 14), required=True)
    parser.add_argument("--strategy", choices=("original", "C"), default="original")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--log-folder", type=Path, required=True)
    parser.add_argument("--max-runtime-hours", type=float, default=21.5)
    parser.add_argument("--resume", choices=("auto", "never"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def install_compact_logging(ns: dict, interval: int = 25) -> None:
    """Keep full numeric evidence in checkpoints while shrinking text logs."""
    original_writer = ns["PrintQHDACOPFResults"]
    append_step = ns["append_step_log"]
    best_seen = [float("inf")]

    def vector_fingerprint(vector) -> str:
        array = np.asarray(vector, dtype=np.float64).reshape(-1)
        digest = hashlib.sha256(array.tobytes()).hexdigest()[:16]
        return (
            f"<checkpoint-vector n={array.size} min={array.min():.10g} "
            f"max={array.max():.10g} sha256={digest}>"
        )

    def compact_writer(
        model,
        solution,
        iteration=None,
        log_file=None,
        folder=".",
        print_to_console=True,
        **kwargs,
    ):
        h_values = kwargs.get("h_x")
        residual = (
            float(np.linalg.norm(np.asarray(h_values, dtype=float)))
            if h_values is not None
            else float("inf")
        )
        is_new_best = residual < best_seen[0] - 1e-12
        if is_new_best:
            best_seen[0] = residual
        note = str(kwargs.get("note", ""))
        periodic = iteration is not None and int(iteration) % interval == 0
        terminal = note.startswith("best_iteration") or note.startswith("final")
        if is_new_best or periodic or terminal:
            return original_writer(
                model,
                solution,
                iteration=iteration,
                log_file=log_file,
                folder=folder,
                print_to_console=False,
                **kwargs,
            )

        max_abs_h = (
            float(np.max(np.abs(np.asarray(h_values, dtype=float))))
            if h_values is not None
            else float("nan")
        )
        lambda_values = kwargs.get("lambda_vec")
        lambda_inf = (
            float(np.max(np.abs(np.asarray(lambda_values, dtype=float))))
            if lambda_values is not None
            else float("nan")
        )
        append_step(
            log_file,
            "iteration_summary "
            f"iter={iteration}, objective={float(kwargs.get('objective_value', math.nan)):.15g}, "
            f"l2_norm_h={residual:.15g}, max_abs_h={max_abs_h:.15g}, "
            f"lambda_inf={lambda_inf:.15g}, rho={float(kwargs.get('rho', math.nan)):.15g}, "
            f"alpha={float(kwargs.get('alpha', math.nan)):.15g}, "
            f"feasible={bool(kwargs.get('feasibility', False))}, note={note}",
        )
        return log_file

    runtime_globals = ns["run_linear_alm"].__globals__
    runtime_globals["format_step_vector"] = vector_fingerprint
    runtime_globals["PrintQHDACOPFResults"] = compact_writer


def main() -> int:
    args = parse_args()
    enable_float64_qhd()
    ns = runpy.run_path(
        str(ROOT / "Sympy_OPF_LALM_mu_final_14bus.py"),
        run_name="opf_multiseed_solver",
    )
    install_compact_logging(ns)

    config = ns["SolverConfig"]()
    config.n_bus = args.n_bus
    config.max_outer = 2000
    config.tol = 1e-5
    config.n_linearization_points = 1
    config.beam_refine_keep = 1
    config.beam_refine_limit = 1
    config.early_stop_patience = 100
    config.candidate_ranking_mode = "feasibility_first"
    config.feasibility_first_threshold = 1e-4
    config.feasibility_objective_weight = 1e-3
    config.rho = 64.0
    config.alpha = 5.0
    config.rho_max = 4096.0
    config.rho_plateau_multiplier = 2.0
    config.plateau_window = 6
    config.adaptive_qhd_stages = True
    config.simbi_seed = args.seed
    config.qhd_verbose = False
    config.print_to_console = False
    config.compact_logging = True
    config.full_snapshot_interval = 25
    config.show_plot = False
    config.log_folder = str(args.log_folder)
    config.max_runtime_seconds = args.max_runtime_hours * 3600.0

    if args.strategy == "C":
        config.candidate_ranking_mode = "residual_only"
        config.rho = config.rho_min = config.rho_max = 4096.0

    print(
        "[experiment] "
        f"bus={args.n_bus} seed={args.seed} precision=float64 "
        f"strategy={args.strategy} beam=1 ranking={config.candidate_ranking_mode} threshold=1e-4 "
        f"rho={config.rho} rho_max={config.rho_max} alpha=5 adaptive_qhd=True",
        flush=True,
    )
    if args.dry_run:
        model = ns["build_model"](args.n_bus)
        ref_bus = ns["apply_reference_voltage_bounds"](model)
        ns["validate_config"](config)
        print(
            f"[dry-run] variables={len(model.variable_list)} "
            f"constraints={len(model.build_h_symbolic())} ref_bus={ref_bus}",
            flush=True,
        )
        return 0

    args.log_folder.mkdir(parents=True, exist_ok=True)
    resume_state = None
    if args.resume == "auto" and args.checkpoint.is_file():
        resume_state = ns["load_checkpoint"](
            args.checkpoint, n_bus=args.n_bus, mode="coarse_beam"
        )

    if args.strategy == "C" and resume_state is not None:
        import pickle
        with args.checkpoint.open("rb") as stream:
            saved_config = pickle.load(stream)["config"]
        if (saved_config["candidate_ranking_mode"] != "residual_only"
                or float(resume_state["rho"]) != 4096.0):
            raise ValueError("Refusing to resume a non-C checkpoint in strategy C")

    controller = ns["StopController"]()
    controller.install()
    model = ns["build_model"](args.n_bus)
    ref_bus = ns["apply_reference_voltage_bounds"](model)
    print(f"[experiment] ref_bus={ref_bus}", flush=True)
    result = ns["run_linear_alm"](
        model, config, args.checkpoint, resume_state, controller
    )
    if not result.get("restart_required"):
        final_state = ns["load_checkpoint"](args.checkpoint, n_bus=args.n_bus, mode="coarse_beam")
        marker = {"n_bus": args.n_bus, "seed": args.seed, "strategy": args.strategy,
                  "next_iteration": final_state["next_iteration"],
                  "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}
        args.checkpoint.with_suffix(".done.json").write_text(json.dumps(marker, indent=2)+"\n")
    return ns["RESTART_EXIT_CODE"] if result.get("restart_required") else 0


if __name__ == "__main__":
    raise SystemExit(main())
