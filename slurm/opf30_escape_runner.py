"""Run compact, feasibility-repair escape continuations for 30-bus A/C."""

from __future__ import annotations

import argparse
import hashlib
import math
import runpy
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


STRATEGIES = {
    "a": {
        "label": "A",
        "seed": 101,
        "alpha": 0.1,
        "rho": 4096.0,
        "target_factor": 1.0 / 128.0,
        "cooldown": 8,
        "float64": False,
        "source": Path("checkpoints/30bus-feasibility-escape-a/latest.pkl"),
        "checkpoint": Path("checkpoints/30bus-feasibility-escape-a-v2/latest.pkl"),
        "log_folder": Path("logs/30bus_feasibility_first/escape_a_v2"),
    },
    "c": {
        "label": "C",
        "seed": 303,
        "alpha": 0.2,
        "rho": 4096.0,
        "target_factor": 1.0 / 64.0,
        "cooldown": 10,
        "float64": True,
        "source": Path("checkpoints/30bus-feasibility-escape-c/latest.pkl"),
        "checkpoint": Path("checkpoints/30bus-feasibility-escape-c-v2/latest.pkl"),
        "log_folder": Path("logs/30bus_feasibility_first/escape_c_v2"),
    },
}


def enable_float64_qhd() -> None:
    import jax
    import jax.numpy as jnp
    import qhdopt
    import torch
    from simulated_bifurcation.optimizer.symplectic_integrator import SymplecticIntegrator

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

    qhdopt.QHD = QHDFloat64


def best_residual_vector(state: dict) -> np.ndarray:
    best_iter = int(state["best_residual_iter"])
    generation = next(
        item for item in state["candidate_history"] if int(item["iter"]) == best_iter
    )
    chosen = next(
        (item for item in generation["selected"] if item.get("evaluation_choice")),
        generation["selected"][0],
    )
    return np.asarray(chosen["x"], dtype=float).reshape(-1).copy()


def centered_interval(original, center: float, factor: float) -> list[float]:
    original_lb, original_ub = map(float, original)
    width = original_ub - original_lb
    if width <= 0.0:
        return [original_lb, original_ub]
    if width <= 2.1e-6:
        return [original_lb, original_ub]
    target_width = min(width, width * float(factor))
    center = min(max(float(center), original_lb), original_ub)
    lb = center - 0.5 * target_width
    ub = center + 0.5 * target_width
    if lb < original_lb:
        ub += original_lb - lb
        lb = original_lb
    if ub > original_ub:
        lb -= ub - original_ub
        ub = original_ub
    return [max(original_lb, lb), min(original_ub, ub)]


def build_escape_bounds(model, center, target_factor: float) -> list[list[float]]:
    targeted_prefixes = ("P_G", "V_R", "V_I", "P_ij")
    bounds = []
    for variable, original, value in zip(
        model.variable_list, model.Var_bound_list, center
    ):
        factor = (
            target_factor
            if str(variable).startswith(targeted_prefixes)
            else 1.0 / 1024.0
        )
        bounds.append(centered_interval(original, value, factor))
    return bounds


def install_compact_logging(ns: dict, initial_best: float, interval: int = 25) -> None:
    original_writer = ns["PrintQHDACOPFResults"]
    append_step = ns["append_step_log"]
    best_seen = [float(initial_best)]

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
        residual_values = kwargs.get("h_x")
        residual = (
            float(np.linalg.norm(np.asarray(residual_values, dtype=float)))
            if residual_values is not None
            else float("inf")
        )
        is_new_best = residual < best_seen[0] - 1e-12
        if is_new_best:
            best_seen[0] = residual
        note = str(kwargs.get("note", ""))
        periodic = iteration is not None and int(iteration) % int(interval) == 0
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
            float(np.max(np.abs(np.asarray(residual_values, dtype=float))))
            if residual_values is not None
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


def install_feasibility_repair(ns: dict, repair_bounds) -> None:
    original_refine = ns["refine_acopf_solution"]
    compiled_constraints = [None]

    def escape_refine(model, x_coarse, x_center, rho, config):
        h_func = model.build_h_func()
        x0 = np.asarray(x_coarse, dtype=float).reshape(-1)
        before = float(np.linalg.norm(np.asarray(h_func(x0), dtype=float)))
        if before <= config.feasibility_first_threshold:
            objective_refined = np.asarray(
                original_refine(model, x0, x_center, rho, config), dtype=float
            ).reshape(-1)
            refined_residual = float(
                np.linalg.norm(np.asarray(h_func(objective_refined), dtype=float))
            )
            if refined_residual <= config.feasibility_first_threshold:
                return objective_refined
            print(
                "[refine:fallback] objective refinement crossed above the "
                f"threshold: {before:.9g}->{refined_residual:.9g}", flush=True
            )
            x0 = objective_refined
            before = refined_residual

        bounds = repair_bounds
        if compiled_constraints[0] is None:
            h_exprs = model.build_h_symbolic(ref_bus_id=None)
            compiled_constraints[0] = ns["_lambdify_constraints_and_jac"](
                h_exprs, model.variable_list
            )
        cons_fun, cons_jac = compiled_constraints[0]
        clip = ns["_clip_to_bounds"]
        x0 = clip(x0, bounds)
        center = clip(x_center, bounds)
        beta = float(config.feasibility_repair_prox)

        def fun(x):
            residual = cons_fun(x)
            delta = np.asarray(x, dtype=float) - center
            return 0.5 * float(residual @ residual) + 0.5 * beta * float(delta @ delta)

        def jac(x):
            residual = cons_fun(x)
            delta = np.asarray(x, dtype=float) - center
            return np.asarray(cons_jac(x).T @ residual + beta * delta, dtype=float)

        options = {"gtol": 1e-8, "eps": 1e-10}
        if config.tnc_maxfun is not None:
            options["maxfun"] = config.tnc_maxfun
        result = ns["minimize"](
            fun,
            x0,
            method="TNC",
            jac=jac,
            bounds=ns["_scipy_bounds"](bounds),
            options=options,
        )
        repaired = clip(result.x, bounds)
        after = float(np.linalg.norm(np.asarray(h_func(repaired), dtype=float)))
        print(
            "[refine:TNC_feasibility] "
            f"success={result.success}, status={result.status}, "
            f"||h||={before:.9g}->{after:.9g}, prox={beta:.3g}",
            flush=True,
        )
        return repaired

    runtime_globals = ns["run_linear_alm"].__globals__
    runtime_globals["refine_acopf_solution"] = escape_refine


def prepare_initial_escape_state(ns, model, source_path, log_folder, config, spec):
    state = ns["load_checkpoint"](source_path, n_bus=30, mode="coarse_beam")
    center = best_residual_vector(state)
    escape_bounds = build_escape_bounds(model, center, spec["target_factor"])
    next_iteration = int(state["next_iteration"])

    state["xk"] = center.copy()
    state["linearization_points"] = [center.copy()]
    state["previous_evaluation_x"] = center.copy()
    state["alpha"] = float(spec["alpha"])
    state["rho"] = float(spec["rho"])
    state["alpha_max_current"] = config.alpha_max
    state["plateau_count"] = 0
    state["worsen_count"] = 0
    state["stable_count"] = 0
    state["prev_norm_h"] = float(state["best_residual"])
    state["prev_lambda_inf"] = float(
        np.max(np.abs(np.asarray(state["lambda_vec"], dtype=float)))
    )
    state["early_stop_anchor_iter"] = next_iteration - 1
    state["qhd_var_bound_list"] = escape_bounds
    state["bounds_shrink_count"] = 0
    state["log_file"] = ns["initialize_qhd_acopf_log"](
        model,
        folder=str(log_folder),
        extra_header=(
            f"Escape strategy {spec['label']}: source={source_path}, "
            f"best_residual_iter={state['best_residual_iter']}, "
            f"target_factor={spec['target_factor']}, alpha={spec['alpha']}, "
            f"rho={spec['rho']}, compact_logging=True"
        ),
        option=config.option,
        qhd_solver=config.qhd_solver,
        auto_open_in_vscode=False,
    )
    return state, escape_bounds




def install_quiet_qhd(ns: dict) -> None:
    """Suppress qhdopt's unconditional full minimizer print while preserving errors."""
    import contextlib
    import io

    runtime_globals = ns["run_linear_alm"].__globals__
    qhd_base = runtime_globals["QHD"]

    class QuietQHD(qhd_base):
        def optimize(self, *args, **kwargs):
            with contextlib.redirect_stdout(io.StringIO()):
                return super().optimize(*args, **kwargs)

    runtime_globals["QHD"] = QuietQHD
def persist_initial_repair(ns, model, state, escape_bounds, config, spec) -> None:
    """Repair the saved best point and checkpoint it before requesting GPU work."""
    runtime_globals = ns["run_linear_alm"].__globals__
    repair = runtime_globals["refine_acopf_solution"]
    source_x = best_residual_vector(state)
    repaired = np.asarray(
        repair(model, source_x, source_x, float(state["rho"]), config), dtype=float
    ).reshape(-1)
    h_func = model.build_h_func()
    h_value = np.asarray(h_func(repaired), dtype=float).reshape(-1)
    residual = float(np.linalg.norm(h_value))
    objective_func = ns["build_scalar_evaluator"](
        model._build_objective_expr(), model.variable_list
    )
    objective = float(objective_func(repaired))
    _, feasible = model.check_constraints(repaired)
    iteration = int(state["next_iteration"])
    lambda_vec = np.asarray(state["lambda_vec"], dtype=float).copy()

    state["xk"] = repaired.copy()
    state["linearization_points"] = [repaired.copy()]
    state["previous_evaluation_x"] = repaired.copy()
    state["prev_norm_h"] = residual
    state["prev_lambda_inf"] = float(np.max(np.abs(lambda_vec)))
    state["best_residual"] = residual
    state["best_residual_iter"] = iteration
    state["early_stop_anchor_iter"] = iteration
    state["plateau_count"] = 0
    state["worsen_count"] = 0
    state["stable_count"] = 0
    state["bounds_shrink_count"] = 0

    refreshed_bounds = build_escape_bounds(
        model, repaired, float(spec["target_factor"])
    )
    escape_bounds[:] = [bound.copy() for bound in refreshed_bounds]
    state["qhd_var_bound_list"] = escape_bounds
    state["objective_history"].append(
        {"iter": iteration, "objective": objective}
    )
    state["candidate_history"].append(
        {
            "iter": iteration,
            "raw_solver_sample_count": 0,
            "pooled_candidate_count": 1,
            "local_candidate_counts": [1],
            "selected": [
                {
                    "x": repaired.copy(),
                    "coarse_x": source_x.copy(),
                    "lalm_energy": float("nan"),
                    "coarse_objective": float(objective_func(source_x)),
                    "objective": objective,
                    "refined": True,
                    "parent_index": 0,
                    "active": True,
                    "evaluation_choice": True,
                }
            ],
            "active_candidate_count": 1,
            "evaluation_rank": 0,
        }
    )
    state["metric_history"].append(
        {
            "iter": iteration,
            "max_abs_h": float(np.max(np.abs(h_value))),
            "l2_norm_h": residual,
            "objective": objective,
            "lalm_energy": float("nan"),
            "evaluation_energy_rank": 1,
            "selected_candidate_count": 1,
            "active_candidate_count": 1,
            "beam_refine_candidates": True,
            "beam_refine_keep": 1,
            "raw_solver_sample_count": 0,
            "pooled_candidate_count": 1,
            "local_candidate_counts": [1],
            "alpha": float(state["alpha"]),
            "rho": float(state["rho"]),
            "next_alpha": float(state["alpha"]),
            "next_rho": float(state["rho"]),
            "lambda_inf": float(np.max(np.abs(lambda_vec))),
            "residual_improved": True,
            "bound_shrink_applied": False,
            "bounds_shrink_count": 0,
            "cumulative_bound_factor": float(spec["target_factor"]),
        }
    )
    state["best_record"] = {
        "iter": iteration,
        "metric": residual,
        "x": repaired.copy(),
        "objective": objective,
        "h_x": h_value.copy(),
        "lambda_vec": lambda_vec.copy(),
        "feasible": bool(feasible),
        "rho": float(state["rho"]),
        "alpha": float(state["alpha"]),
    }
    state["next_iteration"] = iteration + 1
    runtime_globals["PrintQHDACOPFResults"](
        model,
        repaired,
        iteration=iteration,
        log_file=state["log_file"],
        folder=str(spec["log_folder"]),
        print_to_console=False,
        rho=float(state["rho"]),
        alpha=float(state["alpha"]),
        h_x=h_value,
        lambda_vec=lambda_vec,
        objective_value=objective,
        feasibility=bool(feasible),
        note="initial_feasibility_repair",
    )
    ns["append_step_log"](
        state["log_file"],
        f"initial_feasibility_repair iter={iteration}, "
        f"l2_norm_h={residual:.15g}, objective={objective:.15g}",
    )
    ns["save_checkpoint"](
        spec["checkpoint"], state, n_bus=30, mode="coarse_beam", config=config
    )
    print(
        f"[initial repair] iter={iteration} residual={residual:.15g} "
        f"objective={objective:.15g} checkpoint={spec['checkpoint']}",
        flush=True,
    )
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    spec = STRATEGIES[args.strategy]
    if spec["float64"]:
        enable_float64_qhd()

    ns = runpy.run_path(
        str(ROOT / "Sympy_OPF_LALM_mu_final_14bus.py"),
        run_name=f"opf30_escape_{args.strategy}",
    )
    config = ns["SolverConfig"]()
    config.n_bus = 30
    config.max_outer = 2000
    config.n_linearization_points = 1
    config.beam_refine_keep = 1
    config.beam_refine_limit = 1
    config.early_stop_patience = 50
    config.candidate_ranking_mode = "feasibility_first"
    config.feasibility_first_threshold = 1e-2
    config.feasibility_objective_weight = 0.0
    config.feasibility_repair_above_threshold = True
    config.feasibility_repair_prox = 1e-4
    config.rho = float(spec["rho"])
    config.alpha = float(spec["alpha"])
    config.rho_max = 4096.0
    config.rho_plateau_multiplier = 2.0
    config.plateau_window = 6
    config.adaptive_qhd_stages = False
    config.simbi_resolution = 25
    config.simbi_agents = 4096
    config.simbi_max_steps = 42000
    config.simbi_seed = int(spec["seed"])
    config.bound_shrink_factor = 0.8
    config.print_to_console = False
    config.compact_logging = True
    config.full_snapshot_interval = 25
    config.qhd_verbose = False
    config.show_plot = False
    config.log_folder = str(spec["log_folder"])
    config.max_runtime_seconds = 21.5 * 3600

    spec["log_folder"].mkdir(parents=True, exist_ok=True)
    model = ns["build_model"](30)
    ref_bus = ns["apply_reference_voltage_bounds"](model)
    output_checkpoint = spec["checkpoint"]

    if output_checkpoint.is_file():
        initializing = False
        state = ns["load_checkpoint"](
            output_checkpoint, n_bus=30, mode="coarse_beam"
        )
        escape_bounds = state["qhd_var_bound_list"]
        source_state = ns["load_checkpoint"](
            spec["source"], n_bus=30, mode="coarse_beam"
        )
        source_next = int(source_state["next_iteration"])
        resume_source = output_checkpoint
    else:
        initializing = True
        state, escape_bounds = prepare_initial_escape_state(
            ns, model, spec["source"], spec["log_folder"], config, spec
        )
        source_next = int(state["next_iteration"])
        resume_source = spec["source"]

    config.bound_shrink_start_iter = source_next + int(spec["cooldown"])
    install_compact_logging(
        ns, initial_best=float(state["best_residual"]), interval=config.full_snapshot_interval
    )
    install_quiet_qhd(ns)
    install_feasibility_repair(ns, escape_bounds)
    if initializing:
        persist_initial_repair(ns, model, state, escape_bounds, config, spec)
    if args.prepare_only:
        print("[prepare-only] checkpoint ready", flush=True)
        return 0

    controller = ns["StopController"]()
    controller.install()
    print(
        f"[escape] strategy={spec['label']} source={resume_source} "
        f"next_iteration={state['next_iteration']} best_iter={state['best_residual_iter']} "
        f"best_residual={state['best_residual']:.15g} target_factor={spec['target_factor']} "
        f"cooldown_until={config.bound_shrink_start_iter} alpha={state['alpha']} "
        f"rho={state['rho']} float64={spec['float64']} ref_bus={ref_bus}",
        flush=True,
    )
    result = ns["run_linear_alm"](
        model, config, output_checkpoint, state, controller
    )
    return ns["RESTART_EXIT_CODE"] if result.get("restart_required") else 0


if __name__ == "__main__":
    raise SystemExit(main())
