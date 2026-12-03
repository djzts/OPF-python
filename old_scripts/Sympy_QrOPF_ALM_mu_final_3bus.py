#!/usr/bin/env python
# coding: utf-8
# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: SolverConfig, load_matpower_json, build_model, validate_config, canonical_refine_method.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.

import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import Bounds, minimize

try:
    from qhdopt import QHD
except ImportError:
    QHD = None

from Sympy_QrOPF_ALM_class_notebook_mu_deps import (
    PrintQHDACOPFResults,
    SympyACOPFModel,
    initialize_qhd_acopf_log,
    solve_with_gurobi_from_sympy,
)
from Sympy_OPF_LALM_class import SympyACOPFModel as RectangularACOPFModel


@dataclass
class SolverConfig:
    n_bus: int = 3
    max_outer: int = 900
    tol: float = 1e-4
    option: int = 1  # 1: QHD, 2: Gurobi
    qhd_solver: str = "simbi"  # simbi / openjij / gurobi
    refine_method: str = "TNC_orig"  # none / TNC_lifted / ipopt_orig / TNC_orig / GurobiALM / GurobiOrig
    rho: float = 100.0
    alpha: float = 5.0
    mu_prox: float = 1 #2e-2
    alpha_mode: str = "adaptive"  # adaptive / fixed
    alpha_min: float = 1e-2
    alpha_max: float = 8.0
    rho_min: float = 5.0
    rho_max: float = 320.0
    plateau_window: int = 4
    worsen_window: int = 2
    stable_window: int = 4
    improve_tol: float = 0.02
    worsen_tol: float = 0.03
    qhd_refine: bool = True
    simbi_resolution: int = 14
    simbi_shots: int = 128
    simbi_agents: int = 4096
    simbi_max_steps: int = 42000
    simbi_seed: int | None = 42
    simbi_best_only: bool = False
    simbi_ballistic: bool = False
    simbi_heated: bool | None = None
    early_stop_patience: int = 300
    tnc_maxfun: int | None = None
    ipopt_max_iter: int = 350
    gurobi_time_limit: float | None = 60.0
    gurobi_threads: int = 0
    gurobi_log_to_console: bool = False
    return_best_solution: bool = True
    print_to_console: bool = True
    show_plot: bool = True
    log_folder: str = "QR_logs"
    pg_zero_warn_tol: float = 1e-8
    max_runtime_seconds: float | None = 23 * 60 * 60


REFINE_METHODS = {"none", "TNC_lifted", "ipopt_orig", "TNC_orig", "GurobiALM", "GurobiOrig"}
REFINE_METHOD_ALIASES = {method.lower(): method for method in REFINE_METHODS}


def load_matpower_json(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    sbase = float(data["Sbase"])
    buses = {int(k.replace("k", "")): v for k, v in data["buses"].items()}
    lines = {int(k.replace("k", "")): v for k, v in data["lines"].items()}
    gens = {int(k.replace("k", "")): v for k, v in data["gens"].items()}
    return sbase, buses, lines, gens


def build_model(n_bus: int) -> SympyACOPFModel:
    if n_bus == 2:
        sbase = 10.0
        buses = {
            1: [1, 0, 1.00, 0.0, 0.0, 0.0, 0.0, 0.0],
            2: [2, 1, 1.01, 0.0, 0.0, 0.0, 0.3, 0.1],
        }
        lines = {
            1: [1, 2, 0.0452, 0.1852, 0.0204, 1.0, 30.0 / sbase],
        }
        gens = {
            1: [1, 0.0 / sbase, 20.0 / sbase, -20.0 / sbase, 100.0 / sbase, 0.00375, 2.0, 0.0],
        }
        return SympyACOPFModel(Sbase=sbase, buses=buses, lines=lines, gens=gens)

    if n_bus == 3:
        return SympyACOPFModel()

    pretty_file = Path(f"case_data/case{n_bus}_custom_pretty.json")
    compact_file = Path(f"case_data/case{n_bus}_custom.json")
    json_file = pretty_file if pretty_file.exists() else compact_file
    sbase, buses, lines, gens = load_matpower_json(str(json_file))
    return SympyACOPFModel(Sbase=sbase, buses=buses, lines=lines, gens=gens)


def validate_config(config: SolverConfig) -> None:
    if config.alpha_mode not in {"adaptive", "fixed"}:
        raise ValueError("alpha_mode must be 'adaptive' or 'fixed'.")
    if config.alpha <= 0:
        raise ValueError("alpha must be positive.")
    if config.rho <= 0:
        raise ValueError("rho must be positive.")
    if config.option not in {1, 2}:
        raise ValueError("option must be 1 (QHD) or 2 (Gurobi).")
    if config.option == 1 and QHD is None:
        raise ImportError("qhdopt is required when option=1.")
    if config.qhd_solver not in {"simbi", "openjij", "gurobi"}:
        raise ValueError("qhd_solver must be 'simbi', 'openjij', or 'gurobi'.")
    canonical_refine_method(config.refine_method)
    if config.max_outer <= 0:
        raise ValueError("max_outer must be positive.")
    if config.mu_prox < 0:
        raise ValueError("mu_prox must be nonnegative.")
    if config.simbi_resolution <= 0:
        raise ValueError("simbi_resolution must be positive.")
    if config.simbi_shots <= 0:
        raise ValueError("simbi_shots must be positive.")
    if config.ipopt_max_iter <= 0:
        raise ValueError("ipopt_max_iter must be positive.")
    if config.tnc_maxfun is not None and config.tnc_maxfun <= 0:
        raise ValueError("tnc_maxfun must be positive or None.")
    if config.max_runtime_seconds is not None and config.max_runtime_seconds <= 0:
        raise ValueError("max_runtime_seconds must be positive or None.")


def canonical_refine_method(method: str) -> str:
    key = str(method).lower()
    if key not in REFINE_METHOD_ALIASES:
        allowed = ", ".join(sorted(REFINE_METHODS))
        raise ValueError(f"refine_method must be one of: {allowed}.")
    return REFINE_METHOD_ALIASES[key]


def validate_bounds(variable_list, var_bound_list) -> None:
    if len(variable_list) != len(var_bound_list):
        raise ValueError(
            f"Bounds length mismatch: {len(variable_list)} variables, "
            f"{len(var_bound_list)} bounds."
        )

    bad_bounds = []
    for i, (var, bnd) in enumerate(zip(variable_list, var_bound_list)):
        lb, ub = float(bnd[0]), float(bnd[1])
        if ub < lb:
            bad_bounds.append((i, str(var), lb, ub))

    if bad_bounds:
        for item in bad_bounds:
            print("Invalid bound:", item)
        raise ValueError("var_bound_list contains invalid bounds (ub < lb).")


def solve_subproblem_qhd(
    lagrangian,
    variable_list,
    var_bound_list,
    model: SympyACOPFModel,
    x_center,
    rho: float,
    config: SolverConfig,
):
    if QHD is None:
        raise ImportError("qhdopt is required for QHD subproblem solving.")

    qhd_model = QHD.SymPy(lagrangian, variable_list, var_bound_list)
    qhd_post_processing_method = "TNC"

    if config.qhd_solver == "simbi":
        qhd_model.simbi_setup(
            resolution=config.simbi_resolution,
            shots=config.simbi_shots,
            agents=config.simbi_agents,
            max_steps=config.simbi_max_steps,
            embedding_scheme="unary",
            post_processing_method=qhd_post_processing_method,
            best_only=config.simbi_best_only,
            seed=config.simbi_seed,
            ballistic=config.simbi_ballistic,
            heated=config.simbi_heated,
            verbose=True,
        )
    elif config.qhd_solver == "openjij":
        qhd_model.openjij_setup(
            resolution=6,
            shots=2048,
            sampler_name="SQASampler",
            post_processing_method=qhd_post_processing_method,
            seed=42,
            debug=False,
            sampler_init_kwargs={},
            sample_kwargs={
                "beta": 5.0,
                "gamma": 1.0,
                "trotter": 8,
                "num_sweeps": 10000,
                "reinitialize_state": True,
            },
        )
    elif config.qhd_solver == "gurobi":
        qhd_model.gurobi_setup(
            resolution=4,
            shots=20,
            embedding_scheme="unary",
            solver_mode="ising",
            time_limit=30,
            threads=0,
            log_to_console=False,
            post_processing_method=qhd_post_processing_method,
        )
    else:
        raise ValueError(f"Unsupported qhd_solver={config.qhd_solver!r}.")

    raw_response = qhd_model.qhd_base.optimize(verbose=0)
    if raw_response is None or raw_response.minimizer is None:
        raise RuntimeError("QHD backend did not return a coarse minimizer.")

    x_unit = np.asarray(raw_response.minimizer, dtype=float).reshape(-1)
    x_coarse = np.asarray(qhd_model.affine_transformation(x_unit), dtype=float).reshape(-1)
    if x_coarse.size != len(variable_list):
        raise ValueError(
            f"QHD coarse minimizer length mismatch: expected {len(variable_list)}, "
            f"got {x_coarse.size}"
        )

    x_coarse = _clip_to_bounds(x_coarse, var_bound_list)
    print(
        f"[QHD] coarse minimizer returned from backend: len={x_coarse.size}, "
        f"unit_min={np.min(x_unit):.6g}, unit_max={np.max(x_unit):.6g}",
        flush=True,
    )
    return x_coarse


def solve_subproblem_gurobi(lagrangian, variable_list, var_bound_list):
    return solve_with_gurobi_from_sympy(
        L_sym=lagrangian,
        variable_list=variable_list,
        Var_bound_list=var_bound_list,
        verbose=False,
    )


def build_rectangular_model_from_qropf(model: SympyACOPFModel) -> RectangularACOPFModel:
    rect_model = RectangularACOPFModel(
        Sbase=model.Sbase,
        buses=model.buses,
        lines=model.lines,
        gens=model.gens,
    )
    ref_idx = rect_model.bus_index[rect_model.bus_ids[0]]
    rect_model.Var_bound_list[rect_model.variable_list.index(rect_model.V_R[ref_idx])] = [0.99999, 1.0]
    rect_model.Var_bound_list[rect_model.variable_list.index(rect_model.V_I[ref_idx])] = [0.0, 0.0]
    rect_model.Var_bound_list[rect_model.variable_list.index(rect_model.V_sq[ref_idx])] = [0.99999 ** 2, 1.0]
    return rect_model


def sync_rectangular_lambdas(qr_model: SympyACOPFModel, rect_model: RectangularACOPFModel) -> None:
    rect_model.reset_lambdas(qr_model.build_rectangular_lambda_vec())


def _build_model_objective_expr(model):
    if hasattr(model, "build_objective_expr"):
        obj = model.build_objective_expr()
    else:
        obj = model._build_objective_expr()
    model.objective = obj
    return obj


def _clip_to_bounds(x, var_bound_list):
    x = np.asarray(x, dtype=float).reshape(-1)
    lb = np.asarray([b[0] for b in var_bound_list], dtype=float)
    ub = np.asarray([b[1] for b in var_bound_list], dtype=float)
    return np.minimum(np.maximum(x, lb), ub)


def qropf_flow_residual_summary(model: SympyACOPFModel, h_val):
    h_val = np.asarray(h_val, dtype=float).reshape(-1)
    block_slices = model._get_constraint_block_slices()

    summary = {}
    for name in ("P_flow", "Q_flow", "Ssq"):
        start, end, _ = block_slices[name]
        summary[name] = float(np.max(np.abs(h_val[start:end]))) if end > start else 0.0
    summary["PQ_flow"] = max(summary["P_flow"], summary["Q_flow"])
    return summary


def qropf_rank_residual_summary(model: SympyACOPFModel, x_vec):
    vals = model._unpack_x(x_vec)
    wdiag = (
        np.asarray(vals["Wii_RR"], dtype=float)
        * np.asarray(vals["Wii_II"], dtype=float)
        - np.asarray(vals["Wii_RI"], dtype=float) ** 2
    )
    vsq = (
        np.asarray(vals["V_sq"], dtype=float)
        - np.asarray(vals["Wii_RR"], dtype=float)
        - np.asarray(vals["Wii_II"], dtype=float)
    )

    wcross = []
    for p, (i, j) in enumerate(model.cross_pairs):
        wij_real = vals["Wij_RR"][p] + vals["Wij_II"][p]
        wij_imag = vals["Wij_RI"][p] - vals["Wij_IR"][p]
        wcross.append(wij_real ** 2 + wij_imag ** 2 - vals["V_sq"][i] * vals["V_sq"][j])
    wcross = np.asarray(wcross, dtype=float)

    return {
        "Wdiag": float(np.max(np.abs(wdiag))) if wdiag.size else 0.0,
        "Vsq": float(np.max(np.abs(vsq))) if vsq.size else 0.0,
        "Wcross": float(np.max(np.abs(wcross))) if wcross.size else 0.0,
    }


def append_exception_to_log(log_file: str, context: str) -> None:
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("=" * 120 + "\n")
        f.write(f"Exception during {context}\n")
        f.write(traceback.format_exc())
        f.write("\n")


def append_status_to_log(log_file: str, message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def _scipy_bounds(var_bound_list):
    lb = np.asarray([b[0] for b in var_bound_list], dtype=float)
    ub = np.asarray([b[1] for b in var_bound_list], dtype=float)
    return Bounds(lb, ub)


def _lambdify_scalar_and_grad(expr, variable_list):
    expr = sp.expand(expr)
    grad_expr = [sp.diff(expr, var) for var in variable_list]
    f_raw = sp.lambdify(variable_list, expr, modules="numpy")
    g_raw = sp.lambdify(variable_list, grad_expr, modules="numpy")

    def fun(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return float(f_raw(*x))

    def jac(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return np.asarray(g_raw(*x), dtype=float).reshape(-1)

    return fun, jac


def _lambdify_constraints_and_jac(h_exprs, variable_list):
    h_vec = sp.Matrix(h_exprs)
    jac_expr = h_vec.jacobian(variable_list)
    h_raw = sp.lambdify(variable_list, h_exprs, modules="numpy")
    jac_raw = sp.lambdify(variable_list, jac_expr, modules="numpy")

    def cons(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return np.asarray(h_raw(*x), dtype=float).reshape(-1)

    def jac(x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return np.asarray(jac_raw(*x), dtype=float)

    return cons, jac


def build_full_acopf_alm_expr(model: RectangularACOPFModel, rho: float, x_center=None, mu_prox: float = 0.0):
    variable_list = model.variable_list
    obj = _build_model_objective_expr(model)
    h_exprs = model.build_h_symbolic(ref_bus_id=None)
    lam = np.asarray(model.lambda_vec, dtype=float).reshape(-1)

    if lam.size != len(h_exprs):
        raise ValueError(f"lambda size {lam.size} != number of ACOPF constraints {len(h_exprs)}")

    alm_expr = obj
    for lam_i, h_i in zip(lam, h_exprs):
        if lam_i != 0.0:
            alm_expr += sp.Float(lam_i) * h_i
        alm_expr += sp.Float(rho) * sp.Rational(1, 2) * h_i**2

    if mu_prox > 0.0 and x_center is not None:
        x0 = np.asarray(x_center, dtype=float).reshape(-1)
        if x0.size != len(variable_list):
            raise ValueError(f"x_center length mismatch: expected {len(variable_list)}, got {x0.size}")
        for var, val in zip(variable_list, x0):
            alm_expr += sp.Float(mu_prox) * sp.Rational(1, 2) * (var - sp.Float(val)) ** 2

    return sp.expand(alm_expr)


def solve_refine_tnc_orig(model: RectangularACOPFModel, x0, x_center, rho: float, config: SolverConfig):
    alm_expr = build_full_acopf_alm_expr(
        model,
        rho=rho,
        x_center=x_center,
        mu_prox=config.mu_prox,
    )
    fun, jac = _lambdify_scalar_and_grad(alm_expr, model.variable_list)
    x0 = _clip_to_bounds(x0, model.Var_bound_list)
    options = {"gtol": 1e-6, "eps": 1e-9}
    if config.tnc_maxfun is not None:
        options["maxfun"] = config.tnc_maxfun

    result = minimize(
        fun,
        x0,
        method="TNC",
        jac=jac,
        bounds=_scipy_bounds(model.Var_bound_list),
        options=options,
    )
    print(f"[refine:TNC_orig] success={result.success}, status={result.status}, fun={float(result.fun):.9g}")
    if not result.success:
        print(f"[refine:TNC_orig] message={result.message}")
    return _clip_to_bounds(result.x, model.Var_bound_list)


def solve_refine_tnc_lifted(model: SympyACOPFModel, x0, x_center, rho: float, config: SolverConfig):
    variable_list = model.variable_list
    var_bound_list = model.Var_bound_list
    obj = _build_model_objective_expr(model)
    h_exprs = model.build_h_symbolic(ref_bus_id=None)
    lam = np.asarray(model.lambda_vec, dtype=float).reshape(-1)

    if lam.size != len(h_exprs):
        raise ValueError(f"lambda size {lam.size} != number of QrOPF constraints {len(h_exprs)}")

    alm_expr = obj
    for lam_i, h_i in zip(lam, h_exprs):
        if lam_i != 0.0:
            alm_expr += sp.Float(lam_i) * h_i
        alm_expr += sp.Float(rho) * sp.Rational(1, 2) * h_i**2

    if config.mu_prox > 0.0 and x_center is not None:
        x_center = np.asarray(x_center, dtype=float).reshape(-1)
        if x_center.size != len(variable_list):
            raise ValueError(f"x_center length mismatch: expected {len(variable_list)}, got {x_center.size}")
        for var, val in zip(variable_list, x_center):
            alm_expr += sp.Float(config.mu_prox) * sp.Rational(1, 2) * (var - sp.Float(val)) ** 2

    fun, jac = _lambdify_scalar_and_grad(alm_expr, variable_list)
    x0 = _clip_to_bounds(x0, var_bound_list)
    options = {"gtol": 1e-6, "eps": 1e-9}
    if config.tnc_maxfun is not None:
        options["maxfun"] = config.tnc_maxfun

    result = minimize(
        fun,
        x0,
        method="TNC",
        jac=jac,
        bounds=_scipy_bounds(var_bound_list),
        options=options,
    )
    print(f"[refine:TNC_lifted] full QR lifted ALM success={result.success}, status={result.status}, fun={float(result.fun):.9g}")
    if not result.success:
        print(f"[refine:TNC_lifted] message={result.message}")
    return _clip_to_bounds(result.x, var_bound_list)


def solve_refine_ipopt_orig(model: RectangularACOPFModel, x0, config: SolverConfig):
    try:
        import cyipopt
    except ImportError as exc:
        raise RuntimeError("refine_method='ipopt_orig' requires cyipopt in the active Python environment.") from exc

    obj_expr = _build_model_objective_expr(model)
    h_exprs = model.build_h_symbolic(ref_bus_id=None)
    fun, jac = _lambdify_scalar_and_grad(obj_expr, model.variable_list)
    cons_fun, cons_jac = _lambdify_constraints_and_jac(h_exprs, model.variable_list)
    x0 = _clip_to_bounds(x0, model.Var_bound_list)

    result = cyipopt.minimize_ipopt(
        fun,
        x0,
        jac=jac,
        bounds=_scipy_bounds(model.Var_bound_list),
        constraints={"type": "eq", "fun": cons_fun, "jac": cons_jac},
        options={
            "tol": config.tol,
            "max_iter": config.ipopt_max_iter,
            "hessian_approximation": "limited-memory",
        },
    )
    success = bool(getattr(result, "success", False))
    status = getattr(result, "status", None)
    fun_val = getattr(result, "fun", np.nan)
    print(f"[refine:ipopt_orig] success={success}, status={status}, objective={float(fun_val):.9g}")
    if not success:
        print(f"[refine:ipopt_orig] message={getattr(result, 'message', '')}")
    return _clip_to_bounds(result.x, model.Var_bound_list)


def _sympy_poly_to_gurobi_expr(expr, variable_list, gurobi_vars, max_degree=2):
    expanded = sp.expand(expr)
    poly = sp.Poly(expanded, variable_list)
    gurobi_expr = 0.0

    for monom, coeff in poly.terms():
        degree = sum(monom)
        if degree > max_degree:
            raise ValueError(
                f"Gurobi expression builder supports degree <= {max_degree}, "
                f"but found degree {degree} term {monom}."
            )

        term = float(coeff)
        for idx, power in enumerate(monom):
            for _ in range(power):
                term = term * gurobi_vars[idx]
        gurobi_expr += term

    return gurobi_expr


def _setup_gurobi_model(name: str, config: SolverConfig):
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError(f"refine_method='{name}' requires gurobipy in the active Python environment.") from exc

    model_g = gp.Model(name)
    model_g.Params.OutputFlag = 1 if config.gurobi_log_to_console else 0
    model_g.Params.NonConvex = 2
    if config.gurobi_time_limit is not None:
        model_g.Params.TimeLimit = float(config.gurobi_time_limit)
    if config.gurobi_threads is not None:
        model_g.Params.Threads = int(config.gurobi_threads)
    return gp, GRB, model_g


def _add_gurobi_decision_vars(model_g, variable_list, var_bound_list, prefix="x", start_values=None):
    if start_values is not None:
        start_values = _clip_to_bounds(start_values, var_bound_list)
    variables = []
    for idx, (sym, bounds) in enumerate(zip(variable_list, var_bound_list)):
        lb, ub = float(bounds[0]), float(bounds[1])
        var = model_g.addVar(lb=lb, ub=ub, name=f"{prefix}_{idx}_{sym}")
        if start_values is not None:
            var.Start = float(start_values[idx])
        variables.append(var)
    model_g.update()
    return variables


def solve_refine_gurobi_orig(model: RectangularACOPFModel, x0, config: SolverConfig):
    _, _, model_g = _setup_gurobi_model("GurobiOrig_rectangular_ACOPF_QCQP", config)
    x_vars = _add_gurobi_decision_vars(
        model_g,
        model.variable_list,
        model.Var_bound_list,
        start_values=x0,
    )

    obj_expr = _build_model_objective_expr(model)
    model_g.setObjective(
        _sympy_poly_to_gurobi_expr(obj_expr, model.variable_list, x_vars, max_degree=2)
    )

    for idx, h_expr in enumerate(model.build_h_symbolic(ref_bus_id=None)):
        h_gurobi = _sympy_poly_to_gurobi_expr(h_expr, model.variable_list, x_vars, max_degree=2)
        model_g.addConstr(h_gurobi == 0.0, name=f"qropf_h_{idx}")

    model_g.optimize()
    if model_g.SolCount < 1:
        raise RuntimeError(f"GurobiOrig did not return a solution, status={model_g.Status}")

    print(f"[refine:GurobiOrig] status={model_g.Status}, objective={float(model_g.ObjVal):.9g}")
    return np.asarray([var.X for var in x_vars], dtype=float)


def solve_refine_gurobi_alm(model: RectangularACOPFModel, x0, x_center, rho: float, config: SolverConfig):
    _, GRB, model_g = _setup_gurobi_model("GurobiALM_full_rectangular_ACOPF_ALM", config)
    x0 = _clip_to_bounds(x0, model.Var_bound_list)
    x_vars = _add_gurobi_decision_vars(
        model_g,
        model.variable_list,
        model.Var_bound_list,
        start_values=x0,
    )

    obj_expr = _build_model_objective_expr(model)
    gurobi_obj = _sympy_poly_to_gurobi_expr(obj_expr, model.variable_list, x_vars, max_degree=2)

    h_exprs = model.build_h_symbolic(ref_bus_id=None)
    lam = np.asarray(model.lambda_vec, dtype=float).reshape(-1)
    if lam.size != len(h_exprs):
        raise ValueError(f"lambda size {lam.size} != number of QrOPF constraints {len(h_exprs)}")

    h_func_start = np.asarray(model.build_h_func(ref_bus_id=None)(x0), dtype=float).reshape(-1)
    for idx, (lam_i, h_expr) in enumerate(zip(lam, h_exprs)):
        h_var = model_g.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"h_{idx}")
        h_var.Start = float(h_func_start[idx])
        h_gurobi = _sympy_poly_to_gurobi_expr(h_expr, model.variable_list, x_vars, max_degree=2)
        model_g.addConstr(h_var == h_gurobi, name=f"define_h_{idx}")
        if lam_i != 0.0:
            gurobi_obj += float(lam_i) * h_var
        gurobi_obj += 0.5 * float(rho) * h_var * h_var

    if config.mu_prox > 0.0 and x_center is not None:
        x0_center = np.asarray(x_center, dtype=float).reshape(-1)
        if x0_center.size != len(x_vars):
            raise ValueError(f"x_center length mismatch: expected {len(x_vars)}, got {x0_center.size}")
        for var, center_val in zip(x_vars, x0_center):
            gurobi_obj += 0.5 * float(config.mu_prox) * (var - float(center_val)) * (var - float(center_val))

    model_g.setObjective(gurobi_obj)
    model_g.optimize()
    if model_g.SolCount < 1:
        raise RuntimeError(f"GurobiALM did not return a solution, status={model_g.Status}")

    print(f"[refine:GurobiALM] status={model_g.Status}, ALM objective={float(model_g.ObjVal):.9g}")
    return np.asarray([var.X for var in x_vars], dtype=float)


def refine_acopf_solution(
    qr_model: SympyACOPFModel,
    rect_model: RectangularACOPFModel,
    x_coarse,
    x_center,
    rho: float,
    config: SolverConfig,
    allow_refine: bool = True,
):
    method = canonical_refine_method(config.refine_method)
    x_coarse = _clip_to_bounds(x_coarse, qr_model.Var_bound_list)

    if method == "none" or not allow_refine:
        return x_coarse

    if method == "TNC_lifted":
        return solve_refine_tnc_lifted(qr_model, x_coarse, x_center=x_center, rho=rho, config=config)

    sync_rectangular_lambdas(qr_model, rect_model)
    x0_rect = qr_model.build_rectangular_x_from_lifted(x_coarse)
    x_center_rect = qr_model.build_rectangular_x_from_lifted(x_center)

    if method == "TNC_orig":
        x_rect = solve_refine_tnc_orig(rect_model, x0_rect, x_center=x_center_rect, rho=rho, config=config)
    elif method == "ipopt_orig":
        x_rect = solve_refine_ipopt_orig(rect_model, x0_rect, config=config)
    elif method == "GurobiALM":
        x_rect = solve_refine_gurobi_alm(rect_model, x0_rect, x_center=x_center_rect, rho=rho, config=config)
    elif method == "GurobiOrig":
        x_rect = solve_refine_gurobi_orig(rect_model, x0_rect, config=config)
    else:
        raise ValueError(f"Unsupported refine_method={method!r}.")

    print(f"[refine:{method}] rectangular V_R/V_I solution lifted back to QrOPF W variables.")
    return qr_model.build_lifted_x_from_rectangular(x_rect)


def adapt_alpha_rho(
    norm_h: float,
    lambda_inf: float,
    prev_norm_h: float | None,
    prev_lambda_inf: float | None,
    alpha: float,
    rho: float,
    stable_count: int,
    plateau_count: int,
    worsen_count: int,
    config: SolverConfig,
):
    if config.alpha_mode != "adaptive":
        return alpha, rho, stable_count, plateau_count, worsen_count

    if prev_norm_h is not None:
        ratio = norm_h / max(prev_norm_h, 1e-12)

        if ratio <= 1.0 - config.improve_tol:
            stable_count += 1
            plateau_count = 0
            worsen_count = 0
            if stable_count >= config.stable_window:
                alpha = min(alpha * 1.03, config.alpha_max)
                stable_count = 0
                print(f"[adaptive] Stable improvement detected, alpha -> {alpha:.6e}")

        elif ratio >= 1.0 + config.worsen_tol:
            worsen_count += 1
            plateau_count = 0
            stable_count = 0
            alpha = max(alpha * 0.8, config.alpha_min)
            print(f"[adaptive] Residual worsened, alpha -> {alpha:.6e}")
            if worsen_count >= config.worsen_window:
                rho = min(rho * 1.15, config.rho_max)
                worsen_count = 0
                print(f"[adaptive] Repeated worsening, rho -> {rho:.6e}")

        else:
            plateau_count += 1
            stable_count = 0
            worsen_count = 0
            if plateau_count >= config.plateau_window:
                rho = min(rho * 2.0, config.rho_max)
                alpha = max(alpha * 0.9, config.alpha_min)
                plateau_count = 0
                print(f"[adaptive] Plateau detected, rho -> {rho:.6e}, alpha -> {alpha:.6e}")

    if prev_lambda_inf is not None and prev_lambda_inf > 1e-10 and lambda_inf > 1.4 * prev_lambda_inf:
        alpha = max(alpha * 0.85, config.alpha_min)
        stable_count = 0
        worsen_count = 0
        print(f"[adaptive] Lambda growth too fast, alpha -> {alpha:.6e}")

    rho = min(max(rho, config.rho_min), config.rho_max)
    alpha = min(max(alpha, config.alpha_min), config.alpha_max)
    return alpha, rho, stable_count, plateau_count, worsen_count


def save_objective_plot(
    objective_history, log_file: str, log_folder: str, show: bool = True
) -> None:
    Path(log_folder).mkdir(parents=True, exist_ok=True)
    valid_history = [item for item in objective_history if np.isfinite(item["objective"])]
    if not valid_history:
        print("Objective history plot skipped: no valid objective values recorded.")
        return

    history_path = Path(log_folder) / f"{Path(log_file).stem}-Obj.csv"
    with open(history_path, "w", encoding="utf-8") as f:
        f.write("iteration,objective\n")
        for item in valid_history:
            f.write(f"{item['iter']},{item['objective']:.16g}\n")
    print("Objective history CSV:", history_path)
    if show:
        print("[plot] PNG plotting is disabled in this environment; use the CSV history instead.")


def evaluate_objective(model: SympyACOPFModel, x_vec) -> float:
    subs_dict = {var: val for var, val in zip(model.variable_list, x_vec)}
    return float(sp.N(model.objective.subs(subs_dict)))


def run_linear_alm(model: SympyACOPFModel, config: SolverConfig):
    # HANDOVER-CORE: The outer loop manages candidates, multipliers, windows, and stopping. Resume all these states, not only the last primal vector.
    validate_config(config)

    h_func = model.build_h_func()
    model.reset_lambdas(0.0)
    rect_model = build_rectangular_model_from_qropf(model)
    xk = model.build_initial_x0()

    alpha = config.alpha
    rho = config.rho
    log_file = initialize_qhd_acopf_log(
        model,
        folder=config.log_folder,
        option=config.option,
        qhd_solver=config.qhd_solver,
    )

    print("Log file:", log_file)
    print(f"Alpha mode: {config.alpha_mode}")
    print(f"Refine method: {canonical_refine_method(config.refine_method)}")
    if config.alpha_mode == "fixed":
        print(f"Fixed alpha={alpha:.6e}, rho={rho:.6e}, mu_prox={config.mu_prox:.6e}")
    else:
        print(
            "Adaptive alpha/rho start: "
            f"alpha={alpha:.6e}, rho={rho:.6e}, mu_prox={config.mu_prox:.6e}"
        )

    print("\n===== Start Linear ALM Loop =====\n")
    start_time = time.monotonic()
    runtime_timeout = False
    objective_history = []
    metric_history = []
    plateau_count = 0
    worsen_count = 0
    stable_count = 0
    prev_norm_h = None
    prev_lambda_inf = None
    best_record = {
        "iter": None,
        "metric": float("inf"),
        "max_abs_h": float("inf"),
        "x": None,
        "objective": None,
        "h_x": None,
        "lambda_vec": None,
        "feasible": False,
        "rho": None,
        "alpha": None,
    }

    for k in range(config.max_outer):
        elapsed_seconds = time.monotonic() - start_time
        if (
            config.max_runtime_seconds is not None
            and elapsed_seconds >= config.max_runtime_seconds
        ):
            runtime_timeout = True
            print(
                "\nRuntime limit reached before starting the next iteration: "
                f"{elapsed_seconds / 3600:.2f} hours elapsed. "
                "Stopping loop and plotting current history."
            )
            break

        if config.alpha_mode == "fixed":
            alpha = config.alpha
            rho = config.rho

        alpha_used = alpha
        rho_used = rho
        print(f"\n--- Outer Iteration {k} ---")
        print(f"alpha = {alpha_used:.6e}, rho = {rho_used:.6e}")

        lagrangian, variable_list, var_bound_list = model.build_linear_ALM_Lagrangian_syms(
            x_center=xk,
            rho=rho_used,
            ref_bus_id=None,
            mu_prox=config.mu_prox,
        )
        validate_bounds(variable_list, var_bound_list)

        x_coarse = None
        coarse_h_val = None
        coarse_max_abs_h = None
        coarse_norm_h = None
        coarse_objective_value = None
        coarse_check_flag = None
        allow_refine = True
        x_refine_start = None

        if config.option == 1:
            append_status_to_log(log_file, f"iteration {k}: starting QHD subproblem")
            x_coarse = solve_subproblem_qhd(
                lagrangian,
                variable_list,
                var_bound_list,
                model=model,
                x_center=xk,
                rho=rho_used,
                config=config,
            )
            print(
                f"[coarse:QHD] raw minimizer received: len={len(x_coarse)}, "
                f"expected={len(model.variable_list)}",
                flush=True,
            )
            append_status_to_log(log_file, f"iteration {k}: QHD coarse minimizer returned")
            allow_refine = bool(config.qhd_refine)
            try:
                print("[coarse:QHD] evaluating raw lifted constraints", flush=True)
                raw_qhd_h_val = h_func(x_coarse)
                raw_flow_summary = qropf_flow_residual_summary(model, raw_qhd_h_val)
                raw_rank_summary = qropf_rank_residual_summary(model, x_coarse)
                print("[coarse:QHD] projecting P/Q/S branch variables from lifted W", flush=True)
                x_coarse = model.project_branch_flows_from_lifted(x_coarse)
                projected_qhd_h_val = h_func(x_coarse)
                projected_flow_summary = qropf_flow_residual_summary(model, projected_qhd_h_val)
                projected_rank_summary = qropf_rank_residual_summary(model, x_coarse)
                print("[coarse:QHD] building rank-1 lifted start for TNC_orig", flush=True)
                x_refine_start = model.project_rank1_lifted_from_lifted(x_coarse)
                rank1_h_val = h_func(x_refine_start)
                rank1_flow_summary = qropf_flow_residual_summary(model, rank1_h_val)
                rank1_rank_summary = qropf_rank_residual_summary(model, x_refine_start)
                print(
                    "[coarse:QHD W-flow projection] "
                    f"max |P/Q flow def| {raw_flow_summary['PQ_flow']:.3e} -> "
                    f"{projected_flow_summary['PQ_flow']:.3e}; "
                    f"max |Ssq def| {raw_flow_summary['Ssq']:.3e} -> "
                    f"{projected_flow_summary['Ssq']:.3e}",
                    flush=True,
                )
                print(
                    "[coarse:QHD rank1 projection for refine] "
                    f"max |Wdiag| {raw_rank_summary['Wdiag']:.3e} -> "
                    f"{rank1_rank_summary['Wdiag']:.3e}; "
                    f"max |Vsq| {projected_rank_summary['Vsq']:.3e} -> "
                    f"{rank1_rank_summary['Vsq']:.3e}; "
                    f"max |P/Q flow def| {rank1_flow_summary['PQ_flow']:.3e}",
                    flush=True,
                )
            except Exception:
                append_exception_to_log(log_file, f"QHD coarse projection at iteration {k}")
                raise
        else:
            append_status_to_log(log_file, f"iteration {k}: starting Gurobi subproblem")
            x_coarse = solve_subproblem_gurobi(lagrangian, variable_list, var_bound_list)
            x_refine_start = x_coarse
            append_status_to_log(log_file, f"iteration {k}: Gurobi coarse minimizer returned")

        coarse_h_val = h_func(x_coarse)
        coarse_max_abs_h = float(np.max(np.abs(coarse_h_val)))
        coarse_norm_h = float(np.linalg.norm(coarse_h_val))
        coarse_objective_value = evaluate_objective(model, x_coarse)
        _, coarse_check_flag = model.check_constraints(x_coarse)
        print(f"[coarse:ALM] max |h(x)| = {coarse_max_abs_h:.6e}", flush=True)
        print(f"[coarse:ALM] ||h(x)|| = {coarse_norm_h:.6e}", flush=True)
        print(f"[coarse:ALM] objective = {coarse_objective_value:.9g}", flush=True)

        log_file = PrintQHDACOPFResults(
            model,
            x_coarse,
            log_file=log_file,
            iteration=k,
            folder=config.log_folder,
            print_to_console=config.print_to_console and config.option == 1,
            console_format="qr",
            rho=rho_used,
            alpha=alpha_used,
            h_x=coarse_h_val,
            lambda_vec=None,
            objective_value=coarse_objective_value,
            feasibility=coarse_check_flag,
            note="coarse_solution_before_refine",
        )
        append_status_to_log(
            log_file,
            f"iteration {k}: coarse solution logged; starting refine {canonical_refine_method(config.refine_method)}",
        )

        try:
            x_new = refine_acopf_solution(
                model,
                rect_model,
                x_refine_start,
                x_center=xk,
                rho=rho_used,
                config=config,
                allow_refine=allow_refine,
            )
        except Exception:
            append_exception_to_log(log_file, f"refine at iteration {k}")
            raise
        append_status_to_log(log_file, f"iteration {k}: refine completed")

        h_val = h_func(x_new)
        vals_new = model._unpack_x(x_new)
        pg_values = np.asarray(vals_new["P_G"], dtype=float)
        total_pg = float(np.sum(pg_values))
        total_load_p = float(np.sum(model.P_D))
        max_abs_h = float(np.max(np.abs(h_val)))
        norm_h = float(np.linalg.norm(h_val))
        print(f"total Pg = {total_pg:.6e}, total load P = {total_load_p:.6e}")
        print(f"max |h(x)| = {max_abs_h:.6e}")
        print(f"||h(x)|| = {norm_h:.6e}")
        if total_load_p > config.pg_zero_warn_tol and np.max(np.abs(pg_values)) <= config.pg_zero_warn_tol:
            print(
                "[warning] All Pg values are still at zero. "
                "Increase rho/alpha or use alpha_mode='adaptive' so the ALM penalty can overcome generation cost."
            )

        lambda_new, h_x = model.update_lambda(x_new, alpha=alpha_used, h_func=h_func)
        h_old = h_func(xk)
        lambda_inf = float(np.max(np.abs(lambda_new)))
        print(f"[rho-check] ||h_old||={np.linalg.norm(h_old):.3e}, ||h_new||={norm_h:.3e}, rho={rho_used:.3g}")

        alpha, rho, stable_count, plateau_count, worsen_count = adapt_alpha_rho(
            norm_h=norm_h,
            lambda_inf=lambda_inf,
            prev_norm_h=prev_norm_h,
            prev_lambda_inf=prev_lambda_inf,
            alpha=alpha_used,
            rho=rho_used,
            stable_count=stable_count,
            plateau_count=plateau_count,
            worsen_count=worsen_count,
            config=config,
        )

        prev_norm_h = norm_h
        prev_lambda_inf = lambda_inf
        if config.alpha_mode == "adaptive":
            print(f"[adaptive] next alpha={alpha:.6e}, next rho={rho:.6e}, lambda_inf={lambda_inf:.3e}")

        _, check_flag = model.check_constraints(x_new)
        print("Constraint check:", check_flag)

        objective_value = evaluate_objective(model, x_new)
        objective_history.append({"iter": k, "objective": objective_value})
        metric_history.append(
            {
                "iter": k,
                "max_abs_h": max_abs_h,
                "l2_norm_h": norm_h,
                "coarse_max_abs_h": coarse_max_abs_h,
                "coarse_l2_norm_h": coarse_norm_h,
                "coarse_objective": coarse_objective_value,
                "alpha": float(alpha_used),
                "rho": float(rho_used),
                "next_alpha": float(alpha),
                "next_rho": float(rho),
                "lambda_inf": lambda_inf,
                "total_pg": total_pg,
                "total_load_p": total_load_p,
            }
        )

        if norm_h < best_record["metric"] - 1e-12:
            best_record.update(
                {
                    "iter": k,
                    "metric": norm_h,
                    "max_abs_h": max_abs_h,
                    "x": x_new.copy(),
                    "objective": objective_value,
                    "h_x": np.asarray(h_val, dtype=float).copy(),
                    "lambda_vec": np.asarray(lambda_new, dtype=float).copy(),
                    "feasible": check_flag,
                    "rho": float(rho_used),
                    "alpha": float(alpha_used),
                }
            )
            print(
                f"[best] iter={k}, max_abs_h={max_abs_h:.6e}, "
                f"l2_norm_h={norm_h:.6e}, objective={objective_value:.9g}"
            )

        log_file = PrintQHDACOPFResults(
            model,
            x_new,
            log_file=log_file,
            iteration=k,
            folder=config.log_folder,
            print_to_console=config.print_to_console,
            rho=rho_used,
            alpha=alpha_used,
            h_x=h_val,
            lambda_vec=lambda_new,
            objective_value=objective_value,
            feasibility=check_flag,
            note=f"refined_solution_{canonical_refine_method(config.refine_method)}",
        )

        elapsed_seconds = time.monotonic() - start_time
        if (
            config.max_runtime_seconds is not None
            and elapsed_seconds >= config.max_runtime_seconds
        ):
            runtime_timeout = True
            print(
                "\nRuntime limit reached after this iteration: "
                f"{elapsed_seconds / 3600:.2f} hours elapsed. "
                "Stopping loop and plotting current history."
            )
            xk = (
                best_record["x"].copy()
                if config.return_best_solution and best_record["x"] is not None
                else x_new.copy()
            )
            break

        xk = x_new.copy()

        if max_abs_h < config.tol:
            print("\nConverged.")
            break

        if (
            config.early_stop_patience > 0
            and best_record["iter"] is not None
            and k - best_record["iter"] >= config.early_stop_patience
        ):
            print(
                "\nEarly stop: no residual improvement for "
                f"{config.early_stop_patience} iterations."
            )
            if config.return_best_solution and best_record["x"] is not None:
                xk = best_record["x"].copy()
            break

    print("\n===== End Loop =====\n")
    if runtime_timeout:
        print("Stopped because max_runtime_seconds was reached.")
    print("Final log file:", log_file)

    if best_record["iter"] is not None:
        print(
            "Best residual iteration:",
            best_record["iter"],
            f"objective={best_record['objective']:.9g}",
            f"max_abs_h={best_record['max_abs_h']:.6e}",
            f"l2_norm_h={best_record['metric']:.6e}",
            f"rho={best_record['rho']:.6g}",
            f"alpha={best_record['alpha']:.6g}",
        )
        log_file = PrintQHDACOPFResults(
            model,
            best_record["x"],
            log_file=log_file,
            iteration=best_record["iter"],
            folder=config.log_folder,
            print_to_console=False,
            rho=best_record["rho"],
            alpha=best_record["alpha"],
            h_x=best_record["h_x"],
            lambda_vec=best_record["lambda_vec"],
            objective_value=best_record["objective"],
            feasibility=best_record["feasible"],
            note="best_iteration_by_l2_norm_h",
        )
        if config.return_best_solution:
            xk = best_record["x"].copy()

    save_objective_plot(
        objective_history,
        log_file,
        config.log_folder,
        show=config.show_plot,
    )

    return {
        "x": xk,
        "log_file": log_file,
        "objective_history": objective_history,
        "metric_history": metric_history,
        "best_record": best_record,
        "final_alpha": alpha,
        "final_rho": rho,
    }


def main():
    config = SolverConfig()
    model = build_model(config.n_bus)
    print(
        "Model initialized with",
        config.n_bus,
        "buses",
        model.n_lines,
        "lines and",
        model.n_gens,
        "generators.",
    )
    run_linear_alm(model, config)


if __name__ == "__main__":
    main()
