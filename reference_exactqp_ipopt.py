# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: reference_model_helpers, solve_reference, main, Problem, objective.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""IPOPT references on the unmodified rectangular ACOPF equations and bounds."""
from __future__ import annotations
import argparse
import ast
import json
import re
import time
import numpy as np
import sympy as sp
from ablation_experiment import ROOT, OUT, BASELINE, BUSES, write_json


def reference_model_helpers():
    """Load only unchanged model helpers, avoiding Torch/IPOPT DLL collisions.

    Function ASTs are copied verbatim from the frozen solver; no residual or
    objective expressions are rewritten. The shared model itself is imported.
    """
    from Sympy_OPF_LALM_class import SympyACOPFModel
    names = {"load_matpower_json", "build_model", "apply_reference_voltage_bounds",
             "_lambdify_scalar_and_grad", "_lambdify_constraints_and_jac"}
    tree = ast.parse((BASELINE / "Sympy_OPF_LALM_mu_final_14bus.py").read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    ns = dict(np=np, sp=sp, json=json, SympyACOPFModel=SympyACOPFModel,
              REF_VR_BOUND=(.999999, 1.000001), REF_VI_BOUND=(-.000001, .000001))
    exec(compile(tree, "<unchanged archived reference helpers>", "exec"), ns)
    import types
    return types.SimpleNamespace(**ns)


def solve_reference(bus, root=OUT):
    import cyipopt
    path = root / "reference" / f"{bus}bus.json"
    if path.exists():
        print(f"Reference exists: {path}")
        return
    solver = reference_model_helpers()
    model = solver.build_model(bus)
    solver.apply_reference_voltage_bounds(model)
    variables = model.variable_list
    objective = model._build_objective_expr()
    constraints = model.build_h_symbolic(ref_bus_id=None)
    fun, jac = solver._lambdify_scalar_and_grad(objective, variables)
    cons, cons_jac = solver._lambdify_constraints_and_jac(constraints, variables)
    bounds = np.asarray(model.Var_bound_list, dtype=float)
    x0 = np.asarray(model.build_initial_x0(), dtype=float)
    # Exact sparse Lagrangian Hessian, using the same symbolic residuals.
    obj_hess = np.asarray(sp.hessian(objective, variables), dtype=float)
    con_hess = np.asarray([np.asarray(sp.hessian(h, variables), dtype=float) for h in constraints])
    mask = np.any(con_hess != 0, axis=0) | (obj_hess != 0)
    rows, cols = np.where(np.tril(mask))

    class Problem:
        def objective(self, x): return fun(x)
        def gradient(self, x): return jac(x)
        def constraints(self, x): return cons(x)
        def jacobian(self, x): return cons_jac(x).ravel()
        def hessianstructure(self): return rows, cols
        def hessian(self, x, lagrange, obj_factor):
            matrix = obj_factor * obj_hess + np.einsum("i,ijk->jk", lagrange, con_hess)
            return matrix[rows, cols]

    options = dict(tol=1e-11, constr_viol_tol=1e-11, acceptable_tol=1e-10,
                   max_iter=3000, print_level=0, bound_relax_factor=0.,
                   honor_original_bounds="yes")
    problem = cyipopt.Problem(n=len(variables), m=len(constraints), problem_obj=Problem(),
                             lb=bounds[:, 0], ub=bounds[:, 1],
                             cl=np.zeros(len(constraints)), cu=np.zeros(len(constraints)))
    for name, value in options.items():
        problem.add_option(name, value)
    start = time.perf_counter()
    x, info = problem.solve(x0)
    residual = np.asarray(model.build_h_func()(x), dtype=float).reshape(-1)
    value = float(fun(x))
    bound_violation = float(max(0., np.max(bounds[:, 0] - x), np.max(x - bounds[:, 1])))
    r2, rinf = float(np.linalg.norm(residual)), float(np.max(abs(residual)))
    validated = int(info["status"]) in (0, 1) and r2 < 1e-8 and bound_violation < 1e-10
    stored = ROOT / "case_data" / f"{bus}bus-answer.txt"
    stored_cost = None
    if stored.exists():
        match = re.search(r"Objective Function Value:\s*([-+0-9.eE]+)", stored.read_text(errors="replace"))
        if match:
            stored_cost = float(match[1])
    result = dict(bus=bus, solver="cyipopt", version=cyipopt.__version__, options=options,
                  objective=value, r2=r2, rinf=rinf, x=x, h=residual, bounds=bounds,
                  bound_violation=bound_violation, status=int(info["status"]),
                  message=str(info["status_msg"]), validated=validated,
                  seconds=time.perf_counter() - start, stored_cost=stored_cost,
                  difference_to_stored=None if stored_cost is None else value - stored_cost,
                  relative_difference_to_stored_pct=None if stored_cost is None else 100*(value-stored_cost)/abs(stored_cost),
                  note="Feasible local IPOPT reference; no global optimality certificate")
    if not validated:
        write_json(path.with_name(f"{bus}bus_FAILED.json"), result, exclusive=True)
        raise RuntimeError(f"IPOPT {bus}-bus not validated: status={info['status']}, r2={r2:g}")
    write_json(path, result, exclusive=True)
    print(f"IPOPT {bus}-bus: f={value:.12g}, r2={r2:.3e}, stored delta={result['difference_to_stored']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bus", type=int, nargs="+", choices=BUSES, default=BUSES)
    parser.add_argument("--root", type=type(OUT), default=OUT)
    args = parser.parse_args()
    for bus in args.n_bus:
        solve_reference(bus, args.root)


if __name__ == "__main__":
    main()
