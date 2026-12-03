# HANDOVER-NOTE: Ablation execution or reporting with matched configurations, initial points, and refinement budgets.
# Reading entry points: regression, child, batch, main, compare.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Run the 200-member exact-QP ablation with isolated processes and checkpoints.

Examples (from repository root, in QHD_SB_OJ_GBY):
  python run_exactqp_ablation.py --prepare
  python run_exactqp_ablation.py --regression
  python run_exactqp_ablation.py --smoke --workers 3
  python run_exactqp_ablation.py --batch --workers 3
Completed results are skipped. Interrupted work resumes; failed work needs
--retry-failed. One SB process at a time uses the local GPU; CPU proposals
run in a separate pool so GPU waits do not starve CPU work.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ablation_experiment import (ROOT, OUT, BASELINE, BUSES, configuration, export_history,
                                 load_module, load_solver, prepare, read_checkpoint,
                                 run_trial, sha, write_json)
from exact_qp_ablation import PROPOSALS


def regression(root, rounds=3):
    """Real SB samples + original TNC, exact array comparisons (no mock solver)."""
    import numpy as np
    folder = root / "verification" / f"regression_{rounds}"
    if (folder / "PASS.json").exists():
        print("Regression already passed")
        return
    folder.mkdir(parents=True, exist_ok=True)
    states = []
    for baseline in (True, False):
        tag = "original" if baseline else "modified"
        solver = load_solver(baseline=baseline)
        config = configuration(solver, 2)
        config.max_outer = rounds
        config.log_folder = str(folder / tag)
        model = solver.build_model(2)
        solver.apply_reference_voltage_bounds(model)
        path = folder / f"{tag}.pkl"
        if not path.exists():
            solver.run_linear_alm(model, config, path)
        states.append(read_checkpoint(path))
    original, modified = states
    count = [0]

    def compare(a, b, key="state"):
        if isinstance(a, dict):
            for k, value in a.items():
                if k != "log_file":
                    compare(value, b[k], f"{key}.{k}")
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), key
            for i, value in enumerate(a):
                compare(value, b[i], f"{key}[{i}]")
        elif isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape, key
            assert a.tobytes() == b.tobytes(), key
            count[0] += a.size
        elif isinstance(a, float):
            assert np.float64(a).tobytes() == np.float64(b).tobytes(), key
            count[0] += 1
        else:
            assert a == b, key
    compare(original, modified)
    # Check round-indexed perturbation recovery and actual quadratic coefficients.
    from exact_qp_ablation import quadratic_coefficients, proposal_candidates
    solver = load_solver()
    model = solver.build_model(2)
    solver.apply_reference_voltage_bounds(model)
    model.reset_lambdas(0.)
    x = np.asarray(model.build_initial_x0())
    expr, variables, bounds = model.build_linear_ALM_Lagrangian_syms(x, 64., mu_prox=1.)
    H, g, c = quadratic_coefficients(expr, variables)
    import sympy as sp
    fun = sp.lambdify([variables], expr, "numpy")
    rng = np.random.default_rng(981)
    limits = np.asarray(bounds)
    for _ in range(8):
        point = rng.uniform(limits[:, 0], limits[:, 1])
        np.testing.assert_allclose(.5 * point @ H @ point + g @ point + c, fun(point), rtol=1e-12, atol=1e-10)
    assert np.linalg.eigvalsh(H).min() > 0
    config = configuration(solver, 2, "exact_perturbed")
    a, _ = proposal_candidates(expr, variables, bounds, x, config, 9)
    b, _ = proposal_candidates(expr, variables, bounds, x, config, 9)
    np.testing.assert_array_equal(a, b)
    assert len(a) == 9
    write_json(folder / "PASS.json", dict(round_cap=rounds, completed_rounds=original["next_iteration"],
        bitwise_values_checked=count[0], seed=101, method="actual SB + original TNC",
        original_checkpoint_sha256=sha(folder / "original.pkl"),
        modified_checkpoint_sha256=sha(folder / "modified.pkl"),
        quadratic_reconstruction=True, perturbation_resume_deterministic=True), exclusive=True)
    print(f"Bitwise regression passed ({count[0]} values)", flush=True)


def child(task, root, retry_failed=False):
    bus, proposal, refine, index = task
    folder = root / "runs" / f"{bus}bus" / f"{proposal}_{refine}" / f"init_{index}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        return "complete", task
    if list(folder.glob("failure_*.json")) and not retry_failed:
        return "failed (retry not requested)", task
    attempt = 0
    while (folder / f"stdout_{attempt}.log").exists():
        attempt += 1
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--root", str(root),
           "--n-bus", str(bus), "--proposal", proposal, "--refine", refine, "--initial-index", str(index)]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
               PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    tick = time.perf_counter()
    with (folder / f"stdout_{attempt}.log").open("x", encoding="utf-8") as output:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        write_json(folder / f"process_{attempt}.json", dict(pid=process.pid, command=cmd), exclusive=True)
        status = process.wait()
    if status:
        write_json(folder / f"failure_{attempt}.json", dict(exit_code=status, task=task,
                   seconds=time.perf_counter() - tick, log=f"stdout_{attempt}.log"), exclusive=True)
        return "failed", task
    return "complete", task


def batch(root, smoke, workers, retry_failed):
    if not (root / "verification" / "regression_3" / "PASS.json").exists():
        raise RuntimeError("Run --regression before experiments")
    if not smoke:
        for proposal in PROPOSALS:
            for refine in ("on", "off"):
                if not (root / "runs" / "2bus" / f"{proposal}_{refine}" / "init_0" / "result.json").exists():
                    raise RuntimeError("The 2-bus smoke suite must finish before the full matrix")
    tasks = [(bus, proposal, refine, index) for bus in ((2,) if smoke else BUSES)
             for index in ((0,) if smoke else range(5)) for refine in ("on", "off") for proposal in PROPOSALS]
    # CPU proposals and SB run concurrently, but SB jobs never contend for the GPU.
    with ThreadPoolExecutor(max_workers=1) as gpu, ThreadPoolExecutor(max_workers=max(1, workers - 1)) as cpu:
        futures = [(gpu if task[1] == "sb" else cpu).submit(child, task, root, retry_failed) for task in tasks]
        failed = 0
        for future in as_completed(futures):
            status, task = future.result()
            failed += status != "complete"
            print(f"{status}: {task}", flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "regression", "smoke", "batch", "worker"):
        mode.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--regression-rounds", type=int, default=3)
    parser.add_argument("--n-bus", type=int, choices=BUSES, default=2)
    parser.add_argument("--proposal", choices=PROPOSALS, default="sb")
    parser.add_argument("--refine", choices=("on", "off"), default="on")
    parser.add_argument("--initial-index", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.workers < 2:
        parser.error("--workers must be >= 2 (one GPU worker and CPU workers)")
    if args.prepare:
        prepare(args.root)
    elif args.regression:
        regression(args.root, args.regression_rounds)
    elif args.worker:
        return run_trial(args.n_bus, args.proposal, args.refine, args.initial_index, args.root) or 0
    else:
        return batch(args.root, args.smoke, args.workers, args.retry_failed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
