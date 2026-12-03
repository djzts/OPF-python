# HANDOVER-NOTE: Ablation execution or reporting with matched configurations, initial points, and refinement budgets.
# Reading entry points: jsonable, write_json, sha, load_module, load_solver.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Frozen configuration, provenance and resumable Policy C experiment helpers."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import pickle
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "ablation_baseline" / "source_snapshot"
OUT = ROOT / "results" / "ablation_exactqp"
BUSES = (2, 3, 5, 9, 14)
INITIAL_SEED = 20261123
PROPOSAL_SEED = 73021


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, default=jsonable, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_solver(*, baseline=False):
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import matplotlib
    matplotlib.use("Agg")
    helper = load_module("ablation_precision", BASELINE / "slurm" / "opf_multiseed_runner.py")
    if not getattr(load_solver, "precision_enabled", False):
        helper.enable_float64_qhd()
        load_solver.precision_enabled = True
    path = (BASELINE if baseline else ROOT) / "Sympy_OPF_LALM_mu_final_14bus.py"
    module = load_module("ablation_original" if baseline else "ablation_solver", path)
    helper.install_compact_logging(module.__dict__)
    return module


def configuration(solver, bus, proposal="sb", refine="on", initial=None):
    """Values copied without tuning from the archived multi-seed runner."""
    config = solver.SolverConfig()
    settings = dict(n_bus=bus, max_outer=2000, tol=1e-5,
                    n_linearization_points=1, beam_refine_keep=1, beam_refine_limit=1,
                    early_stop_patience=100, candidate_ranking_mode="feasibility_first",
                    feasibility_first_threshold=1e-4, feasibility_objective_weight=1e-3,
                    rho=64., alpha=5., rho_max=4096., rho_plateau_multiplier=2.,
                    plateau_window=6, adaptive_qhd_stages=True, simbi_seed=101,
                    qhd_verbose=False, print_to_console=False, compact_logging=True,
                    full_snapshot_interval=25, show_plot=False,
                    max_runtime_seconds=21.5 * 3600)
    for key, value in settings.items():
        setattr(config, key, value)
    if hasattr(config, "proposal"):
        config.proposal, config.refine = proposal, refine
        config.initial_point = initial
        config.proposal_seed = PROPOSAL_SEED
        config.ablation_diagnostics = True
        if refine == "off":
            config.qhd_refine = config.beam_refine_candidates = False
    return config


def prepare(root=OUT):
    solver = load_solver()
    manifest = json.loads((ROOT / "ablation_baseline" / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        # The Linux archive manifest hashes LF; Git checked out CRLF on Windows.
        normalized = hashlib.sha256((BASELINE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if normalized != expected:
            raise ValueError(f"Archived baseline hash mismatch: {name}")
    initial_path = root / "initial_points.json"
    initial = {}
    for bus in BUSES:
        model = solver.build_model(bus)
        solver.apply_reference_voltage_bounds(model)
        bounds = np.asarray(model.Var_bound_list, dtype=float)
        x = np.asarray(model.build_initial_x0(), dtype=float)
        fixed = solver.reference_voltage_bound_indices(model)
        rng = np.random.default_rng(np.random.SeedSequence([INITIAL_SEED, bus]))
        points = [x]
        for _ in range(4):
            y = np.clip(x + rng.uniform(-.05, .05, len(x)) *
                        (bounds[:, 1] - bounds[:, 0]), bounds[:, 0], bounds[:, 1])
            # Approved exception: preserve the legacy start unchanged, but make
            # every added start respect both engineering and reference bounds.
            y[model.variable_list.index(model.V_R[0])] = 1.
            y[model.variable_list.index(model.V_I[0])] = 0.
            points.append(y)
        assert all(np.all(p >= bounds[:, 0]) and np.all(p <= bounds[:, 1]) for p in points[1:])
        initial[str(bus)] = dict(bounds=bounds, points=points,
                                variables=list(map(str, model.variable_list)),
                                original_bound_violation=float(max(0., np.max(bounds[:, 0]-x), np.max(x-bounds[:, 1]))))
    payload = dict(seed=INITIAL_SEED, definition="original start unchanged; added starts uniform +/- 5% full engineering width, clipped; reference VR=1, VI=0",
                   cases=initial)
    if initial_path.exists():
        if json.loads(initial_path.read_text()) != json.loads(json.dumps(payload, default=jsonable)):
            raise ValueError("Saved initial points differ")
    else:
        write_json(initial_path, payload, exclusive=True)
    import scipy, sympy, torch, qhdopt, simulated_bifurcation
    sources = [ROOT / name for name in ("Sympy_OPF_LALM_mu_final_14bus.py",
               "Sympy_OPF_LALM_class.py", "opf_beam_selection.py", "opf_checkpoint.py",
               "exact_qp_ablation.py", "ablation_experiment.py", "run_exactqp_ablation.py",
               "reference_exactqp_ipopt.py", "summarize_exactqp_ablation.py",
               "verify_exactqp_resume.py", "verify_exactqp_policy_c.py", "cluster_exactqp_task.py")]
    sources += list((ROOT / "qhdopt").rglob("*.py"))
    sources += list((ROOT / "case_data").glob("*.json"))
    provenance = dict(baseline_manifest=manifest, source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources},
                      initial_points_sha256=sha(initial_path), python=sys.executable,
                      platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                      sympy=sympy.__version__, torch=torch.__version__, cuda=torch.cuda.is_available(),
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      qhdopt_path=qhdopt.__file__, sb_version=getattr(simulated_bifurcation, "__version__", None),
                      configuration=asdict(configuration(solver, 2)))
    provenance["configuration"].pop("initial_point", None)
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(provenance, default=jsonable)):
            raise ValueError("Experiment provenance differs; use a fresh output directory")
    else:
        write_json(path, provenance, exclusive=True)
    return provenance


def read_checkpoint(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)["state"]


def export_history(folder, state, stage_start=None):
    history = []
    for row in state["metric_history"]:
        item = dict(row)
        item["round"] = int(row["iter"]) + 1
        item["stage"] = "polish" if stage_start is not None and row["iter"] >= stage_start else "search"
        history.append(item)
    write_json(folder / "history.json", history)
    fields = ["round", "stage", "l2_norm_h", "max_abs_h", "objective", "wall_seconds", "tnc_nfev",
              "tnc_calls", "tnc_status", "alpha", "rho", "next_alpha", "next_rho",
              "bounds_shrink_count", "bound_shrink_applied", "raw_solver_sample_count", "kkt"]
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in history:
            out = {k: row.get(k) for k in fields}
            out["kkt"] = row.get("proposal_info", {}).get("kkt")
            writer.writerow(out)
    return history


def run_trial(bus, proposal, refine, initial_index, root=OUT):
    folder = root / "runs" / f"{bus}bus" / f"{proposal}_{refine}" / f"init_{initial_index}"
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "result.json"
    if done.exists():
        print(f"Already complete: {folder}", flush=True)
        return
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Source changed since experiment freeze: {name}")
    solver = load_solver()
    points = json.loads((root / "initial_points.json").read_text())["cases"][str(bus)]["points"]
    config = configuration(solver, bus, proposal, refine, points[initial_index])
    model = solver.build_model(bus)
    solver.apply_reference_voltage_bounds(model)
    controller = solver.StopController()
    controller.install()
    attempt = 0
    while (folder / f"attempt_{attempt}").exists():
        attempt += 1
    logs = folder / f"attempt_{attempt}"
    logs.mkdir()
    config.log_folder = str(logs / "search")
    Path(config.log_folder).mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if not config_path.exists():
        write_json(config_path, asdict(config), exclusive=True)
    warm = folder / "search.pkl"
    warm_done = folder / "search_done.json"
    if not warm_done.exists():
        state = read_checkpoint(warm) if warm.exists() else None
        if state is not None:
            state["log_file"] = solver.initialize_qhd_acopf_log(model, folder=config.log_folder,
                option=config.option, qhd_solver=config.qhd_solver)
        result = solver.run_linear_alm(model, config, warm, state, controller)
        state = read_checkpoint(warm)
        export_history(folder, state)
        if result.get("restart_required"):
            return 75
        write_json(warm_done, dict(sha256=sha(warm), rounds=state["next_iteration"]), exclusive=True)
    marker = json.loads(warm_done.read_text())
    if marker["sha256"] != sha(warm):
        raise ValueError("Search checkpoint checksum differs")
    state = read_checkpoint(warm)
    start = int(state["next_iteration"])
    config.candidate_ranking_mode = "residual_only"
    config.rho = config.rho_min = config.rho_max = 4096.
    config.max_outer = start + 30
    config.early_stop_patience = 0
    config.fixed_polish = True
    config.log_folder = str(logs / "polish")
    Path(config.log_folder).mkdir(parents=True, exist_ok=True)
    latest = folder / "polish.pkl"
    if latest.exists():
        state = read_checkpoint(latest)
    else:
        state["rho"] = 4096.
    state["log_file"] = solver.initialize_qhd_acopf_log(model, folder=config.log_folder,
        option=config.option, qhd_solver=config.qhd_solver)
    if state["next_iteration"] < start + 30:
        result = solver.run_linear_alm(model, config, latest, state, controller)
        state = read_checkpoint(latest)
        export_history(folder, state, start)
        if result.get("restart_required"):
            return 75
    assert state["next_iteration"] == start + 30
    history = export_history(folder, state, start)
    kkt = [r["proposal_info"]["kkt"] for r in history if r.get("proposal_info")]
    summary = dict(bus=bus, proposal=proposal, refine=refine, initial_index=initial_index,
                   rounds=len(history), search_rounds=start, polish_rounds=30,
                   best_r2=min(r["l2_norm_h"] for r in history), final_r2=history[-1]["l2_norm_h"],
                   final_objective=history[-1]["objective"], final_x=history[-1]["x"],
                   seconds_per_round=float(np.mean([r["wall_seconds"] for r in history])),
                   tnc_nfev_per_round=float(np.mean([r["tnc_nfev"] for r in history])),
                   max_kkt=max(kkt) if kkt else None,
                   kkt_above_1e7=sum(v > 1e-7 for v in kkt),
                   qp_unsuccessful_rounds=sum(not r["proposal_info"]["success"] for r in history if r.get("proposal_info")),
                   history_sha256=sha(folder / "history.json"), checkpoint_sha256=sha(latest))
    for threshold in (1e-4, 1e-5):
        summary[f"rounds_to_{threshold:g}"] = next((r["round"] for r in history if r["l2_norm_h"] <= threshold), None)
    # Independent final-point audit on the unchanged residual model.
    h = np.asarray(model.build_h_func()(np.asarray(summary["final_x"])), dtype=float)
    np.testing.assert_allclose(np.linalg.norm(h), summary["final_r2"], rtol=1e-12, atol=1e-13)
    write_json(done, summary, exclusive=True)
    print(json.dumps(summary, default=jsonable), flush=True)
