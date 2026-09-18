"""Continue Strategy B with a fixed high-resolution QHD stage."""

import runpy
import sys
from pathlib import Path


opf_root = Path(__file__).resolve().parents[1]
if str(opf_root) not in sys.path:
    sys.path.insert(0, str(opf_root))

ns = runpy.run_path(
    str(opf_root / "Sympy_OPF_LALM_mu_final_14bus.py"),
    run_name="opf_feasibility_30bus_b_r40",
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
config.feasibility_objective_weight = 1e-3
config.rho = 128.0
config.alpha = 3.0
config.rho_max = 4096.0
config.rho_plateau_multiplier = 2.0
config.plateau_window = 6
config.adaptive_qhd_stages = False
config.simbi_resolution = 40
config.simbi_agents = 4096
config.simbi_max_steps = 42000
config.simbi_seed = 202
config.log_folder = "logs/30bus_feasibility_first/seed202_a3_r128_r40"
config.max_runtime_seconds = 21.5 * 3600

source_checkpoint = Path("checkpoints/30bus-feasibility-seed202_a3_r128/latest.pkl")
checkpoint_path = Path("checkpoints/30bus-feasibility-seed202_a3_r128_r40/latest.pkl")
resume_path = checkpoint_path if checkpoint_path.is_file() else source_checkpoint
resume_state = ns["load_checkpoint"](resume_path, n_bus=30, mode="coarse_beam")

# Preserve the real best iteration while granting a fresh 50-iteration window.
if resume_path == source_checkpoint:
    resume_state["early_stop_anchor_iter"] = int(resume_state["next_iteration"]) - 1

controller = ns["StopController"]()
controller.install()
model = ns["build_model"](30)
ref_bus = ns["apply_reference_voltage_bounds"](model)
print(
    "[strategy] B-r40 seed=202 resolution=40 agents=4096 max_steps=42000 "
    f"ref_bus={ref_bus}",
    flush=True,
)
print(
    f"[resume] source={resume_path} next_iteration={resume_state['next_iteration']} "
    f"best_residual_iter={resume_state['best_residual_iter']} "
    f"early_stop_anchor_iter={resume_state.get('early_stop_anchor_iter')}",
    flush=True,
)
result = ns["run_linear_alm"](
    model, config, checkpoint_path, resume_state, controller
)
raise SystemExit(ns["RESTART_EXIT_CODE"] if result.get("restart_required") else 0)
