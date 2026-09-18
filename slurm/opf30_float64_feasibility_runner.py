"""Run 30-bus feasibility-first Strategy C with a float64 QHD backend."""

import runpy
import sys
from pathlib import Path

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
QHDBase = qhdopt.QHD


class QHDFloat64(QHDBase):
    def fun_eval(self, x):
        return self.lambda_numpy(*jnp.asarray(x, dtype=jnp.float64))

    def simbi_setup(self, *args, **kwargs):
        kwargs["dtype"] = torch.float64
        return super().simbi_setup(*args, **kwargs)

    def optimize(self, *args, **kwargs):
        response = super().optimize(*args, **kwargs)
        actual = getattr(self.qhd_base.backend.simbi_solution_vector, "dtype", "unknown")
        print(f"[precision] requested=float64 simbi_solution={actual}", flush=True)
        return response


qhdopt.QHD = QHDFloat64
opf_root = Path(__file__).resolve().parents[1]
if str(opf_root) not in sys.path:
    sys.path.insert(0, str(opf_root))
ns = runpy.run_path(
    str(opf_root / "Sympy_OPF_LALM_mu_final_14bus.py"),
    run_name="opf_float64_feasibility_30bus",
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
config.rho = 256.0
config.alpha = 4.0
config.rho_max = 4096.0
config.rho_plateau_multiplier = 2.0
config.plateau_window = 6
config.adaptive_qhd_stages = True
config.simbi_seed = 303
config.log_folder = "logs/30bus_feasibility_first/seed303_a4_r256_float64"
config.max_runtime_seconds = 21.5 * 3600

checkpoint_path = Path(
    "checkpoints/30bus-feasibility-seed303_a4_r256_float64/latest.pkl"
)
resume_state = (
    ns["load_checkpoint"](checkpoint_path, n_bus=30, mode="coarse_beam")
    if checkpoint_path.is_file()
    else None
)
controller = ns["StopController"]()
controller.install()
model = ns["build_model"](30)
ref_bus = ns["apply_reference_voltage_bounds"](model)
print("[precision] mode=float64 jax_x64=True simbi_dtype=torch.float64", flush=True)
print(f"[strategy] C seed=303 alpha=4 rho=256 ref_bus={ref_bus}", flush=True)
result = ns["run_linear_alm"](model, config, checkpoint_path, resume_state, controller)
raise SystemExit(ns["RESTART_EXIT_CODE"] if result.get("restart_required") else 0)
