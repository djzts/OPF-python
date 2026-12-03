# HANDOVER-NOTE: Validation script checking encoding, solver policies, numerical results, or reproducibility.
# Reading entry points: main, run, compare.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Verify a real perturbed-proposal checkpoint continuation against four uninterrupted rounds."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from ablation_experiment import OUT, load_solver, configuration, read_checkpoint, write_json


def main():
    solver = load_solver()
    folder = OUT / "verification" / "exact_perturbed_resume"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "PASS.json").exists():
        return
    def run(name, rounds, state=None):
        config = configuration(solver, 2, "exact_perturbed")
        config.max_outer = rounds
        config.log_folder = str(folder / name)
        Path(config.log_folder).mkdir(parents=True, exist_ok=True)
        model = solver.build_model(2)
        solver.apply_reference_voltage_bounds(model)
        checkpoint = folder / f"{name}.pkl"
        solver.run_linear_alm(model, config, checkpoint, state)
        return read_checkpoint(checkpoint)
    full = run("uninterrupted", 4)
    split = run("first_two", 2)
    split = run("resumed", 4, split)
    ignored = {"log_file", "wall_seconds", "seconds"}
    def compare(a, b, label="state"):
        if isinstance(a, dict):
            for key in a:
                if key not in ignored:
                    compare(a[key], b[key], label + "." + key)
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), label
            for i, v in enumerate(a): compare(v, b[i], f"{label}[{i}]")
        elif isinstance(a, np.ndarray):
            assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), label
        elif isinstance(a, float):
            assert np.float64(a).tobytes() == np.float64(b).tobytes(), label
        else:
            assert a == b, label
    compare(full, split)
    write_json(folder / "PASS.json", dict(rounds=4, split_at=2,
        proposal="exact_perturbed", bitwise_state_equal=True, tnc_evaluation_counts_equal=True), exclusive=True)
    print("Perturbed proposal + TNC checkpoint continuation: bitwise PASS")


if __name__ == "__main__": main()
