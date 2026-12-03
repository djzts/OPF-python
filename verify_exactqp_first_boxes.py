# HANDOVER-NOTE: Validation script checking encoding, solver policies, numerical results, or reproducibility.
# Reading entry points: main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Audit the first native box-QP at all 25 frozen starts before long runs."""
from __future__ import annotations
import json
import numpy as np
from ablation_experiment import OUT, BUSES, configuration, load_solver, write_json
from exact_qp_ablation import proposal_candidates


def main():
    target = OUT / "verification" / "first_box_qp_preconditioned"
    target.mkdir(parents=True, exist_ok=True)
    starts = json.loads((OUT / "initial_points.json").read_text())["cases"]
    solver = load_solver()
    results = []
    for bus in BUSES:
        for index, point in enumerate(starts[str(bus)]["points"]):
            model = solver.build_model(bus)
            solver.apply_reference_voltage_bounds(model)
            model.reset_lambdas(0.)
            config = configuration(solver, bus, "exact", initial=point)
            _, qhd_config = solver.select_qhd_stage(config, None)
            expr, variables, bounds = model.build_linear_ALM_Lagrangian_syms(
                np.asarray(point), config.rho, ref_bus_id=None, mu_prox=config.mu_prox)
            candidates, info = proposal_candidates(expr, variables, bounds, point, qhd_config, 0)
            assert info["kkt"] <= 1e-7
            row = dict(bus=bus, initial_index=index, dimensions=len(point), info=info, x=candidates[0])
            previous = OUT / "verification" / "first_box_qp_accuracy" / f"{bus}bus_init_{index}.json"
            if previous.exists():
                old = np.asarray(json.loads(previous.read_text())["x"])
                assert old.tobytes() == np.asarray(candidates[0]).tobytes()
                row["previous_success_unchanged_bitwise"] = True
            write_json(target / f"{bus}bus_init_{index}.json", row, exclusive=True)
            results.append(row)
            print(f"{bus}-bus init {index}: KKT={info['kkt']:.3e}, attempts={len(info['attempts'])}", flush=True)
    write_json(target / "PASS.json", dict(qps=len(results), max_kkt=max(r["info"]["kkt"] for r in results)), exclusive=True)


if __name__ == "__main__": main()
