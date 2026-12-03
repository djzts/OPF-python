# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: main.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Map a Slurm array index to the frozen paired experiment matrix."""
import argparse
import json
import os
from pathlib import Path
import sys
from ablation_experiment import OUT, BUSES, run_trial, write_json
from exact_qp_ablation import PROPOSALS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    args = p.parse_args()
    import torch
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("This experiment requires the requested A100 GPU")
    root = OUT
    if not (root / "verification" / "regression_3" / "PASS.json").exists():
        raise RuntimeError("A100 baseline regression has not passed")
    if not (root / "verification" / "exact_perturbed_resume" / "PASS.json").exists():
        raise RuntimeError("Checkpoint continuation verification has not passed")
    if not args.smoke:
        if not (root / "verification" / "full_policy_c" / "PASS.json").exists():
            raise RuntimeError("Full SB Policy C regression must pass before the full matrix")
        for method in PROPOSALS:
            for refine in ("on", "off"):
                if not (root / "runs" / "2bus" / f"{method}_{refine}" / "init_0" / "result.json").exists():
                    raise RuntimeError("All eight 2-bus smoke runs must finish before full matrix")
    tasks = [(bus, method, refine, index) for bus in ((2,) if args.smoke else BUSES)
             for index in ((0,) if args.smoke else range(5))
             for refine in ("on", "off") for method in PROPOSALS]
    task = tasks[args.index]
    print(json.dumps(dict(task=task, slurm_job=os.environ.get("SLURM_JOB_ID"),
                          array_id=args.index, gpu=torch.cuda.get_device_name(0))), flush=True)
    return run_trial(*task, root=root) or 0


if __name__ == "__main__": raise SystemExit(main())
