# OPF-python

Python implementations and experiments for Optimal Power Flow (OPF).

## Project layout

| Path | Contents |
| --- | --- |
| `Sympy_OPF_LALM_class.py` | Main LALM implementation shared by the experiment scripts |
| `Sympy_OPF_LALM_mu_final_*bus.py` | Bus-specific LALM experiments |
| `Sympy_OPF_LALM_mu_final_*_muti_state_beam.py` | Multi-state beam experiment variants |
| `Sympy_OPF_LALM_mu_final_*_QCE_server.py` | QCE/server experiment variants |
| `run_test_*.sh` | Slurm jobs for the standard experiments |
| `run_MBtest_*.sh` | Slurm jobs for the multi-beam experiments |
| `run_QCEtest_*.sh` | Slurm jobs for QCE experiments |
| `case*_custom*.json` | OPF case input data |
| `QR_scripts/` | QR-based implementations and notebooks |
| `logs/`, `QR_logs/` | Generated experiment logs, plots, and scheduler output |
| `old_LALM_scipts/` | Archived LALM scripts and notebooks (legacy directory name) |
| `*.ipynb` | Exploratory and solver notebooks |

## Running experiments

Run commands from the repository root so that local imports and relative paths
resolve correctly.

For example:

```bash
python Sympy_OPF_LALM_mu_final_2bus.py
```

On a Slurm cluster, submit the matching job script:

```bash
sbatch run_test_2bus.sh
```

Experiment output is written under `logs/` or `QR_logs/`. Experiment logs,
scheduler output, and plots are retained in this repository. Python bytecode,
tool caches, virtual environments, and notebook checkpoints are ignored by Git.

## Repository conventions

- Keep active shared implementations and runnable experiment entry points at
  the repository root for compatibility with the existing imports and jobs.
- Put QR-specific code in `QR_scripts/` and its generated output in `QR_logs/`.
- Keep historical code in `old_LALM_scipts/`; do not import it from active code.
- Store generated results in the appropriate log directory instead of adding
  new result files to the repository root.
