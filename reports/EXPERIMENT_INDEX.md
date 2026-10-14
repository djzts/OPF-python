# OPF experiment results — 2026-10-14

All experiments below finished successfully. Reports and CSV files are committed;
checkpoint pickle files remain local and are excluded from Git. Recomputing reports
or resuming runs requires those local checkpoints. Source snapshots and manifests
record the submitted experiment configurations.

| Experiment | Design | Result | Report |
|---|---|---|---|
| 14-bus threshold diagnosis | seed202 checkpoint; A/B/C, 30 additional rounds each | C reached 1e-4 in all 30 rounds; best residual 1.2737e-5 | [Report](14bus_threshold_seed202_20261005/REPORT.md) |
| C from scratch | 2/3/5/9/14-bus × 5 seeds, residual-only ranking and rho=4096 | 0/25 reached 1e-4 | [Report](multiseed_C_20261007/REPORT.md) |
| Original → C polishing | Same five cases and seeds; original termination followed by 30 C rounds | 25/25 reached 1e-4 during C; 20/25 reached 1e-5; all final residuals below 1e-4 | [Report](two_stage_C_20261012/REPORT.md) |
| 30-bus A/C diagnosis | Same seed303 float64 checkpoint, 30 additional rounds each | Both remained near 2.56e-2; neither reached 1e-4 | [Report](30bus_AC_20261013/REPORT.md) |

The 30-bus source already had rho=4096, so that comparison principally tests
candidate ranking. An objective below the reference value does not establish a
better feasible solution when the residual threshold is not met. Best-iteration
and final-iteration results must be distinguished.

Completed text logs were losslessly gzip-compressed and SHA-256 verified;
see `logs/LOG_ARCHIVE_MANIFEST_2026-10-14.csv` at the repository root.
Restore an archived log to its original `.txt` path before resuming a checkpoint
that refers to it. No further 30-bus diagnostic runs have been launched.
