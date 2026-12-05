# Paused supplementary experiments — 2026-12-04

**All experiments are paused by explicit user request at 19:14 EST. Do not auto-resume.**

The scientific GPU array443198 is held at its existing checkpoints, report443199 is held, courtesy controller443463 is stopped, and the local watch_paper_revision.py supervisor was stopped. No remaining user GPU experiment was running after the pause.

## What is complete

- Original matched proposal ablation:200/200, already in results/ablation_exactqp; this snapshot does not rerun or replace it.
- Supplementary legacy single-stage repeats:54/70 complete. All25 TNC baseline runs and all25 width1 SB+TNC runs are complete.14-bus width2 has4/5 complete.
-16 wide-beam14-bus runs remain unfinished. Their partial_history.json files are checkpoints of completed generations, not final results. See STATUS.json and run_inventory.csv for exact stopping counts.

## Files

- beam_legacy/:29 completed SB histories/results and16 partial histories, plus their configurations.
- tnc/:all25 completed TNC histories/results.
- cluster_logs/, verification/, manifests, and deployment/:scheduler, regression, provenance and pause records.
- ../progress_figures/snapshot_20261201_1100/:plots from the earlier Dec1 11:00 EST snapshot. The newest objective-gap figures there are in objective_gap_1796141012710/linear_1796141125491/; objective axes are linear, residual axes logarithmic. These plots are earlier snapshots, not updated Dec4 final comparisons.
- ../../../Paper/revisions/paused_20261204/:copy of the current manuscript source, figures and PDF. It remains a working draft:the two repeat-statistics tables still require integration of the new data and final QA. The hardware-repeat item was excluded by the user.

For unfinished runs, `partial_history.json` is the authoritative history exported from the last completed-generation checkpoint. A copied `history.json`, if present, may be an older flush from a previous scheduler attempt; it is retained only as an original artifact.

The `source/` folder preserves the exact server-side script versions. Root scripts already include later handover documentation and were left unchanged.

## Raw archive and checkpoints

Per the existing handover/DATA_ARCHIVE.md policy, pickle checkpoints remain outside public Git history. All raw server files, including excluded float64 preflight outputs and45 formal SB checkpoints, are in the private archive:

https://github.com/djzts/QHDOPT_IBM/releases/tag/paper-revision-paused-20261204

Asset:raw_server_archive.tar.gz
SHA256:990bf83e2e6c57e1cd2e0f578a4ba1aba2fada8edf4e3a43bf0ae9d48e0ed773

Extract relative to the code repository root. Private-repository access is required. Original local/server files were retained.

## Resume manually only after a new user instruction

1. Verify the frozen source and paired-start manifests and inspect current Slurm ownership/states.
2. Release only the held incomplete array tasks; preserve completed results. Restore an authorized4–16 task throttle.
3. If requested, submit cluster_paper_gpu_courtesy.sh again. The historical443463 controller is cancelled; do not assume it is active.
4. Release report443199 only when continuation/report generation is authorized. Restart local collection only after reviewing manuscript hash guards.

Do not label partial histories as terminal runs, tune the protocol, or overwrite old results. Completed-work timing excludes discarded partial generations from requeues, as declared by the original benchmark protocol.
