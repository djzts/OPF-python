# Exact-QP proposal ablation

Frozen baseline: `ablation_baseline/source_snapshot`, from the archived
`two_stage_C_20261012` experiment. Its Linux LF hashes match the original
manifest after normalizing Windows checkout line endings. The original source
snapshot is retained; additions are made in the copied root solver.

The 200-run matrix is 5 systems × 4 proposals × refinement on/off × 5 paired
initial points. SB always uses seed 101. Initial-point RNG seed is 20261123;
proposal-perturbation RNG seed is 73021 and is indexed by bus and outer round.

The original start is preserved exactly, including 14-bus `V_R0=1.06` outside
the narrow reference box. The user approved keeping this legacy start. Only
the four added starts are clipped to engineering bounds, with reference
voltage `V_R0=1`, `V_I0=0`. See `initial_points.json`.

## Approved numerical accuracy protocol

The attachment's first L-BFGS-B solve uses ftol=1e-12, gtol=1e-10,
maxiter=10000. If the projected-gradient mapping infinity norm exceeds 1e-7,
the same QP is continued with L-BFGS-B, ftol=0, gtol=1e-10, maxiter=10000,
maxls=50, at most four continuations. Each continuation expresses the same
quadratic relative to its latest point to reduce cancellation in objective
differences. H, g, bounds and outer-loop/TNC settings do not change. Every
attempt is recorded; a QP that still fails the gate stops visibly.

The all-start first-box audit found that this unscaled continuation was still
insufficient on 5-bus. The user additionally approved an equivalent variable
preconditioner after those continuations: `z=anchor+S*w`, with
`S[j,j]=1/sqrt(Hh[j,j])` on positive diagonal entries, exactly transformed
bounds, and the same L-BFGS-B algorithm. At most four preconditioned
continuations use ftol=0, maxiter=10000, maxls=50, maxcor=min(n,100), and
gtol=1e-10*min(S). Acceptance is always computed in the original z coordinates.
Already accepted solves are unchanged. The old failed audit (441430) remains
preserved; revised audit 441431 passed all 25 starting QPs with maximum KKT
6.146728992462158e-8. Provenance revisions preserve earlier manifests.

The user approved this uniform KKT gate after the original tolerance produced
KKT residuals near 0.003. Those preliminary runs and their original source
and manifest remain under `pilots/attachment_tolerance/`; they are excluded
from the final matrix.

## Execution

Full matrix host: `bnl-ic2`, requested A100 GPUs, account `csibnl`, partition
`csi`. Isolated directory:

`/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7`

Deployment archive: `deployment/exactqp_a100_v1.tar.gz`.
Preflight Slurm job: 441417. Gates: real-SB 3-round bitwise regression,
perturbed-proposal interrupted-vs-uninterrupted state comparison, and a full
2-bus search + 30-round C bitwise SB regression. All eight 2-bus smoke runs
must complete before the full matrix is allowed.

All gates passed. The complete 122-round SB regression checked 5,260 floating
values bitwise. Smoke array 441418 completed 8/8. Matrix array 441426 initially
ran at most five A100 tasks concurrently; after 21 completed runs the throttle
was increased to ten using idle A100 capacity. At 120 completed runs, four
additional idle A100s were used (throttle fourteen), preserving an existing
other-user allocation. Each run still gets one
dedicated A100, two allocated CPU cores and one BLAS thread. Final report job
441427 depends on the matrix.
The additional 25-QP accuracy gate is job 441431. See `deployment/jobs_*.json`
and the cluster's `cluster_logs/` for scheduler evidence.

Per-run directories contain immutable completed `result.json`, complete
`history.json` and `history.csv`, per-attempt text logs, and search/polish
checkpoints. Completed runs are skipped. Runtime/scheduler interruptions
resume from the last completed iteration; crashed jobs are not automatically
retried. Slurm array tasks exit 75 only for a scheduled checkpoint continuation.

Local commands in the activated QHD_SB_OJ_GBY environment:

```powershell
python run_exactqp_ablation.py --prepare
python run_exactqp_ablation.py --regression
python verify_exactqp_resume.py
python run_exactqp_ablation.py --smoke --workers 3
python run_exactqp_ablation.py --batch --workers 3
python summarize_exactqp_ablation.py
```

The matrix is being run on A100 instead of using the local batch command.
Use a fresh `--root` for an alternative host; do not mix host environments in
one experiment. `watch_exactqp_results.py` supervises the current Slurm jobs,
stops visibly on failures without retrying scientific runs, and automatically
collects the final matrix plus rendered-PDF validation. Its logs are under
`deployment/supervisor/`. Manual collection is available with
`python collect_exactqp_results.py`; `--partial` creates a separate immutable
snapshot under `cluster_snapshots/`.
On Windows, activate Conda (or prepend the selected environment's Library/bin
to PATH); calling python.exe without its DLL paths caused a native cyipopt
failure during diagnosis. No dependencies were installed or existing
environments modified. The validated reference solve used QHD_OJ_cyipopt.

## References and reporting

`reference/*bus.json` are independently validated IPOPT solutions of the same
native rectangular objective, equality residuals and engineering bounds.
These are feasible local references, not global optimality certificates.
2/3-bus have no case_data answer file, so those primary JSON fields remain
null. Existing IBM reference caches for both systems were subsequently
re-evaluated on the current native model: their costs agree with IPOPT to
3.33e-16 (2-bus) and 9.21e-13 (3-bus). The complete source-backed comparison
is `reference/STORED_COMPARISON.md` and is appended to the final local summary
without changing the cost-gap denominator or overwriting the remote report.

Report generations are retained under timestamped `reports/` directories.
Threshold counts are one-based over search plus polishing; nonattainment is
kept as infinity in medians and shown as NR. Final means the true last round,
not the solver's returned best point. Cost gaps are signed percentages and
must be interpreted together with feasibility. Timings come from concurrent
jobs, not isolated latency measurements. Plot bands are min–max; terminated
trajectories are held at their endpoints for plotting only.
