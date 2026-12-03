# Exact-QP proposal ablation

Completed 6/200 runs; 0 failed attempts.

Baseline: archived two_stage_C_20261012. SB seed=101; five paired starts, uniform ±5% engineering-width perturbations, initial RNG seed=20261123. Original search termination followed by exactly 30 C rounds. No sampler, TNC, penalty, dual, shrinking or ranking hyperparameters tuned.

r2 is the Euclidean norm of the unchanged native residual. Final means the last actual round, not the solver's returned best point. Threshold counts are one-based, cumulative across both stages; NR is not silently dropped from medians. Gap is signed 100*(final cost-IPOPT cost)/abs(IPOPT cost), including infeasible endpoints, and must be read together with feasibility.

Wall time includes original per-round construction, proposal, ranking, TNC and iteration logging, and excludes checkpoint serialization and final plots. Concurrent-run timings are throughput measurements, not isolated latency benchmarks. TNC evaluations are the sum of actual OptimizeResult.nfev per round.

## IPOPT references

| Bus | IPOPT cost | r2 | Stored cost | Difference |
|---|---:|---:|---:|---:|
| 2 | 0.609639734673 | 1.838e-15 | None | None |
| 3 | 0.531710655973 | 3.221e-15 | None | None |
| 5 | 9.19504654128 | 1.796e-11 | 9.19504654 | 1.2751133482424848e-09 |
| 9 | 4.09813221883 | 1.235e-14 | 4.09813222 | -1.1716299042063838e-09 |
| 14 | 4.87528804329 | 2.484e-12 | 4.87526215 | 2.58932948060675e-05 |

IPOPT supplies a validated feasible local reference, not a global optimality certificate.

## Median (minimum–maximum)

| Bus | Proposal | Refine | n | k(1e-4) | k(1e-5) | best r2 | final r2 | gap % | s/round | TNC nfev/round | max KKT |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| 2 | sb | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 2 | sb | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 2 | exact | on | 1/5 | 73 (73--73) | 92 (92--92) | 1.006e-06 (1.006e-06--1.006e-06) | 1.006e-06 (1.006e-06--1.006e-06) | -7.877e-05 (-7.877e-05---7.877e-05) | 0.5743 (0.5743--0.5743) | 14.95 (14.95--14.95) | 9.549e-08 (9.549e-08--9.549e-08) |
| 2 | exact | off | 1/5 | NR (NR--NR) | NR (NR--NR) | 2.293e-04 (2.293e-04--2.293e-04) | 2.530e-04 (2.530e-04--2.530e-04) | 0.1687 (0.1687--0.1687) | 0.2474 (0.2474--0.2474) | 0 (0--0) | 9.208e-08 (9.208e-08--9.208e-08) |
| 2 | snapped | on | 1/5 | 73 (73--73) | 100 (100--100) | 1.023e-06 (1.023e-06--1.023e-06) | 1.157e-06 (1.157e-06--1.157e-06) | -3.217e-04 (-3.217e-04---3.217e-04) | 0.5881 (0.5881--0.5881) | 29.8 (29.8--29.8) | 9.664e-08 (9.664e-08--9.664e-08) |
| 2 | snapped | off | 1/5 | NR (NR--NR) | NR (NR--NR) | 3.912e-04 (3.912e-04--3.912e-04) | 4.017e-04 (4.017e-04--4.017e-04) | 0.1291 (0.1291--0.1291) | 0.247 (0.247--0.247) | 0 (0--0) | 9.909e-08 (9.909e-08--9.909e-08) |
| 2 | exact_perturbed | on | 1/5 | 73 (73--73) | 92 (92--92) | 1.006e-06 (1.006e-06--1.006e-06) | 1.006e-06 (1.006e-06--1.006e-06) | -7.877e-05 (-7.877e-05---7.877e-05) | 0.5684 (0.5684--0.5684) | 14.95 (14.95--14.95) | 9.549e-08 (9.549e-08--9.549e-08) |
| 2 | exact_perturbed | off | 1/5 | NR (NR--NR) | NR (NR--NR) | 2.294e-04 (2.294e-04--2.294e-04) | 2.530e-04 (2.530e-04--2.530e-04) | 0.1687 (0.1687--0.1687) | 0.2484 (0.2484--0.2484) | 0 (0--0) | 8.921e-08 (8.921e-08--8.921e-08) |
| 3 | sb | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | sb | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | exact | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | exact | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | snapped | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | snapped | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | exact_perturbed | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 3 | exact_perturbed | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | sb | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | sb | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | exact | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | exact | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | snapped | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | snapped | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | exact_perturbed | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 5 | exact_perturbed | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | sb | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | sb | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | exact | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | exact | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | snapped | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | snapped | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | exact_perturbed | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 9 | exact_perturbed | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | sb | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | sb | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | exact | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | exact | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | snapped | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | snapped | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | exact_perturbed | on | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |
| 14 | exact_perturbed | off | 0/5 | -- | -- | -- | -- | -- | -- | -- | -- |

## Paired comparisons with SB

Differences below use the same initial point; ratios are comparator/SB (values above one favor SB for residual and time). These are descriptive results from five starts, without a significance or speedup claim.

## Interpretation

The table compares numerical L-BFGS-B solutions of the same surrogate with sampled proposals; a small surrogate objective alone does not guarantee a smaller original nonlinear residual. Linearization error and residual-based ranking can therefore change which proposal is useful. Snapping isolates grid resolution, and exact_perturbed adds the prescribed eight ±one-cell coordinate perturbations to the continuous solution before the unchanged ranking. Refinement on/off shows how much of the observed result depends on TNC. These mechanisms are hypotheses; differences alone do not establish causation.

L-BFGS-B is labeled exact by the requested CLI convention. Its PG KKT residual and termination status are retained; large residuals prevent interpreting it as a certified exact-QP comparator. No parameters were adjusted to conceal such rounds.

## Anomalies

- runs\2bus\exact_off\init_0\result.json: 7 unsuccessful QP terminations
- runs\2bus\exact_perturbed_off\init_0\result.json: 6 unsuccessful QP terminations

The matrix is incomplete. No final SB-superiority conclusion is justified yet.

Artifacts: `reports\20261123_191604_353215`. Full histories and checkpoints remain under `runs/`.
