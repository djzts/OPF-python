# QOPF Quarterly Results and Analysis — Q3 2026

**Reporting period:** July 1–September 30, 2026. **Prepared:** October 5, 2026.

## Results overview

The quarter's experiments established reliable attainment of a nonlinear constraint-residual threshold of 1e-4 for the 5-bus case, but substantially lower reliability for larger cases. In a fixed-configuration experiment with five random seeds per case, success rates were 100% for 5-bus, 20% for 9-bus, and 0% for 14-bus. The unsuccessful 9- and 14-bus runs approached the threshold but stopped above it. These results distinguish reliable small-case performance from the remaining feasibility limitation as problem size increases.

The 30-bus exploratory experiments achieved a substantial reduction in residual. The original single-beam run reached 0.113896; the later feasibility-first Strategy A reached 0.0102587, and its second escape continuation reached 0.00861449. This is a 92.4% reduction relative to the original single-beam best, or approximately a 13.2-fold reduction. However, the best observed 30-bus residual remains about 86 times the 1e-4 threshold. The quarter therefore demonstrated improved constraint satisfaction, not a verified feasible 30-bus optimum.

The quantitative evidence reviewed here is concentrated in August and September. No separately verified July results are claimed. This report covers OPF-python experiments; it does not combine results from neighboring projects.

## Measurement and interpretation

Residual means the Euclidean norm of the implemented nonlinear equality-constraint vector, `r(x) = ||h(x)||_2`. This vector includes power-balance equations and auxiliary-variable consistency equations. It is not the Euclidean distance between the state and a reference solution. Its magnitude also depends on the number and scaling of constraints, so cross-case values should not be interpreted as normalized error per bus.

For the multi-seed benchmark, a run is successful if at least one recorded complete iteration satisfies `r <= 1e-4`. First-hit iteration counts are one-based; the algorithm's log indices are zero-based. The iteration median includes successful seeds only. Residual medians and quartile intervals include all five seeds. Quartiles use linear interpolation; with five observations, Q1, median, and Q3 are the second, third, and fourth sorted values.

The reported objective gap is the minimum objective among threshold-qualified iterates minus the case's reference objective. The relative gap divides this signed difference by the absolute reference objective. Reference values are 9.19504654, 4.09813222, 4.87526215, and 29.91532700 for 5-, 9-, 14-, and 30-bus, respectively. These are reference-answer values, not independently established global-optimality certificates.

“Threshold-qualified” is more precise than “fully feasible” here. The benchmark checks the aggregate residual; the solver's separate feasibility check uses equality and bound tolerances. Attainment of 1e-4 does not alone establish every inequality or bound condition, nor does it certify global optimality. Small negative objective gaps can reflect allowed residual, numerical tolerance, or differences in reference accuracy; they do not establish an improvement over a true optimum.

## Fixed-configuration multi-seed benchmark

The September benchmark used seeds 101, 202, 303, 404, and 505 for each of the three cases. Each run used single beam, float64 QHD, feasibility-first candidate ranking with a 1e-4 switching threshold and objective weight 1e-3, initial alpha 5 and rho 64, and rho_max 4096. Adaptive QHD stages increased search effort as residual fell. Runs used the algorithm's own initial point, without reference-answer warm starts. Random seeds change the stochastic search; these are not five independent randomly generated initial operating points.

### Success and residual distributions

| Case | Successful seeds | Success rate | Median first-hit iteration | Best-residual median | Q1–Q3 |
|---|---:|---:|---:|---:|---:|
| 5-bus | 5/5 | 100% | 118 | 3.24419e-6 | 2.95288e-6–3.35420e-6 |
| 9-bus | 1/5 | 20% | 190 | 1.40667e-4 | 1.28994e-4–1.40873e-4 |
| 14-bus | 0/5 | 0% | Not attained | 1.54418e-4 | 1.50519e-4–1.60928e-4 |

The 5-bus residual median is well below the target. For 9-bus, the median remains 40.7% above the threshold despite one successful run. For 14-bus, the median remains 54.4% above the threshold and all seeds are unsuccessful. The narrow 14-bus interval indicates a recurring terminal accuracy limitation under this configuration, although it does not identify its cause.

### Per-seed outcomes

| Case | Seed | Completed iterations | First-hit iteration | Best residual |
|---|---:|---:|---:|---:|
| 5-bus | 101 | 489 | 199 | 2.95288e-6 |
| 5-bus | 202 | 506 | 106 | 3.24419e-6 |
| 5-bus | 303 | 562 | 118 | 3.35420e-6 |
| 5-bus | 404 | 548 | 217 | 4.45270e-6 |
| 5-bus | 505 | 395 | 106 | 2.38275e-6 |
| 9-bus | 101 | 207 | — | 1.40873e-4 |
| 9-bus | 202 | 178 | — | 1.40667e-4 |
| 9-bus | 303 | 185 | — | 1.28994e-4 |
| 9-bus | 404 | 179 | — | 1.44193e-4 |
| 9-bus | 505 | 452 | 190 | 8.26008e-6 |
| 14-bus | 101 | 178 | — | 1.70134e-4 |
| 14-bus | 202 | 177 | — | 1.48137e-4 |
| 14-bus | 303 | 181 | — | 1.54418e-4 |
| 14-bus | 404 | 176 | — | 1.50519e-4 |
| 14-bus | 505 | 184 | — | 1.60928e-4 |

First attainment and termination are different events. For example, 5-bus seed 505 first passed the benchmark threshold at iteration count 106, but continued until 395 completed iterations. The solver retained its own convergence and stagnation tests, including a 100-iteration no-improvement limit. Consequently, first-hit counts measure threshold attainment, while total iteration counts include subsequent refinement.

### Objective quality after threshold attainment

| Case | Qualifying seeds | Median signed objective gap | Q1–Q3 gap | Median relative gap |
|---|---:|---:|---:|---:|
| 5-bus | 5 | -7.20226e-4 | -7.25934e-4 to -7.17962e-4 | -0.00783276% |
| 9-bus | 1 | +1.62037e-4 | Single observation | +0.00395392% |
| 14-bus | 0 | Not available | Not available | Not available |

The successful 9-bus seed attained an objective of 4.098294257, close to the reference 4.09813222. For 5-bus, threshold-qualified objectives are consistently slightly below the reference; because qualification permits nonzero residual, these negative gaps should be interpreted as near-reference objective values rather than superior optima. No qualifying objective gap can be assigned to the 14-bus runs.

These objective values are selected at the best threshold-qualified objective, which need not occur at the minimum-residual iteration. The distinction matters when interpreting both reported metrics together.

## Earlier 14-bus beam experiments

The August experiments did not show a monotonic benefit from increasing beam width. The table reports the minimum residual over recorded evaluation iterates and the objective at that same iterate.

| Variant | Recorded evaluations | Best residual | Log iteration at best | Objective at best residual |
|---|---:|---:|---:|---:|
| Single beam | 183 | 1.53192e-4 | 82 | 4.87961492 |
| Two beams | 180 | 1.65313e-4 | 79 | 4.87995882 |
| Five beams | 180 | 3.19907e-3 | 112 | 4.90963369 |
| Ten beams | 177 | 2.99322e-3 | 100 | 4.90511627 |
| Coarse only | 178 | 1.36873 | 155 | 7.42972960 |

Single and two-beam runs reached substantially lower residuals than the wider-beam runs in this set. Five and ten beams were approximately 21 and 20 times worse than single beam in best residual. Coarse-only search remained far from the refined runs, indicating that refinement was important in these recorded experiments.

These are exploratory runs with different histories and computational effort, not a replicated, equal-GPU-hour beam-width ablation. They support the descriptive conclusion that wider beams did not improve the observed results, but not a general claim that wider beams are intrinsically inferior. The later multi-seed single-beam benchmark independently reproduced residuals near 1.5e-4 on 14-bus, strengthening the evidence that this accuracy range recurs across seeds.

## 30-bus feasibility improved substantially but remained insufficient

The following values were recomputed from archived evaluation messages. Continuation rows describe the observations in that stage's log; their iteration indices inherit earlier runs and are not fresh-start iteration budgets.

| Experiment or stage | Best recorded residual | Objective at that residual | Best log iteration |
|---|---:|---:|---:|
| Original single beam | 0.11389575 | 15.88790445 | 1300 |
| Original two beams | 0.11595324 | 15.70546654 | 305 |
| Single, resolution 50, shrink 0.99 | 0.12192596 | 15.17707345 | 84 |
| Standalone float64 run, September 7 log | 0.11991792 | 15.35451803 | 99 |
| Feasibility-first A: seed101, initial alpha=5, rho=64 | 0.01025871 | 26.19650550 | 580 |
| Feasibility-first B: seed202, initial alpha=3, rho=128 | 0.02603596 | 24.26375492 | 209 |
| Feasibility-first C: seed303, initial alpha=4, rho=256, float64 | 0.02557391 | 24.31930069 | 277 |
| A escape, first stage | 0.01021562 | 26.20213008 | 674 |
| A escape, second stage | 0.00861449 | 26.45557847 | 792 |
| C escape, first stage | 0.02554300 | 24.32302639 | 354 |
| C escape, second stage | 0.02301716 | 24.75932068 | 423 |

Feasibility-first A reduced the original single-beam best residual by approximately 91.0%. A's second escape stage improved another approximately 16.0% relative to A's pre-escape best. C's second escape stage improved its pre-escape best by approximately 10.0%, but remained markedly worse than A. These comparisons describe trajectories that differ in initialization parameters, precision, restart history, and refinement strategy; they do not isolate the effect of seed or precision alone.

The original single and two-beam objectives, around 15–16, are much lower than the 30-bus reference of 29.915327. Their residuals near 0.114–0.116 show why low cost alone was misleading. As residual fell in the feasibility-focused runs, objective values moved toward the reference: the best A escape residual was associated with objective 26.45557847. This remains below the reference while still violating the residual target. It is therefore not a valid feasible-solution optimality gap.

Neither the resolution-50 run nor the standalone float64 run established a successful 30-bus solution. Their retained histories are shorter than the original single run, so the data do not prove that resolution or precision cannot help. Likewise, the B resolution-40 continuation is not assigned a separate result here because this extraction did not identify a separately attributable final scientific log for that stage.

## What the quarter's results establish

**Feasibility is the main unresolved performance criterion.** The multi-seed study separates consistent 5-bus success from limited 9-bus success and repeated 14-bus non-attainment. The 30-bus study shows a large reduction in constraint error, but none of the listed runs attained 1e-4. Reporting objective convergence without residual would overstate the demonstrated result.

**Increasing search size did not consistently improve the recorded outcome.** Larger beams on 14-bus and higher resolution in the retained 30-bus experiment did not produce the best residuals. This observation supports attention to candidate acceptance, constraint handling, and refinement accuracy, but does not establish which mechanism caused stagnation.

**The feasibility-first configuration still includes an objective tradeoff.** Above its switching threshold, ranking uses residual squared plus a small weighted objective. With weight 1e-3, this is not strict lexicographic residual ranking: an objective difference of 1e-3 contributes 1e-6 to the score, while a residual of 1e-4 contributes only 1e-8. This arithmetic provides a plausible mechanism for objective pressure near the target. It is a configuration-level explanation to investigate, not a demonstrated cause of every observed plateau.

**Escape continuations provided limited additional gains.** A's second escape stage crossed below 0.01; C's did not. The escape runner combines wider selected-variable search bounds with a residual-focused TNC repair step, so improvements cannot be attributed to wider bounds alone. The observed gains did not remove the remaining feasibility gap.

**The evidence supports repeatability claims more strongly than causal claims.** Five fixed-configuration seeds per case provide a useful first reliability check. In contrast, the exploratory beam, precision, and 30-bus strategy runs changed several factors and used different iteration budgets. They establish achieved results and persistent limitations, not an unbiased ranking of individual algorithmic components.

## Reliability and limits of the quarterly evidence

All 15 benchmark runs and the automatic aggregation job completed successfully at the scheduler level. This means the jobs exited normally; it does not mean all 15 optimization runs converged. Checkpoint/restart support allowed runs to span the 24-hour allocation limit, and final compressed logs and CSVs preserve the reported observations.

Each case has only five seeds. A single success changes the measured rate by 20 percentage points; 5/5 does not establish universal success, and 0/5 does not establish impossibility. The 9-bus successful-run iteration median is based on one observation. A final median time-to-solution across all runs cannot be inferred from the successful-run medians alone.

The experiment did not establish a matched CPU-versus-GPU or classical-solver performance comparison. No speedup or quantum advantage is claimed. Comparisons across beam widths should account for wall time and per-iteration work before being interpreted as efficiency improvements.

For this report, archived gzip text and CSV were read directly. Historical values use recorded evaluation residuals rather than the logs' separately ranked “best objective” record. Full constraint feasibility, reference-model equivalence, and global optimality were not independently re-solved during report preparation. These limits qualify objective-quality claims but do not change the recorded benchmark success counts.

The remaining analytical uncertainty is whether the larger-case residual floors are driven principally by candidate scoring, refinement stopping tolerances, search-bound contraction, constraint scaling, or their interaction. The quarter's evidence identifies the repeated accuracy limitation but does not isolate its cause.

## Evidence files

- [Final multi-seed report](../multiseed_1e-4/REPORT.md), [15 seed records](../multiseed_1e-4/seed_results.csv), and [case summaries](../multiseed_1e-4/case_summary.csv).
- [Historical log extraction](historical_evidence.csv), with exact source path and same-iterate objective for every listed historical result.
- [Reproducible evidence extraction and CSV checks](extract_evidence.py); run with `python3 reports/2026_Q3/extract_evidence.py` from the repository root. This script uses only standard-library text/CSV readers.
- Algorithm evidence: `opf_beam_selection.py`, `slurm/opf_multiseed_runner.py`, and `slurm/opf30_escape_runner.py` in the repository root.

Exact-value tables are used for auditability. This report intentionally focuses on this quarter's results and interpretation; it does not add a next-quarter work plan.
