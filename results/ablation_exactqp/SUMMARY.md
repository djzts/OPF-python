# Exact-QP proposal ablation

Completed 200/200 runs; 0 failed attempts.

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
| 2 | sb | on | 5/5 | 73 (73 -- 73) | 91 (91 -- 92) | 7.672e-07 (7.380e-07 -- 8.284e-07) | 1.024e-06 (1.002e-06 -- 1.635e-06) | -1.418e-04 (-8.067e-04 -- 4.530e-05) | 7.54 (7.512 -- 7.638) | 28.4 (27.98 -- 29.23) | -- |
| 2 | sb | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.4373 (0.4373 -- 0.4373) | 0.4373 (0.4373 -- 0.4373) | -12.47 (-12.47 -- -12.47) | 4.359 (4.297 -- 4.451) | 0 (0 -- 0) | -- |
| 2 | exact | on | 5/5 | 73 (73 -- 73) | 92 (92 -- 92) | 1.006e-06 (1.006e-06 -- 1.006e-06) | 1.006e-06 (1.006e-06 -- 1.007e-06) | -7.747e-05 (-7.890e-05 -- -7.652e-05) | 0.5677 (0.5505 -- 0.5743) | 15.12 (14.95 -- 15.4) | 9.573e-08 (9.549e-08 -- 9.727e-08) |
| 2 | exact | off | 5/5 | NR (63 -- NR) | NR (NR -- NR) | 1.432e-04 (2.538e-05 -- 2.293e-04) | 3.398e-04 (2.530e-04 -- 5.038e-04) | 0.2265 (0.1687 -- 0.3359) | 0.2495 (0.2474 -- 0.2507) | 0 (0 -- 0) | 8.980e-08 (8.526e-08 -- 9.619e-08) |
| 2 | snapped | on | 5/5 | 73 (73 -- 73) | 97 (91 -- 100) | 1.011e-06 (1.007e-06 -- 1.023e-06) | 1.157e-06 (1.022e-06 -- 1.369e-06) | -5.483e-05 (-3.799e-04 -- 3.646e-04) | 0.5776 (0.5594 -- 0.5929) | 30.31 (29.8 -- 30.86) | 9.529e-08 (8.334e-08 -- 9.807e-08) |
| 2 | snapped | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 3.912e-04 (2.943e-04 -- 3.912e-04) | 4.017e-04 (4.017e-04 -- 4.719e-04) | 0.1291 (0.1035 -- 0.1291) | 0.2418 (0.238 -- 0.247) | 0 (0 -- 0) | 9.953e-08 (9.856e-08 -- 9.968e-08) |
| 2 | exact_perturbed | on | 5/5 | 73 (73 -- 73) | 92 (92 -- 92) | 1.006e-06 (1.006e-06 -- 1.006e-06) | 1.006e-06 (1.006e-06 -- 1.007e-06) | -7.747e-05 (-7.890e-05 -- -7.652e-05) | 0.569 (0.5684 -- 0.572) | 15.12 (14.95 -- 15.4) | 9.573e-08 (9.549e-08 -- 9.727e-08) |
| 2 | exact_perturbed | off | 5/5 | NR (63 -- NR) | NR (NR -- NR) | 1.433e-04 (3.467e-05 -- 2.294e-04) | 3.398e-04 (2.530e-04 -- 5.038e-04) | 0.2265 (0.1687 -- 0.3359) | 0.2511 (0.2472 -- 0.2548) | 0 (0 -- 0) | 9.433e-08 (8.921e-08 -- 9.818e-08) |
| 3 | sb | on | 5/5 | 76 (75 -- 88) | 93 (89 -- 141) | 5.123e-07 (4.261e-07 -- 9.431e-07) | 1.560e-06 (1.418e-06 -- 2.589e-06) | -3.799e-05 (-0.001259 -- 2.650e-04) | 32.93 (30.97 -- 33.82) | 62.89 (60.75 -- 65.97) | -- |
| 3 | sb | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.126 (0.001272 -- 0.1269) | 0.126 (0.001295 -- 0.1269) | 164.8 (7.374 -- 165.2) | 6.805 (6.635 -- 32.65) | 0 (0 -- 0) | -- |
| 3 | exact | on | 5/5 | 75 (75 -- 89) | 94 (93 -- 110) | 1.001e-06 (1.001e-06 -- 1.006e-06) | 1.004e-06 (1.001e-06 -- 1.495e-06) | 2.259e-05 (-8.601e-05 -- 4.889e-04) | 1.736 (1.708 -- 1.751) | 20.31 (16.62 -- 22.5) | 9.781e-08 (9.211e-08 -- 9.886e-08) |
| 3 | exact | off | 5/5 | NR (73 -- NR) | NR (NR -- NR) | 1.393e-04 (4.454e-05 -- 2.984e-04) | 7.852e-04 (6.112e-04 -- 9.991e-04) | 3.487 (3.264 -- 3.565) | 0.8395 (0.827 -- 0.8508) | 0 (0 -- 0) | 9.833e-08 (9.692e-08 -- 9.948e-08) |
| 3 | snapped | on | 5/5 | 76 (75 -- 89) | 112 (94 -- 151) | 1.057e-06 (1.028e-06 -- 1.194e-06) | 1.875e-06 (1.187e-06 -- 3.338e-06) | -3.376e-04 (-4.710e-04 -- 4.803e-04) | 1.748 (1.745 -- 1.756) | 52.28 (45.73 -- 57.14) | 9.885e-08 (9.852e-08 -- 9.975e-08) |
| 3 | snapped | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 7.737e-04 (6.872e-04 -- 9.772e-04) | 0.001318 (8.016e-04 -- 0.001462) | 0.2154 (0.1508 -- 2.509) | 0.8476 (0.8411 -- 0.8761) | 0 (0 -- 0) | 9.965e-08 (9.844e-08 -- 9.989e-08) |
| 3 | exact_perturbed | on | 5/5 | 75 (75 -- 89) | 94 (93 -- 110) | 1.001e-06 (1.001e-06 -- 1.006e-06) | 1.004e-06 (1.001e-06 -- 1.495e-06) | 2.259e-05 (-8.601e-05 -- 4.889e-04) | 1.698 (1.692 -- 1.716) | 20.31 (16.62 -- 22.5) | 9.781e-08 (9.211e-08 -- 9.886e-08) |
| 3 | exact_perturbed | off | 5/5 | NR (71 -- NR) | NR (NR -- NR) | 1.393e-04 (9.274e-05 -- 2.970e-04) | 7.388e-04 (3.522e-04 -- 8.540e-04) | 3.341 (2.992 -- 3.565) | 0.8481 (0.8282 -- 0.861) | 0 (0 -- 0) | 9.932e-08 (9.605e-08 -- 9.958e-08) |
| 5 | sb | on | 5/5 | 114 (76 -- 199) | 222 (176 -- 285) | 2.772e-06 (1.992e-06 -- 3.088e-06) | 5.346e-06 (3.122e-06 -- 1.827e-05) | 0.004359 (0.002461 -- 0.007462) | 89.81 (87.78 -- 90.46) | 212.8 (196.5 -- 228.9) | -- |
| 5 | sb | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 1.806 (1.285 -- 6.066) | 1.806 (1.285 -- 6.066) | 30.49 (-54.27 -- 65.22) | 12.38 (12.19 -- 12.62) | 0 (0 -- 0) | -- |
| 5 | exact | on | 5/5 | 103 (80 -- 103) | 129 (97 -- 129) | 1.001e-06 (1.001e-06 -- 1.002e-06) | 1.002e-06 (1.001e-06 -- 1.149e-06) | 3.278e-04 (2.215e-04 -- 8.297e-04) | 5.202 (5.196 -- 5.278) | 44.45 (39.62 -- 45.97) | 9.669e-08 (8.227e-08 -- 9.915e-08) |
| 5 | exact | off | 5/5 | NR (118 -- NR) | NR (190 -- NR) | 1.863e-04 (1.027e-06 -- 5.926e-04) | 7.223e-04 (1.224e-06 -- 0.00137) | 0.1249 (8.915e-04 -- 0.2806) | 2.461 (2.284 -- 2.535) | 0 (0 -- 0) | 9.517e-08 (8.933e-08 -- 9.866e-08) |
| 5 | snapped | on | 5/5 | 104 (79 -- 148) | 225 (195 -- 267) | 2.725e-06 (2.531e-06 -- 3.556e-06) | 5.677e-06 (3.857e-06 -- 1.057e-05) | -7.651e-05 (-7.749e-04 -- 1.884e-04) | 5.233 (5.215 -- 5.279) | 202.5 (197.2 -- 218.9) | 9.854e-08 (9.225e-08 -- 9.940e-08) |
| 5 | snapped | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.06204 (0.01225 -- 0.2433) | 0.06208 (0.01379 -- 0.2434) | 0.2794 (0.02019 -- 0.4979) | 2.477 (2.449 -- 2.526) | 0 (0 -- 0) | 9.464e-08 (7.783e-08 -- 9.992e-08) |
| 5 | exact_perturbed | on | 5/5 | 103 (80 -- 103) | 129 (97 -- 129) | 1.001e-06 (1.001e-06 -- 1.002e-06) | 1.002e-06 (1.001e-06 -- 1.149e-06) | 3.278e-04 (2.215e-04 -- 8.297e-04) | 5.214 (5.041 -- 5.275) | 44.45 (39.62 -- 45.97) | 9.669e-08 (8.227e-08 -- 9.915e-08) |
| 5 | exact_perturbed | off | 5/5 | 516 (93 -- NR) | NR (293 -- NR) | 9.197e-05 (1.001e-06 -- 6.088e-04) | 7.223e-04 (1.056e-06 -- 0.001276) | 0.1164 (2.682e-04 -- 0.2806) | 2.471 (2.349 -- 2.54) | 0 (0 -- 0) | 9.674e-08 (9.097e-08 -- 9.813e-08) |
| 9 | sb | on | 5/5 | 179 (162 -- 221) | 213 (180 -- 425) | 6.671e-06 (5.494e-06 -- 7.562e-06) | 8.870e-06 (6.512e-06 -- 2.162e-05) | 0.01062 (0.006871 -- 0.01372) | 160.7 (157.2 -- 171.2) | 195.9 (186.1 -- 240.9) | -- |
| 9 | sb | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.2492 (0.1218 -- 0.5657) | 0.2492 (0.1219 -- 0.5657) | -12.06 (-73.95 -- 2.783) | 21.98 (21.72 -- 22.11) | 0 (0 -- 0) | -- |
| 9 | exact | on | 5/5 | 183 (135 -- 207) | NR (NR -- NR) | 1.099e-05 (1.029e-05 -- 1.248e-05) | 1.280e-05 (1.171e-05 -- 1.413e-05) | 0.01886 (0.01438 -- 0.02677) | 9.025 (8.954 -- 9.233) | 50.06 (43.06 -- 69.15) | 9.567e-08 (7.530e-08 -- 9.964e-08) |
| 9 | exact | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 2.942e-04 (2.419e-04 -- 6.453e-04) | 3.031e-04 (2.510e-04 -- 6.453e-04) | 0.3136 (0.2172 -- 0.4289) | 4.535 (4.461 -- 4.737) | 0 (0 -- 0) | 9.860e-08 (8.951e-08 -- 9.997e-08) |
| 9 | snapped | on | 5/5 | 182 (174 -- 185) | 183 (175 -- 187) | 6.044e-06 (4.230e-06 -- 7.011e-06) | 8.764e-06 (6.411e-06 -- 9.673e-06) | 0.01155 (0.009099 -- 0.01317) | 9.142 (8.869 -- 9.245) | 167.2 (162.1 -- 170) | 9.723e-08 (9.283e-08 -- 9.962e-08) |
| 9 | snapped | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.001581 (0.001485 -- 0.001748) | 0.002742 (0.001721 -- 0.003174) | 0.1104 (0.06156 -- 0.1838) | 4.708 (4.669 -- 4.733) | 0 (0 -- 0) | 9.577e-08 (8.610e-08 -- 9.954e-08) |
| 9 | exact_perturbed | on | 5/5 | 183 (135 -- 207) | NR (NR -- NR) | 1.099e-05 (1.029e-05 -- 1.248e-05) | 1.280e-05 (1.171e-05 -- 1.413e-05) | 0.01886 (0.01438 -- 0.02677) | 9.082 (8.867 -- 9.25) | 50.06 (43.06 -- 69.15) | 9.567e-08 (7.530e-08 -- 9.964e-08) |
| 9 | exact_perturbed | off | 5/5 | NR (289 -- NR) | NR (403 -- NR) | 3.180e-04 (1.518e-06 -- 6.754e-04) | 3.266e-04 (1.629e-06 -- 6.754e-04) | 0.3345 (0.07243 -- 0.4325) | 4.627 (4.413 -- 4.664) | 0 (0 -- 0) | 9.993e-08 (9.671e-08 -- 9.997e-08) |
| 14 | sb | on | 5/5 | 179 (178 -- 203) | NR (215 -- NR) | 1.165e-05 (8.687e-06 -- 1.278e-05) | 1.363e-05 (1.108e-05 -- 2.165e-05) | 0.00201 (0.001751 -- 0.003986) | 448.1 (447.5 -- 454.3) | 227.5 (218.3 -- 241.4) | -- |
| 14 | sb | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 3.017 (1.516 -- 3.832) | 3.017 (1.516 -- 3.832) | 72.1 (-3.085 -- 154.5) | 65.08 (63.78 -- 65.13) | 0 (0 -- 0) | -- |
| 14 | exact | on | 5/5 | 179 (131 -- 199) | NR (178 -- NR) | 1.061e-05 (9.369e-06 -- 1.414e-05) | 1.071e-05 (9.429e-06 -- 1.426e-05) | 0.002726 (0.001822 -- 0.0119) | 31.18 (30.23 -- 31.77) | 138.4 (92.14 -- 168.6) | 9.786e-08 (9.392e-08 -- 9.939e-08) |
| 14 | exact | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.1117 (4.953e-04 -- 0.1191) | 0.1117 (0.002816 -- 0.1191) | -29.99 (-32.63 -- 3.472) | 18.04 (17.51 -- 18.32) | 0 (0 -- 0) | 9.972e-08 (9.843e-08 -- 9.999e-08) |
| 14 | snapped | on | 5/5 | 182 (176 -- 188) | NR (NR -- NR) | 1.122e-05 (1.016e-05 -- 1.289e-05) | 1.359e-05 (1.215e-05 -- 2.516e-05) | 0.002468 (0.002154 -- 0.004827) | 31.32 (30.7 -- 31.82) | 204.6 (177.1 -- 223.4) | 9.766e-08 (9.509e-08 -- 9.976e-08) |
| 14 | snapped | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.1094 (0.009916 -- 0.1303) | 0.1094 (0.00995 -- 0.1303) | -28.37 (-29.15 -- 4.637) | 18.29 (17.79 -- 18.35) | 0 (0 -- 0) | 9.708e-08 (8.963e-08 -- 9.853e-08) |
| 14 | exact_perturbed | on | 5/5 | 179 (131 -- 199) | NR (178 -- NR) | 1.061e-05 (9.369e-06 -- 1.414e-05) | 1.071e-05 (9.429e-06 -- 1.426e-05) | 0.002726 (0.001822 -- 0.0119) | 30.85 (30.8 -- 31.55) | 138.4 (92.14 -- 168.6) | 9.786e-08 (9.392e-08 -- 9.939e-08) |
| 14 | exact_perturbed | off | 5/5 | NR (NR -- NR) | NR (NR -- NR) | 0.1131 (5.149e-04 -- 0.1191) | 0.1131 (0.002863 -- 0.1191) | -31.12 (-32.63 -- 2.736) | 17.59 (17.39 -- 18.29) | 0 (0 -- 0) | 9.990e-08 (9.943e-08 -- 9.999e-08) |

## Paired comparisons with SB

Differences below use the same initial point; ratios are comparator/SB (values above one favor SB for residual and time). These are descriptive results from five starts, without a significance or speedup claim.
- 2-bus, refine on, exact, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.312; final_r2 ratio 0.9824; seconds_per_round ratio 0.07464; tnc_nfev_per_round ratio 0.5269; gap difference +6.306e-05 percentage points.
- 2-bus, refine on, snapped, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.324; final_r2 ratio 1.118; seconds_per_round ratio 0.07607; tnc_nfev_per_round ratio 1.056; gap difference +0.0001249 percentage points.
- 2-bus, refine on, exact_perturbed, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.312; final_r2 ratio 0.9824; seconds_per_round ratio 0.07567; tnc_nfev_per_round ratio 0.5269; gap difference +6.306e-05 percentage points.
- 2-bus, refine off, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.0003276; final_r2 ratio 0.0007771; seconds_per_round ratio 0.05735; gap difference +12.7 percentage points.
- 2-bus, refine off, snapped, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.0008946; final_r2 ratio 0.0009186; seconds_per_round ratio 0.05531; gap difference +12.6 percentage points.
- 2-bus, refine off, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.0003278; final_r2 ratio 0.0007771; seconds_per_round ratio 0.05747; gap difference +12.7 percentage points.
- 3-bus, refine on, exact, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.955; final_r2 ratio 0.6435; seconds_per_round ratio 0.05294; tnc_nfev_per_round ratio 0.3183; gap difference +7.265e-05 percentage points.
- 3-bus, refine on, snapped, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 2.224; final_r2 ratio 1.323; seconds_per_round ratio 0.05319; tnc_nfev_per_round ratio 0.8215; gap difference -0.0001477 percentage points.
- 3-bus, refine on, exact_perturbed, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.955; final_r2 ratio 0.6435; seconds_per_round ratio 0.05211; tnc_nfev_per_round ratio 0.3183; gap difference +7.265e-05 percentage points.
- 3-bus, refine off, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.001106; final_r2 ratio 0.006233; seconds_per_round ratio 0.1235; gap difference -161.2 percentage points.
- 3-bus, refine off, snapped, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.006883; final_r2 ratio 0.01152; seconds_per_round ratio 0.1268; gap difference -162.3 percentage points.
- 3-bus, refine off, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.001987; final_r2 ratio 0.006233; seconds_per_round ratio 0.1249; gap difference -161.2 percentage points.
- 5-bus, refine on, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.3615; final_r2 ratio 0.1874; seconds_per_round ratio 0.05822; tnc_nfev_per_round ratio 0.2017; gap difference -0.004031 percentage points.
- 5-bus, refine on, snapped, 5 pairs: SB has lower best r2 in 4/5 pairs (0 ties); best_r2 ratio 1.136; final_r2 ratio 0.8668; seconds_per_round ratio 0.05827; tnc_nfev_per_round ratio 1.016; gap difference -0.005133 percentage points.
- 5-bus, refine on, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.3615; final_r2 ratio 0.1874; seconds_per_round ratio 0.05805; tnc_nfev_per_round ratio 0.2017; gap difference -0.004031 percentage points.
- 5-bus, refine off, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.0001294; final_r2 ratio 0.0002957; seconds_per_round ratio 0.2005; gap difference -30.49 percentage points.
- 5-bus, refine off, snapped, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.03188; final_r2 ratio 0.03188; seconds_per_round ratio 0.2002; gap difference -30.22 percentage points.
- 5-bus, refine off, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 7.154e-05; final_r2 ratio 0.0002957; seconds_per_round ratio 0.2013; gap difference -30.49 percentage points.
- 9-bus, refine on, exact, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.691; final_r2 ratio 1.435; seconds_per_round ratio 0.0558; tnc_nfev_per_round ratio 0.2691; gap difference +0.009344 percentage points.
- 9-bus, refine on, snapped, 5 pairs: SB has lower best r2 in 1/5 pairs (0 ties); best_r2 ratio 0.906; final_r2 ratio 0.988; seconds_per_round ratio 0.05715; tnc_nfev_per_round ratio 0.8276; gap difference +0.000782 percentage points.
- 9-bus, refine on, exact_perturbed, 5 pairs: SB has lower best r2 in 5/5 pairs (0 ties); best_r2 ratio 1.691; final_r2 ratio 1.435; seconds_per_round ratio 0.05611; tnc_nfev_per_round ratio 0.2691; gap difference +0.009344 percentage points.
- 9-bus, refine off, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.002135; final_r2 ratio 0.002135; seconds_per_round ratio 0.2081; gap difference +12.41 percentage points.
- 9-bus, refine off, snapped, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.007014; final_r2 ratio 0.009416; seconds_per_round ratio 0.2149; gap difference +12.12 percentage points.
- 9-bus, refine off, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.002218; final_r2 ratio 0.002218; seconds_per_round ratio 0.2098; gap difference +12.42 percentage points.
- 14-bus, refine on, exact, 5 pairs: SB has lower best r2 in 2/5 pairs (0 ties); best_r2 ratio 0.9313; final_r2 ratio 0.6918; seconds_per_round ratio 0.06968; tnc_nfev_per_round ratio 0.634; gap difference -1.406e-05 percentage points.
- 14-bus, refine on, snapped, 5 pairs: SB has lower best r2 in 2/5 pairs (0 ties); best_r2 ratio 0.9951; final_r2 ratio 1.13; seconds_per_round ratio 0.06999; tnc_nfev_per_round ratio 0.8601; gap difference +0.0004585 percentage points.
- 14-bus, refine on, exact_perturbed, 5 pairs: SB has lower best r2 in 2/5 pairs (0 ties); best_r2 ratio 0.9313; final_r2 ratio 0.6918; seconds_per_round ratio 0.0689; tnc_nfev_per_round ratio 0.634; gap difference -1.406e-05 percentage points.
- 14-bus, refine off, exact, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.03109; final_r2 ratio 0.03109; seconds_per_round ratio 0.2769; gap difference -90.38 percentage points.
- 14-bus, refine off, snapped, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.03112; final_r2 ratio 0.03112; seconds_per_round ratio 0.281; gap difference -100.5 percentage points.
- 14-bus, refine off, exact_perturbed, 5 pairs: SB has lower best r2 in 0/5 pairs (0 ties); best_r2 ratio 0.03358; final_r2 ratio 0.03358; seconds_per_round ratio 0.2721; gap difference -90.79 percentage points.

## Interpretation

The table compares numerical L-BFGS-B solutions of the same surrogate with sampled proposals; a small surrogate objective alone does not guarantee a smaller original nonlinear residual. Linearization error and residual-based ranking can therefore change which proposal is useful. Snapping isolates grid resolution, and exact_perturbed adds the prescribed eight ±one-cell coordinate perturbations to the continuous solution before the unchanged ranking. Refinement on/off shows how much of the observed result depends on TNC. These mechanisms are hypotheses; differences alone do not establish causation.

L-BFGS-B is labeled exact by the requested CLI convention. Its PG KKT residual and termination status are retained; large residuals prevent interpreting it as a certified exact-QP comparator. No parameters were adjusted to conceal such rounds.

The user approved a uniform PG KKT <=1e-7 acceptance gate after the attachment-only tolerance stopped early with residuals near 0.003. Failed accuracy checks continue the same QP with an anchored, algebraically identical objective and ftol=0, up to four continuations. If still insufficient, user-approved diagonal variable equilibration z=anchor+S*w continues L-BFGS-B over exactly transformed bounds; acceptance remains in the original z coordinates. This conditional fallback leaves already accepted solves unchanged. All attempts are recorded. Preliminary attachment-tolerance runs and failed validation attempts are preserved separately and excluded from this matrix. Only inner numerical accuracy changes; outer-loop and TNC settings do not.

## Anomalies

- runs/14bus/exact_off/init_0/result.json: 141 unsuccessful QP terminations
- runs/14bus/exact_off/init_1/result.json: 14 unsuccessful QP terminations
- runs/14bus/exact_off/init_2/result.json: 197 unsuccessful QP terminations
- runs/14bus/exact_off/init_3/result.json: 26 unsuccessful QP terminations
- runs/14bus/exact_off/init_4/result.json: 185 unsuccessful QP terminations
- runs/14bus/exact_on/init_0/result.json: 205 unsuccessful QP terminations
- runs/14bus/exact_on/init_1/result.json: 65 unsuccessful QP terminations
- runs/14bus/exact_on/init_2/result.json: 54 unsuccessful QP terminations
- runs/14bus/exact_on/init_3/result.json: 57 unsuccessful QP terminations
- runs/14bus/exact_on/init_4/result.json: 47 unsuccessful QP terminations
- runs/14bus/exact_perturbed_off/init_0/result.json: 141 unsuccessful QP terminations
- runs/14bus/exact_perturbed_off/init_1/result.json: 17 unsuccessful QP terminations
- runs/14bus/exact_perturbed_off/init_2/result.json: 139 unsuccessful QP terminations
- runs/14bus/exact_perturbed_off/init_3/result.json: 133 unsuccessful QP terminations
- runs/14bus/exact_perturbed_off/init_4/result.json: 159 unsuccessful QP terminations
- runs/14bus/exact_perturbed_on/init_0/result.json: 205 unsuccessful QP terminations
- runs/14bus/exact_perturbed_on/init_1/result.json: 65 unsuccessful QP terminations
- runs/14bus/exact_perturbed_on/init_2/result.json: 54 unsuccessful QP terminations
- runs/14bus/exact_perturbed_on/init_3/result.json: 57 unsuccessful QP terminations
- runs/14bus/exact_perturbed_on/init_4/result.json: 47 unsuccessful QP terminations
- runs/14bus/snapped_off/init_0/result.json: 4 unsuccessful QP terminations
- runs/14bus/snapped_off/init_2/result.json: 3 unsuccessful QP terminations
- runs/14bus/snapped_off/init_3/result.json: 1 unsuccessful QP terminations
- runs/14bus/snapped_off/init_4/result.json: 36 unsuccessful QP terminations
- runs/14bus/snapped_on/init_0/result.json: 53 unsuccessful QP terminations
- runs/14bus/snapped_on/init_1/result.json: 56 unsuccessful QP terminations
- runs/14bus/snapped_on/init_2/result.json: 528 unsuccessful QP terminations
- runs/14bus/snapped_on/init_3/result.json: 58 unsuccessful QP terminations
- runs/14bus/snapped_on/init_4/result.json: 47 unsuccessful QP terminations
- runs/2bus/exact_off/init_0/result.json: 7 unsuccessful QP terminations
- runs/2bus/exact_off/init_1/result.json: 13 unsuccessful QP terminations
- runs/2bus/exact_off/init_2/result.json: 2 unsuccessful QP terminations
- runs/2bus/exact_off/init_2/result.json: final r2=5.038e-04, best=3.438e-05
- runs/2bus/exact_off/init_3/result.json: 7 unsuccessful QP terminations
- runs/2bus/exact_off/init_3/result.json: final r2=4.936e-04, best=2.538e-05
- runs/2bus/exact_off/init_4/result.json: 12 unsuccessful QP terminations
- runs/2bus/exact_on/init_2/result.json: 2 unsuccessful QP terminations
- runs/2bus/exact_on/init_4/result.json: 2 unsuccessful QP terminations
- runs/2bus/exact_perturbed_off/init_0/result.json: 6 unsuccessful QP terminations
- runs/2bus/exact_perturbed_off/init_1/result.json: 7 unsuccessful QP terminations
- runs/2bus/exact_perturbed_off/init_2/result.json: 11 unsuccessful QP terminations
- runs/2bus/exact_perturbed_off/init_2/result.json: final r2=5.038e-04, best=3.732e-05
- runs/2bus/exact_perturbed_off/init_3/result.json: 4 unsuccessful QP terminations
- runs/2bus/exact_perturbed_off/init_3/result.json: final r2=4.936e-04, best=3.467e-05
- runs/2bus/exact_perturbed_off/init_4/result.json: 8 unsuccessful QP terminations
- runs/2bus/exact_perturbed_on/init_2/result.json: 2 unsuccessful QP terminations
- runs/2bus/exact_perturbed_on/init_4/result.json: 2 unsuccessful QP terminations
- runs/3bus/exact_off/init_0/result.json: 10 unsuccessful QP terminations
- runs/3bus/exact_off/init_1/result.json: 9 unsuccessful QP terminations
- runs/3bus/exact_off/init_2/result.json: 2 unsuccessful QP terminations
- runs/3bus/exact_off/init_2/result.json: final r2=6.112e-04, best=4.454e-05
- runs/3bus/exact_off/init_3/result.json: 13 unsuccessful QP terminations
- runs/3bus/exact_off/init_4/result.json: 14 unsuccessful QP terminations
- runs/3bus/exact_perturbed_off/init_0/result.json: 10 unsuccessful QP terminations
- runs/3bus/exact_perturbed_off/init_1/result.json: 9 unsuccessful QP terminations
- runs/3bus/exact_perturbed_off/init_2/result.json: 4 unsuccessful QP terminations
- runs/3bus/exact_perturbed_off/init_3/result.json: 9 unsuccessful QP terminations
- runs/3bus/exact_perturbed_off/init_4/result.json: 13 unsuccessful QP terminations
- runs/3bus/snapped_off/init_1/result.json: 1 unsuccessful QP terminations
- runs/3bus/snapped_on/init_3/result.json: 1 unsuccessful QP terminations
- runs/5bus/exact_off/init_0/result.json: 106 unsuccessful QP terminations
- runs/5bus/exact_off/init_1/result.json: 182 unsuccessful QP terminations
- runs/5bus/exact_off/init_2/result.json: 44 unsuccessful QP terminations
- runs/5bus/exact_off/init_3/result.json: 124 unsuccessful QP terminations
- runs/5bus/exact_off/init_4/result.json: 107 unsuccessful QP terminations
- runs/5bus/exact_on/init_0/result.json: 79 unsuccessful QP terminations
- runs/5bus/exact_on/init_1/result.json: 61 unsuccessful QP terminations
- runs/5bus/exact_on/init_2/result.json: 90 unsuccessful QP terminations
- runs/5bus/exact_on/init_3/result.json: 108 unsuccessful QP terminations
- runs/5bus/exact_on/init_4/result.json: 90 unsuccessful QP terminations
- runs/5bus/exact_perturbed_off/init_0/result.json: 106 unsuccessful QP terminations
- runs/5bus/exact_perturbed_off/init_1/result.json: 161 unsuccessful QP terminations
- runs/5bus/exact_perturbed_off/init_2/result.json: 41 unsuccessful QP terminations
- runs/5bus/exact_perturbed_off/init_2/result.json: final r2=1.276e-03, best=9.197e-05
- runs/5bus/exact_perturbed_off/init_3/result.json: 145 unsuccessful QP terminations
- runs/5bus/exact_perturbed_off/init_4/result.json: 102 unsuccessful QP terminations
- runs/5bus/exact_perturbed_on/init_0/result.json: 79 unsuccessful QP terminations
- runs/5bus/exact_perturbed_on/init_1/result.json: 61 unsuccessful QP terminations
- runs/5bus/exact_perturbed_on/init_2/result.json: 90 unsuccessful QP terminations
- runs/5bus/exact_perturbed_on/init_3/result.json: 108 unsuccessful QP terminations
- runs/5bus/exact_perturbed_on/init_4/result.json: 90 unsuccessful QP terminations
- runs/5bus/snapped_off/init_0/result.json: 183 unsuccessful QP terminations
- runs/5bus/snapped_off/init_1/result.json: 152 unsuccessful QP terminations
- runs/5bus/snapped_off/init_2/result.json: 158 unsuccessful QP terminations
- runs/5bus/snapped_off/init_3/result.json: 80 unsuccessful QP terminations
- runs/5bus/snapped_off/init_4/result.json: 175 unsuccessful QP terminations
- runs/5bus/snapped_on/init_0/result.json: 366 unsuccessful QP terminations
- runs/5bus/snapped_on/init_1/result.json: 280 unsuccessful QP terminations
- runs/5bus/snapped_on/init_2/result.json: 231 unsuccessful QP terminations
- runs/5bus/snapped_on/init_3/result.json: 313 unsuccessful QP terminations
- runs/5bus/snapped_on/init_4/result.json: 504 unsuccessful QP terminations
- runs/9bus/exact_off/init_0/result.json: 194 unsuccessful QP terminations
- runs/9bus/exact_off/init_1/result.json: 83 unsuccessful QP terminations
- runs/9bus/exact_off/init_2/result.json: 38 unsuccessful QP terminations
- runs/9bus/exact_off/init_3/result.json: 70 unsuccessful QP terminations
- runs/9bus/exact_off/init_4/result.json: 182 unsuccessful QP terminations
- runs/9bus/exact_on/init_0/result.json: 42 unsuccessful QP terminations
- runs/9bus/exact_on/init_1/result.json: 47 unsuccessful QP terminations
- runs/9bus/exact_on/init_2/result.json: 89 unsuccessful QP terminations
- runs/9bus/exact_on/init_3/result.json: 55 unsuccessful QP terminations
- runs/9bus/exact_on/init_4/result.json: 74 unsuccessful QP terminations
- runs/9bus/exact_perturbed_off/init_0/result.json: 172 unsuccessful QP terminations
- runs/9bus/exact_perturbed_off/init_1/result.json: 84 unsuccessful QP terminations
- runs/9bus/exact_perturbed_off/init_2/result.json: 18 unsuccessful QP terminations
- runs/9bus/exact_perturbed_off/init_3/result.json: 167 unsuccessful QP terminations
- runs/9bus/exact_perturbed_off/init_4/result.json: 198 unsuccessful QP terminations
- runs/9bus/exact_perturbed_on/init_0/result.json: 42 unsuccessful QP terminations
- runs/9bus/exact_perturbed_on/init_1/result.json: 47 unsuccessful QP terminations
- runs/9bus/exact_perturbed_on/init_2/result.json: 89 unsuccessful QP terminations
- runs/9bus/exact_perturbed_on/init_3/result.json: 55 unsuccessful QP terminations
- runs/9bus/exact_perturbed_on/init_4/result.json: 74 unsuccessful QP terminations
- runs/9bus/snapped_off/init_0/result.json: 79 unsuccessful QP terminations
- runs/9bus/snapped_off/init_1/result.json: 92 unsuccessful QP terminations
- runs/9bus/snapped_off/init_2/result.json: 88 unsuccessful QP terminations
- runs/9bus/snapped_off/init_3/result.json: 120 unsuccessful QP terminations
- runs/9bus/snapped_off/init_4/result.json: 152 unsuccessful QP terminations
- runs/9bus/snapped_on/init_0/result.json: 30 unsuccessful QP terminations
- runs/9bus/snapped_on/init_1/result.json: 32 unsuccessful QP terminations
- runs/9bus/snapped_on/init_2/result.json: 21 unsuccessful QP terminations
- runs/9bus/snapped_on/init_3/result.json: 27 unsuccessful QP terminations
- runs/9bus/snapped_on/init_4/result.json: 19 unsuccessful QP terminations

Artifacts: `reports/20261126_033622_408870`. Full histories and checkpoints remain under `runs/`.

## Additional stored references from the IBM repository

# Stored reference comparisons

The primary reference JSON records case_data comparisons. Additional 2/3-bus stored references exist in the IBM repository; their saved full vectors were independently re-evaluated on the current native rectangular model. The IPOPT cost-gap denominator is unchanged.

| Bus | IPOPT cost | Existing stored cost | IPOPT minus stored | Stored-vector native r2 |
|---|---:|---:|---:|---:|
| 2 | 0.609639734673288 | 0.609639734673289 | -3.330669e-16 | 1.348e-15 |
| 3 | 0.531710655973438 | 0.531710655972517 | +9.208190e-13 | 3.110e-13 |
| 5 | 9.19504654127511 | 9.19504654 | +1.275113e-09 | rounded table only |
| 9 | 4.09813221882837 | 4.09813222 | -1.171630e-09 | rounded table only |
| 14 | 4.87528804329481 | 4.87526215 | +2.589329e-05 | rounded table only |

Sources:
- 2-bus: `E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results\qlalm_local_20261102\reference_validation.json`
- 3-bus: `E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results\qlalm_3bus_r4_20261112\hybrid_table\reference.json`
- 5-bus: `case_data/5bus-answer.txt`
- 9-bus: `case_data/9bus-answer.txt`
- 14-bus: `case_data/14bus-answer.txt`
