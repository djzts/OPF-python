## Table VIII update after the rerun

Table VIII now includes all five requested rows for each network. The archived source is
`E:/ZZQ_python_script/QHDOPT_IBM/QHDOPT_IBM/results/qlalm_3bus_r4_20261112/hybrid_table/TABLE_VIII.md`.
All ten rows were checked against the archived iterates. Cost gaps use separate numerical references for the two cases.
The new three-bus IBM run with TNC met the joint tolerances at round 14 and used 28 QPU seconds. In both cases the local and IBM TNC runs accepted identical points at each round. The figure overlays those runs and gives cost gaps for both cases. Its input is now `hardware_comparison_trajectories.csv`.

The notes below record the earlier revision.

# Hardware revision | 2026-11-16

The journal manuscript now covers voltage-reduced two- and three-bus quantum runs on IBM Marrakesh. Main source: `main.tex` and `hardware_section.tex`. The main four-panel figure is `Pictures/ibm_reduced_trajectories.pdf`. The full 25-round two-bus trajectory remains in `Pictures/ibm_full_trajectory.pdf`.

## Evidence

- Two buses: `hardware_evidence/plan.json` and `raw.json` contain the fixed-grid pilot. `adaptive_state.json` and `hardware_trajectories.csv` contain the adaptive runs. The coarse checkpoint is round 11, the coarse endpoint is round 25, and the refined endpoint is round 10.
- Three buses: the experiment archive is `E:/ZZQ_python_script/QHDOPT_IBM/QHDOPT_IBM/results/qlalm_3bus_r4_20261112`. The copied fixed-grid plan, raw counts, and results are in `hardware_evidence/` with the prefix `three_bus_`. The original exact hit set is in archive `round-2.json`. The plotting CSV `hardware_3bus_trajectory.csv` reads the 50 saved hardware rounds and the 33 saved local seed-42 rounds. Its columns report one-based round, original equality residual norm, original cost, maximum bound violation, shots, IBM-reported usage, and archived job ID where applicable.
- The best three-bus hardware equality residual was at round 44. The run ended at the 50-round cap. The round-50 candidate audit covers its 256 reconstructed grid points and reconstructed incumbent.
- The cited source for split-step evolution is Strang (1968). The earlier three-bus classical SB work is cited as the IEEE Quantum Week workshop presentation. The existing QHD, constrained QHD, and resource analysis references retain their distinct roles.

## Build and review

Run pdfLaTeX, BibTeX on `main`, then pdfLaTeX until references stabilize. The local main PDF uses IEEEtran and is 12 pages. The editable Word reading version uses a single-column layout. Run `python plot_hardware_trajectories.py` with Matplotlib to rebuild the hardware figure from the two CSVs.

Independent read-only review checked the revised hardware results against the archives and inspected the manuscript pages. The final text distinguishes best checkpoints from endpoints, includes the three-bus bound tolerance, and defines the markers and tolerance lines. The classical optimization runs and IBM jobs were not resubmitted.

The `hardware_preview*` files and `build_hardware_update.py` belong to the 2026-11-05 revision. The legacy script can overwrite `main.tex` and the two-bus artifacts. Use the current LaTeX entry point and figure script for this revision.

