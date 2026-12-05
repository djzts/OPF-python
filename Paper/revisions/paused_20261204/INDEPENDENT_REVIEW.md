# Independent hardware-section review

Scope: read-only review of main.tex hardware integration, hardware_section.tex, build_hardware_update.py, both actual PNG trajectory figures, the five specified evidence JSON files, and qlalm_local_experiment.py / qlalm_ibm_adaptive.py. Only this review file was written. No full manuscript PDF was available; this is neither PDF layout approval nor a literature-validation review.

## Conclusion

No blocking scientific issue identified within this scope. Claims are appropriately limited to the recorded two-bus experiment.

## Located checks

- main.tex:512–516 / hardware_section.tex, compact realization: bounded classical conditional quadratic minimization is explicitly distinguished from nonlinear TNC. The four qubits encode only two voltage coordinates. The window is correctly described as TOTAL width; the first recorded intervals have width 0.2. Fixed multiplier/penalty parameters, incumbent inclusion, eight samples, separate accepted trajectories, and dense classical unitary construction agree with the inspected implementation.
- main.tex:519–534, sampling table: raw ordered shots independently give 249/1024, 58/1024, and 60/1024 minimum hits. Ideal probabilities and Wilson endpoints agree with plan/metrics. Statistical language restricts inference to the initial grid and within-job counts and discloses unmatched depths.
- main.tex:541–567, outcomes: stored histories confirm round 11 minimizes both coarse residual and absolute reference-cost gap; coarse ends at round 25 with regression. Refined/control endpoints occur at round 10, with cumulative TNC evaluations 747/764/810. Joint tolerances, percent conversion, and zero bound violation are consistent. The reference is explicitly numerical rather than globally certified. Retrospective selection is disclosed prominently, avoiding selective-convergence claims.
- main.tex:570–572: 25 recorded jobs sum to 49 QPU usage seconds. Runtime exclusions and exponential classical preparation costs are explicit, and no three-bus hardware boundary or quantum advantage is asserted.
- build_hardware_update.py / PNGs: plotted values are direct paired history entries, with no smoothing or best-so-far transformation. Checkpoint truncation and full-trace regression are represented. The full plot appears to clip the upper portion of panel titles at the top image edge; regenerate with extra top padding or a tight bounding box and visually recheck this minor presentation issue before delivery. The checkpoint plot is legible.
- main.tex bibliography tail is byte-for-text identical to the original from the bibliography-style command onward. No reference edits were made by this reviewer; bibliography-file integrity and citation correctness were not independently audited.

## Delivery caveat

The manuscript references the full trajectory as supplementary material. Ensure both full-trajectory figure and machine-readable table accompany the delivery. Full compiled-PDF layout review remains outstanding because the original assets were unavailable during this review.

## Addendum: available full-manuscript renders

Inspected actual full_renders/page_11.png through page_14.png and the corrected Pictures/ibm_full_trajectory.png. This supersedes the earlier lack of any full-manuscript render access, but does not constitute review of pages 1–10.

- Hardware prose, Table VII (initial sampling), Fig. 4 (checkpoint trajectory), and Table VIII (paired outcomes) are readable and consistent with the checked evidence. Their displayed numeric precision and percentage units agree with the source and recorded results.
- The revised full-trajectory PNG has complete panel titles, unobstructed legend, and legible axes; the earlier clipping finding is resolved.
- main.tex:29 abstract and :598 conclusion consistently distinguish the reduced hardware experiment, the retrospective coarse checkpoint, later regression, and refined joint acceptance. No new convergence or advantage overclaim was found.
- In the inspected render, Fig. 4 and Table VIII float onto page 13 after Discussion begins on page 12. This is an editorial placement issue rather than a scientific blocker. The parent is revising float placement; that future render has not yet been inspected by this reviewer.
- The compiled manuscript is 14 pages, exceeding the initial 10-page limit by four pages. This remains an unresolved delivery constraint, separate from the no-scientific-blocker conclusion.
- References remain unchanged as reported and the bibliography commands/tail were previously checked; the rendered reference list is readable. Citation correctness and full reference content were not independently audited, and no references were edited by this reviewer.

Scoped conclusion remains: no blocking scientific inconsistency found in the hardware material. The page-limit mismatch and final float-placement verification remain outstanding.
