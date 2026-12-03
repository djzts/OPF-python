# Active manuscript revision handoff

User request: implement ALL listed P0/P1/P2 items except item 3 (new hardware jobs/noisy simulations/random grids/full-25-round hardware plotting). User confirmed manuscript directory `C:/Users/zzhao3/Documents/QHD LALM ACOPF 2026-clean`. Do not touch the obsolete `Paper/` drafts in this code repository. Do not modify preexisting experiment results. Do not spawn agents. Continue authorized work, ask only scientific design choices that cannot be inferred.

## Current state

- `main.tex`, `hardware_section.tex`, bibliography, new ablation inputs, and resource table are updated in the manuscript directory. Current `main.pdf` compiles to 15 pages; no overfull boxes or unresolved refs in latest build. Two repeat-experiment tables and their discussion still contain legacy one-run data until the new jobs finish; do NOT claim the whole task is done.
- Original manuscript/PDF/bib preserved in `revision_ablation_20261129_034712`; next-stage source backup in `revision_submission_20261129_041215`. Initial failed prepare left an earlier harmless backup directory too. Current build is `revision_submission_20261129_041215/build`.
- Manuscript `REVISION_STATUS_20261129.md` lists completed changes, pending repeat tables, and excluded item 3. There are no new QPU jobs.
- Controlled exact-QP ablation (prior task) is COMPLETE 200/200, in `results/ablation_exactqp`. Its primary conclusions and all old data remain unchanged. New manuscript contribution is the LALM interface plus pluggable proposals; no overall SB superiority claim.

## Completed static/data items

- VI-F matched proposal subsection/table, abstract/contributions/VIII-A/conclusion updated. `still open` removed; exact-QP comparator no longer future work.
- All paper cost-gap denominators changed to native IPOPT references (2/3/5/9/14 buses). Full-precision objectives recovered for old Table II, all 25 old seed-study endpoints, all 10 hardware/local selected points. Own native residual/objective independently checked. New JSONs are in `results/paper_revision_20261129`.
- Added VI-A residual/iterate metrics table. Added post-hoc original-NLP KKT diagnostic defined using a minimax LP over fitted equality/bound duals, at FIXED primal points, minimizing max stationarity/complementarity with all bound multipliers nonnegative. No arbitrary active-set tolerance, no primal edits. `r_KKT=max(r_inf,bound_violation,stationarity_inf,complementarity_inf)`. Clearly a first-order diagnostic, not algorithm-produced multipliers or a global certificate; separate from inner-QP KKT.
- Audited all 200 old ablation endpoints, 25 old seed-study endpoints, 10 hardware/local selected points, 2 old 30-bus continuation endpoints, and all 25 new TNC endpoints. `paper_stationarity.py` and `paper_revision_data.py` implement this. 3-bus refined hardware point has primal r2~2.13e-7 but KKT~1.458e-5: explicitly disclosed. References' KKT all <1e-9.
- 30-bus remains unsolved; explicitly stated in abstract. A/C final KKT 2.5629404659082144e-3 / 2.5581398497617203e-3; stationarity 1.9555184961845534e-5 / 1.6624770124929054e-5; native primal matched old endpoints. No new 30-bus tuning run.
- Title now Hardware Demonstration. Numerical Algorithm 1 and Fig 1/2 use SB; QHD remains for quantum theory/hardware, QHDOPT remains proper software name. New vector SB schematic and native-IPOPT diagnostics generated without altering original images.
- Corrected beam prose to actual evaluated code: multiple primal centers share ONE multiplier vector, each candidate has its own proximal center; at most min(width,3) refined. No code algorithm change.
- b_a explicitly per-end charging (half total in adopted pi model), with caveat code directly interprets supplied charging value, does NOT automatically halve MATPOWER total b. Existing case14 input .0528 is used directly; DO NOT silently change residual model/data to halve it.
- Added ACOPF primer, protected Hamiltonian/Lagrangian/CVQLS/DC/Benders acronyms in bib, added actual-hardware prior work: Saevarsson 2022 arXiv2204.14028; Feng 2023 iEnergy DOI10.23919/IEN.2023.0008; Kaseb hardware-in-loop arXiv2505.13356. Existing Liu paper already covers 6-qubit experiments. Verified primary sources, no full manuscript sent externally.
- VII-D resource table + editable TikZ circuit, explicitly acknowledges classical full enumeration already gives exact grid minimum. Proposed sampled-point profiling is NOT implemented and needs structured/fitted quantum potential construction; no free phase oracle claim.
- Resource counts: `resources_v2/summary.json` uses Qiskit2.5.2, logical all-to-all {rz,sx,x,cx}, optimization_level1, seed19, four Strang steps, state prep warmup10. Representative coupled quadratic grid potentials fixed seed73021. Small circuits' compiled/uncompiled probabilities verified <1e-9. Dense q8 depth107789 / CX29659; degree1 q8 depth47/CX36. Reduced14-bus d26/M4/q52 template depth47/CX234; full14-bus d172/M4/q344 template depth47/CX1548. Big rows are STRUCTURE-ONLY template compilation, not accurate ACOPF potential construction; generic dense O(4^q), not measured counts or lower bound for particular structured unitary. Full-profiled-grid cost remains exponential.
- Additional actual cached profiles: `resources_cached_profiles/{2,3}bus.json`; same four-step normalization then degree1 projection. Centered RMS relative errors 36.2454% and 56.3174%, stated in paper. Counts same as corresponding generic dimensions. No new sampling experiments.
- Optimization level2 resource preflight failed M8/d2 dense probability validation (2.876e-6 error), uniformly changed compiler level1 for ALL rows; opt2 preflight preserved under `resources_preflight_opt2_20261129`, not used in paper.
- Figure assets in `results/paper_revision_20261129/assets_v1/`, copied to paper/Pictures as new filenames. Isolated rcdefaults before hardware plotting fixed a global-font contamination; bad first render preserved in `hardware_plot_preflight_globalrc`; paper uses corrected `ibm_reduced_trajectories_ipopt.pdf` with original truncated plotting range (item3 excluded).
- Current key-page QA `qa_phase2_profiles/page_14.png` viewed and clean, `qa_phase2_v2/page_13.png` clean. Latest full PDF15 pages. Bibliography compiles; title/refs correct. All-float page warnings are normal, no overflow.

## Pending new repeats: IMPORTANT protocol and correction

User answered explicit question: retain ORIGINAL Table III SINGLE-STAGE configuration, only change to the 5 paired initial points. Therefore legacy rho_max512, fixed r25/4096agents/42000steps, seed42, native backend numerical path, no C, width=retained primal count; refine limit=min(width,3). Do NOT substitute two-stage rho4096 adaptive/C protocol. Initial points are reused verbatim from completed ablation JSON; TNC clips the originally out-of-bounds14bus start, explicitly disclosed.

- New runner `paper_revision_benchmarks.py`, scripts `cluster_paper_revision_beam.sh`, `cluster_paper_revision_tnc.sh`.
- 45 GPU runs: array task mapping `BEAM_TASKS`: first25 = 14bus [(w10,off),(w1,on),(w2,on),(w5,on),(w10,on)] x init0..4; next20 = buses2,3,5,9 w1/on x init0..4. Task25 is 2bus/w1_on/init0, used as full smoke. 14bus/w1 five repeats shared across beam and TNC-baseline tables, not counted twice.
- 25 CPU TNC runs: all5systems x5starts, all COMPLETE. Seven published penalty stages128..524288, maxfun1800 each, ftol1e-12/gtol1e-8/xtol1e-10, stop on best r_inf<=1e-5, native symbolic gradients. SciPy1.11.4 on cluster. Complete original history, nfev and wall measurements saved; old baseline files NOT overwritten.
- Initial GPU preflight mistakenly reused ablation `load_solver()` which forces float64 bridge. Meaningful mistake acknowledged to user and corrected. GPU preflight smoke443120 and array443122 (16 running tasks) are EXCLUDED. Array443122 deliberately cancelled, checkpoints preserved under remote `beam/`; v1 source and manifest archived under deployment/preflight_float64 locally AND remotely. CPU native functions do not use that loader, so all25 TNC runs retained, no effect.
- Corrected `load_legacy_solver()` loads only compact-logging helper, NO float64 bridge. Formal results now under `beam_legacy/`, NOT `beam/`.
- Active manifest `manifest_legacy_precision.json` freezes corrected runner+all underlying ablation model/solver sources. `manifest.json` remains preflight provenance; do not overwrite either. No further edits to frozen runner or underlying model/solver while jobs run. Other report scripts can be edited.
- Native two-round bitwise regression job443197 COMPLETED/PASS, 78 floating values, seed42, original archived vs modified default path. PASS downloaded to deployment/native_precision_regression_PASS.json, original remote under verification/native_precision_regression/PASS.json.
- Native full 2bus smoke job443196 task25 COMPLETED:102 rounds, best/final r_inf4.956506751030432e-6, objective0.6096035829976252, first1e-4 round67, TNCnfev2912, solve607.22148568s. Matches original published/logged point to printing precision.
- Current GPU matrix **443198**, array0-24,26-44%16, depends afterok443196:443197. Most recent snapshot:14 RUNNING tasks0..13; max16. Others waiting, no scientific failures. This can take days for wide beams; do not truncate/tune. Jobs24h, Python21.5h and safe requeue from completed-generation checkpoints; incomplete generations can be discarded (timings exclude discarded work, transparently stated).
- CPU jobs443119/443121 complete. Final report CPU job **443199**, afterok443198, runs `paper_revision_server_report.py`. Assertions expect45 native beam +25 CPU, hash checks, final/best native point checks, computes post-hoc KKT for all70 with `paper_stationarity.audit`, writes `audit_server/`, `reports/native_precision/{run_metrics,group_metrics}.json`, and exclusive `BENCHMARKS_COMPLETE.json`.
- Cluster host bnl-ic2, remote `/direct/sdcc+u/zzhao3/Projects/Python_Script/OPF_exactqp_20261123_kkt1e7`; python `/direct/sdcc+u/zzhao3/Software/miniforge3/envs/qhd_linux/bin/python`; accountcsibnl/partitioncsi. Current authorized GPUcap16. Do not change others' jobs.

## Automatic collection/manuscript continuation already running

- Local detached `watch_paper_revision.py` PID **27156**, Hidden window. stdout/stderr `results/paper_revision_20261129/deployment/supervisor_{stdout,stderr}.log`.
- Watches CURRENT jobs443119,443121,443196,443197,443198,443199 ONLY, explicitly excludes cancelled preflight443122. No retry of scientific failures. Handles SSH timeouts read-only; logs failures to SUPERVISOR_FAILURE_TIMESTAMP.json.
- Once server marker exists, streams tar to immutable timestamped `cluster_snapshots/`; safely extracts; merges only completed canonical `beam_legacy`,tnc,audit_server,reports,verification,cluster_logs,marker. Refuses overwriting differing existing files. Keeps remote manifests separately in snapshot (Windows/Linux independent preparation can differ only in line endings).
- Calls `output/paper_ablation_revision_20261129/finalize_repeat_tables.py` using base Python.
- Guard `deployment/manuscript_before_repeat_tables.json` hashes main.tex/hardware/bib/ablation inputs/resource table. Latest guard matches current sources; earlier guard saved as manuscript_guard_before_cached_resource_profiles.json. If user edits guarded sources during wait, automatic rewrite STOPS; do not defeat hash guard, rebase edits manually when returning.
- Finalizer replaces ONLY beam/baseline subsection bodies/tables, updates one-run limitation and SciPy version, no unconditional outcome claim: computes hit counts, paired timing ratios etc from actual results. All medians retain NR as infinity. Best cost paired with best primal, KKT at final. TNC nfev counts nonlinear merit calls, not internal SB energy operations; completed-work solve wall time excludes setup, queue, checkpoints, discarded partial generations. No isolated-latency claim.
- Finalizer makes dated manuscript backup + diff, compiles pdflatex/bibtex/2passes, checks refs/overfullhboxes, renders ALL final pages, copies resulting main.pdf, builds NEW timestamped Overleaf ZIP containing only needed TeX/bib/figure assets. Writes `MANUSCRIPT_TABLES_UPDATED.json`, watcher writes `READY_FOR_VISUAL_REVIEW.json`.
- This is NOT final completion until root agent views final rendered pages, checks table legibility/accuracy and any meaningful anomalies. Marker says manual_visual_review_required. Need final user reply links PDF/main.tex/OverleafZip/newdata notes, explicitly item3 excluded. Do NOT tell user all done before70 runs/table replacement/visualQA.

## Local environments and operational details

- Code cwd E:/ZZQ_python_script/OPF_data/OPF-python; shell PowerShell login:false. Always pass explicit workdir.
- Base Python C:/Users/zzhao3/AppData/Local/anaconda3/python.exe has fitz/PIL/NumPy/SciPy but NO gurobipy. Use `envs/QHD_SB_OJ_GBY/python.exe` for native model + stationarity scripts. Set OMP/OPENBLAS/MKL1, PYTHONDONTWRITEBYTECODE1, PYTHONIOENCODINGutf8.
- Resource compilation uses `.venv_ibmq_poc/Scripts/python.exe` (Qiskit2.5.2, SciPy1.18.1). Never call provider/service APIs for excluded item3.
- pdflatex/bibtex on PATH (MiKTeX). Run pdflatex with cwd manuscript and isolated output-directory; bibtex with cwd build containing copied new bib. Keep original PDFs backed up. Watch Python string escapes: use raw strings for TeX, especially `\times` (otherwise tab).
- `git status --short -uno` was clean after edits; manuscript is outside code git repo. Existing untracked outputs from other work untouched.
- No agents spawned, no app automation tracking created. User wants persistence, concise updates and actual work; normally no progress reports unless asked or meaningful change. They last said “继续” twice; do not treat as cancellation.

## Next actions

### Scheduling override authorized 2026-11-30 03:42 EST

### Additional dynamic sharing policy (2026-11-30 12:28 EST)

### Superseding order: concurrent14-bus allowed (2026-11-30 12:31 EST)

- User now permits14-bus using available slots concurrently, and says14-bus must yield GPUs first. Updated controller `yield_order`, including recovery-hysteresis fallback, and tested mixed5/9+14 victims to ensure14 yields first.
- All25 14-bus held tasks released; obsolete CPU gate443382 intentionally cancelled. Existing small-case dependencies unchanged, all5/9 tasks already running. Confirmed16GPUtasks RUNNING:10 for5/9,6 for14 (tasks0-5), with remaining14 tasks waiting on cap.
- Controller443463 requeued to load revised source; snapshot before update preserved remotely in `gpu_courtesy/controller_before_14bus_priority_20261130.py`. Slurm requeue imposes brief BeginTime delay; ensure443463 returns RUNNING on next query. No scientific arrays cancelled. Audit `gpu_courtesy/14bus_release_20261130.json`.
- This supersedes earlier notes requiring14-bus stay held. Keep max16/floor4, yield14 before other systems. Cancelledgate443382 is intentional, not a failed experiment.

- User chose retain4 GPUs when other users queue, otherwise max16. Deployed CPU-only controller job443463, scripts `paper_gpu_courtesy.py`/`cluster_paper_gpu_courtesy.sh`.
- Every30seconds it checks eligible other-user csi GPU requests; on pressure changes array443198 throttle to4 and requeues excess running tasks from existing checkpoints (partial work may be discarded). No scientific sources/settings changed. Recovery waits2 quiet minutes; occupied external GPUs reduce the allowed cap. Floor4 is not a reservation.
- Phase holds/dependencies and gate443382 are untouched. Controller self-requeues after21.5h within24h QoS. Initial30day sbatch request rejected by QoS, no job created; corrected24h version443463 confirmed RUNNING. Synthetic tests passed; live state cap16,10 tasks, no external pressure. No disruptive live preemption test.
- Policy and operations in `deployment/GPU_COURTESY_POLICY.md`; server live state/logs under `deployment/gpu_courtesy/`. Include443463 in future status checks; old local supervisor doesn't monitor its job. Stop only if user changes policy or the array completes.

- User deadline four days; explicit order: 2/3-bus first, then 5/9-bus, 14-bus last.
- Applied scheduling-only changes with `reorder_jobs_20261130.py`; no frozen scientific sources, parameters, histories or results changed.
- Array tasks26-34 (remaining four 2-bus + five 3-bus) confirmed RUNNING. Task25 2-bus init0 already complete.
- Tasks35-44 (5/9-bus) now depend afterok on all tasks26-34.
- All 25 14-bus tasks0-24 are held; 16 running tasks were requeue-held, preserving last completed-generation checkpoints. Additional immutable copies of all16 checkpoints and scheduling audit are in `deployment/schedule_20261130T084239Z/` locally and remotely. Incomplete generations can be discarded as in existing scheduler-resume protocol.
- CPU gate job443382 depends afterok on tasks26-44, validates all20 2/3/5/9-bus SB result JSONs, then releases tasks0-24 automatically. Its script/log/PLAN are in the same scheduling folder. Gate failure would leave14-bus held; check443382 on future status calls.
- GPU cap remains16. Current first phase uses9 GPUs; second phase can use10. Existing final report443199 and local supervisor27156 remain in place; they await full array completion. Do not release14-bus early or revert the order.

1. Keep current pipeline running; inspect supervisor stderr and occasional compact Slurm/run counts. Do not repeatedly narrate unchanged status.
2. When marker/updated paper ready: inspect final render and actual repeat stats, fix legitimate layout/text issues without touching raw data; if manuscript guard blocked, rebase localized updates onto current manuscript.
3. Update manuscript REVISION_STATUS from pending to completed with real counts, preserve prior status if needed. Validate new bibliography capitalization/refs and no still-open/unverified claim. Ensure unchanged controlled ablation data hashes remain valid.
4. Deliver concise Chinese final with manuscript PDF, source/OverleafZIP and data links; summarize truthful negative SB finding, new compute-cost/stationarity evidence, and excluded hardware scope.
