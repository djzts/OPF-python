# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: sha, replace_once, replace_paragraph, members, med_range.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Apply a localized, source-backed LaTeX revision; retain the original draft."""
from pathlib import Path
from datetime import datetime, timezone
import difflib
import hashlib
import json
import math
import shutil
import statistics

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
RESULTS = ROOT / 'results' / 'ablation_exactqp'
REPORT = RESULTS / 'reports' / '20261126_033622_408870'
stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
archive = PAPER / ('revision_ablation_' + stamp)
archive.mkdir()
for name in ('main.tex', 'main.pdf', 'qhd_acopf_ref.bib'):
    shutil.copy2(PAPER / name, archive / name)

def sha(data):
    return hashlib.sha256(data).hexdigest()

original = (PAPER / 'main.tex').read_bytes()
newline = '\r\n' if b'\r\n' in original else '\n'
text = original.decode('utf-8').replace('\r\n', '\n')
before = text
ops = []

def replace_once(old, new, reason):
    global text
    assert text.count(old) == 1, (reason, text.count(old))
    ops.append(dict(reason=reason, old=old, new=new, old_sha256=sha(old.encode())))
    text = text.replace(old, new, 1)

def replace_paragraph(prefix, new, reason):
    matches = [p for p in text.splitlines() if p.startswith(prefix)]
    assert len(matches) == 1, (prefix, len(matches))
    replace_once(matches[0], new, reason)

replace_once(
    'Quantum Hamiltonian descent (QHD) or classical simulated bifurcation (SB) proposes candidates for this subproblem.',
    'The LALM interface accepts interchangeable proposal engines, including a continuous box-QP solver, classical simulated bifurcation (SB), and quantum Hamiltonian descent (QHD).',
    'Position the abstract around the interface, not a necessary discrete solver.')
replace_once(
    'On an IBM processor, we encode reduced voltage subproblems on four qubits for two buses and on eight qubits for three buses.',
    'A matched 200-run proposal ablation finds no consistent SB advantage over direct continuous QP proposals, which have lower per-round cost. On an IBM processor, we encode reduced voltage subproblems on four qubits for two buses and on eight qubits for three buses.',
    'Add the controlled ablation outcome to the abstract.')
replace_once(
    r'\item We combine SB proposals with nonlinear refinement and residual-based polishing. The numerical study includes multi-seed runs, refinement ablations, and a continuous baseline.',
    r'\item We implement a modular LALM proposal-and-refinement interface with residual-based polishing. A 200-run matched ablation compares SB, continuous QP, grid-snapped QP, and perturbed QP proposals with refinement on and off; it separates the interface contribution from claims about a particular search engine.',
    'Update the contribution to reflect the matched comparison.')
replace_once(
    'The numerical experiments in Section~\\ref{sec:results} use SB, which evolves classical variables and does not propagate $\\Psi$.',
    'The numerical experiments in Section~\\ref{sec:results} use classical SB and, in the matched proposal ablation, continuous QP alternatives. These engines do not propagate $\\Psi$.',
    'Avoid implying that every numerical experiment uses SB.')
replace_once(
    'The search box shapes only the discrete proposal.',
    'The search box bounds the proposal, whether obtained by discrete sampling or continuous QP optimization.',
    'Make the search-box description apply to all proposal engines.')
replace_once(
    'The high-level QHD interface is unchanged, and every ALM subproblem can be rerun on a local classical solver.',
    'The high-level QHD interface is unchanged. The proposal step can also call a continuous box-QP solver without changing the outer LALM state updates, candidate ranking, or nonlinear refinement; Section~\\ref{sec:exactqp-ablation} evaluates this replacement.',
    'Explain the modular implementation and cross-reference its test.')
replace_paragraph(
    'The numerical study uses classical SB on systems',
    r'The numerical study uses classical SB on systems with 2, 3, 5, 9, 14, and 30 buses, and compares alternative proposal engines on the 2- to 14-bus systems. The systems follow MATPOWER data conventions \cite{zimmerman2011matpower} and use the branch model of Section~\ref{sec:model}. The earlier SB studies compare costs with stored reference values for the 5-, 9-, and 14-bus systems; those stored values have not been verified on our exact model and are not global optimality certificates. The matched proposal ablation instead uses newly validated IPOPT references on our own model. We pair each cost with its residual, because a cheaper point can violate the network equations.',
    'Distinguish legacy stored costs from native-model IPOPT references.')
replace_once(
    'We therefore report the best iterate of each run and take its objective from the same iterate.',
    'The earlier single-run studies therefore report the best iterate of each run and take its objective from the same iterate. The matched proposal ablation reports final values at the last actual iterate, separately from threshold attainment and historical best values.',
    'Scope the best-iterate reporting convention to the studies that use it.')
replace_paragraph(
    'The SB proposals therefore speed up the approach',
    r'The hybrid procedure therefore reaches $10^{-4}$ in fewer reported updates than this penalty baseline, but it does not improve the final accuracy. One hybrid round also contains an SB solve and TNC refinement, so these counts do not compare cost. This whole-procedure comparison does not isolate SB; the matched replacement in Section~\ref{sec:exactqp-ablation} does.',
    'Remove a causal SB attribution from the unmatched penalty comparison.')
replace_once(
    r'\subsection{Thirty-Bus Exploration}',
    '\\input{ablation_exactqp_section}\n\n' + r'\subsection{Thirty-Bus Exploration}',
    'Insert one subsection and one table into Section VI.')
replace_paragraph(
    r'By \eqref{eq:explicit-H}, the surrogate Hessian',
    r'By \eqref{eq:explicit-H}, the surrogate Hessian is positive definite, although ACOPF is nonconvex. The continuous surrogate therefore has a unique minimizer, and the discrete engine does not need to escape local minima of it. Section~\ref{sec:exactqp-ablation} directly replaces SB inside the same outer loop. Continuous QP proposals are substantially cheaper per round and are competitive in final feasibility; SB has no consistent advantage across systems. The 9-bus SB threshold advantage is also obtained by grid snapping, so it does not establish an SB-specific diversity benefit. Our contribution is therefore the LALM interface with interchangeable proposal engines and nonlinear correction, rather than a need for SB to solve the strictly convex surrogate. \newtext{On two buses, the QHD potential makes proposals better than samplers without it.} That hardware control addresses candidate quality on a reduced grid, not superiority over continuous QP optimization.',
    'Replace the still-open claim in VIII-A with the completed matched test.')
replace_once(
    'The five seeds vary only the SB randomness, not the initial point.',
    'The five-seed study varies SB randomness at a fixed initial point; the matched proposal ablation varies five initial points but fixes SB seed 101. Their roles are distinct, and neither supplies a joint study of both sources of variation. The matched ablation also uses different proposal-pool sizes and concurrent, rather than isolated, timing measurements.',
    'Update the limitations without conflating seeds and starting points.')
replace_once(
    'They are an exact quadratic solver in the same loop, ablations repeated over seeds and initial points, and controlled 30-bus studies of resolution, refinement budget, and run length.',
    'They include joint variation of sampler seeds and initial points, matched proposal-pool and computational budgets, isolated timing benchmarks, and controlled 30-bus studies of resolution, refinement budget, and run length.',
    'Remove already-completed exact-QP work from future work.')
replace_once(
    'Second, SB proposals with nonlinear refinement and residual-based polishing recover feasibility on the small test systems. Refinement is the step that makes this possible, and polishing works only from the state that the search has built.',
    'Second, the interface supports interchangeable continuous and sampled proposals with nonlinear refinement and residual-based polishing. The matched ablation finds no consistent SB advantage over continuous box-QP proposals; refinement is the main feasibility-recovery step, and grid snapping reproduces the 9-bus threshold advantage. The result supports the interface contribution rather than superiority of its SB backend. Polishing works from the state that the search has built.',
    'Align the conclusion with the measured scope of the contribution.')

section = r'''\subsection{Matched Ablation of the Proposal Engine}
\label{sec:exactqp-ablation}
To isolate the proposal step in Algorithm~\ref{alg:lalm_qhd_sb}, we compare four engines on the 2-, 3-, 5-, 9-, and 14-bus systems: the original SB backend; L-BFGS-B \cite{byrd1995limited} on the continuous box-QP (\texttt{exact}); its solution rounded to the same $r+1$ unary levels (\texttt{snapped}); and the continuous solution plus eight clipped one-grid-step perturbation candidates (\texttt{exact\_perturbed}). All candidates enter the existing ranking. Each engine is tested with TNC on and off at five paired initial points, giving 200 runs. SB always uses seed 101. The starts are the original point and four uniform perturbations of up to 5\% of each engineering-bound width, clipped to the bounds, with initial-point RNG seed 20261123.\footnote{For bitwise compatibility, the original 14-bus point retains its legacy reference voltage $V_{R0}=1.06$. The four new starts satisfy the engineering bounds and set $V_{R0}=1$, $V_{I0}=0$.}

The outer rules are those of Section~\ref{sec:twostage}: width 1, adaptive penalties and dual steps, the same box contraction, candidate ranking, and stopping criteria, followed by exactly 30 policy-C rounds. TNC settings and the one-candidate refinement limit are unchanged. Only the proposal engine and the refinement switch vary. The default SB path passes a bitwise regression against the original 92 search rounds plus 30 polishing rounds on two buses.

Here \texttt{exact} denotes a numerical continuous QP solve, not exact arithmetic. Every accepted QP satisfies
\begin{equation}
\left\|z-\Pi_{[0,1]^n}\!\left(z-\widehat H_kz-\widehat g_k\right)\right\|_\infty\leq10^{-7}.
\label{eq:exactqp-kkt}
\end{equation}
If necessary, L-BFGS-B continues the same QP with an anchored objective and an equivalent diagonal change of variables; acceptance is always checked in the original $z$ coordinates. The largest accepted residual is $9.9994\times10^{-8}$. For snapped and perturbed proposals, this test applies to the continuous base solution. IPOPT \cite{wachter2006implementation} supplies new reference costs on our own rectangular model, all with $r_2<10^{-8}$; they are feasible local references, not global certificates. The signed gap is $100(f_{\mathrm{final}}-f_{\mathrm{IPOPT}})/|f_{\mathrm{IPOPT}}|$. The new 14-bus reference cost, 4.8752880433, is $2.5893\times10^{-5}$ above the stored value; the other differences are at most $1.3\times10^{-9}$.

\input{ablation_exactqp_table}

With TNC, all 100 runs reach $r_2\leq10^{-4}$ and finish below it. At $10^{-5}$, the numbers ever reaching the threshold are 21/25 for SB, 16/25 for exact, 20/25 for snapped, and 16/25 for exact\_perturbed; the corresponding final counts are 17, 16, 19, and 16. Thus threshold attainment and final feasibility give different rankings. Across the four engines, TNC-on runs reach $10^{-5}$ in 73/100 trials, compared with 5/100 without TNC.

SB has no consistent advantage over the continuous solver. On five buses, exact gives a final residual median of $1.00\times10^{-6}$ versus $5.35\times10^{-6}$ for SB. On nine buses, all five SB runs reach $10^{-5}$ and no exact run does, but snapped also reaches it in all five runs and has a slightly lower final median than SB. On 14 buses, exact has a lower final median than SB. For all 25 paired starts with refinement on, exact and exact\_perturbed produce identical iterate, residual, and objective trajectories: the eight extra candidates do not change the accepted path under this ranking and refinement budget.

The median paired SB/exact per-round time ratios range from 13.4 to 18.9 across systems. Timings include model construction, proposal, ranking, and refinement, but exclude checkpoint serialization and queueing; they were measured in concurrent A100 allocations, so they are not isolated solver-kernel benchmarks. The proposal pools also differ in size. Linearization error and grid snapping can change a candidate's usefulness for the nonlinear correction, but these results do not establish an SB-specific diversity mechanism. They support the LALM interface as a way to compare interchangeable proposal engines rather than SB as a necessary solver for its strictly convex QP.
'''

rows = json.loads((REPORT / 'run_metrics.json').read_text())
assert len(rows) == 200

def members(bus, proposal, refine):
    rr = [r for r in rows if (r['bus'], r['proposal'], r['refine']) == (bus, proposal, refine)]
    assert len(rr) == 5
    return rr

def med_range(rr):
    values = [r['final_r2'] for r in rr]
    med = statistics.median(values)
    exponent = math.floor(math.log10(med))
    scale = 10.**exponent
    return ('$' + f'{med/scale:.3g}\\,[{min(values)/scale:.3g},{max(values)/scale:.3g}]'
            + r'\!\times\!10^{' + str(exponent) + '}$')

def sci(value):
    mantissa, exponent = f'{value:.2e}'.split('e')
    return '$' + mantissa + r'\!\times\!10^{' + str(int(exponent)) + '}$'

table = [r'\begin{table*}[!t]',
    r'\caption{Matched proposal ablation over five paired initial points per system. Final $r_2$ is reported as median [minimum, maximum] at the last actual iterate after policy C. Hits count runs ever reaching $r_2\leq10^{-5}$; on/off refers to TNC. Gaps and times are medians. Gaps are shown only with TNC; lower costs at infeasible TNC-off endpoints do not establish better solutions.}',
    r'\label{tab:exactqp-ablation}', r'\centering\footnotesize',
    r'\setlength{\tabcolsep}{3pt}',
    r'\begin{tabular}{c|l|c|c|c|r|c}', r'\hline',
    r'Case & Proposal & Hits (on/off) & Final $r_2$: on & Final $r_2$: off & Gap (\%): on & s/round (on/off)\\\hline']
table_records = []
for bus in (2, 3, 5, 9, 14):
    for method in ('sb', 'exact', 'snapped', 'exact_perturbed'):
        on, off = members(bus, method, 'on'), members(bus, method, 'off')
        hits_on = sum(r['rounds_to_1e-05'] is not None for r in on)
        hits_off = sum(r['rounds_to_1e-05'] is not None for r in off)
        gap = statistics.median(r['cost_gap_pct'] for r in on)
        on_time = statistics.median(r['seconds_per_round'] for r in on)
        off_time = statistics.median(r['seconds_per_round'] for r in off)
        label = {'sb':'SB', 'exact':'Exact', 'snapped':'Snapped', 'exact_perturbed':'Exact + pert.'}[method]
        table.append(f'{bus} & {label} & {hits_on}/{hits_off} & {med_range(on)} & {med_range(off)} & {sci(gap)} & {on_time:.2f}/{off_time:.2f}' + r'\\')
        table_records.append(dict(bus=bus, proposal=method, hits_on=hits_on, hits_off=hits_off,
            final_on=[r['final_r2'] for r in on], final_off=[r['final_r2'] for r in off],
            median_gap_on_pct=gap, median_seconds_on=on_time, median_seconds_off=off_time))
    table.append(r'\hline')
table += [r'\end{tabular}', r'\end{table*}', '']

bib_original = (PAPER / 'qhd_acopf_ref.bib').read_bytes()
bib_addition = r'''

@article{byrd1995limited,
  author = {Byrd, Richard H. and Lu, Peihuang and Nocedal, Jorge and Zhu, Ciyou},
  title = {A Limited Memory Algorithm for Bound Constrained Optimization},
  journal = {SIAM Journal on Scientific Computing},
  volume = {16}, number = {5}, pages = {1190--1208}, year = {1995},
  doi = {10.1137/0916069}
}

@article{wachter2006implementation,
  author = {W{\"a}chter, Andreas and Biegler, Lorenz T.},
  title = {On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming},
  journal = {Mathematical Programming},
  volume = {106}, number = {1}, pages = {25--57}, year = {2006},
  doi = {10.1007/s10107-004-0559-y}
}
'''
assert b'byrd1995limited' not in bib_original and b'wachter2006implementation' not in bib_original
for name, contents in (('ablation_exactqp_section.tex', section), ('ablation_exactqp_table.tex', '\n'.join(table))):
    with (PAPER / name).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(contents)
assert (PAPER / 'main.tex').read_bytes() == original, 'Draft changed while preparing the patch'
assert (PAPER / 'qhd_acopf_ref.bib').read_bytes() == bib_original
(PAPER / 'main.tex').write_bytes(text.replace('\n', newline).encode('utf-8'))
(PAPER / 'qhd_acopf_ref.bib').write_bytes(bib_original + bib_addition.replace('\n', newline).encode())
(archive / 'main.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True), text.splitlines(True), fromfile='before/main.tex', tofile='after/main.tex')), encoding='utf-8')
manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
    source_run_metrics=str(REPORT / 'run_metrics.json'), source_sha256=sha((REPORT / 'run_metrics.json').read_bytes()),
    base_main_sha256=sha(original), updated_main_sha256=sha((PAPER/'main.tex').read_bytes()),
    original_backup=str(archive), operations=ops, table_records=table_records,
    structural_change_authorized_by_user='Add one subsection and one table in VI; update VIII-A and contribution positioning',
    method='Localized LaTeX replacements with byte hash preconditions; HTML block markers are not inserted into TeX.',
    unchanged_content_preserved=True, experiment_results_modified=False,
    new_reference_sources=['https://epubs.siam.org/doi/abs/10.1137/0916069','https://doi.org/10.1007/s10107-004-0559-y'])
(archive / 'apply_report.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(dict(paper=str(PAPER), archive=str(archive), replacements=len(ops), table_rows=len(table_records)), ensure_ascii=False))
