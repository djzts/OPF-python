# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: replace, paragraph, table, sci, median.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Apply evidence-backed P0/P2 edits; paired repeat tables are a later stage."""
from pathlib import Path
from datetime import datetime
import difflib
import hashlib
import json
import math
import re
import shutil
import statistics as st

ROOT=Path(__file__).resolve().parents[2]
PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
DATA=ROOT/'results/paper_revision_20261129'
ABL=ROOT/'results/ablation_exactqp'
stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
BACKUP=PAPER/('revision_submission_'+stamp);BACKUP.mkdir()
FILES=('main.tex','hardware_section.tex','qhd_acopf_ref.bib','ablation_exactqp_section.tex','ablation_exactqp_table.tex')
for name in FILES:shutil.copy2(PAPER/name,BACKUP/name)
ORIGINAL={name:(PAPER/name).read_bytes() for name in FILES}
texts={name:b.decode('utf-8').replace('\r\n','\n') for name,b in ORIGINAL.items()}
ops=[]

def replace(file,old,new,reason):
    assert texts[file].count(old)==1,(file,reason,texts[file].count(old))
    texts[file]=texts[file].replace(old,new,1)
    ops.append(dict(file=file,reason=reason,old_sha256=hashlib.sha256(old.encode()).hexdigest(),old=old,new=new))

def paragraph(file,prefix,new,reason):
    old=[line for line in texts[file].splitlines() if line.startswith(prefix)]
    assert len(old)==1,(file,prefix)
    replace(file,old[0],new,reason)

def table(file,label,new):
    text=texts[file];anchor=text.index('\\label{'+label+'}')
    begins=list(re.finditer(r'\\begin\{table\*?\}',text[:anchor]))
    begin=begins[-1];env='table*' if '*' in begin.group() else 'table'
    end=text.index('\\end{'+env+'}',anchor)+len('\\end{'+env+'}')
    replace(file,text[begin.start():end],new,'Replace data table '+label)

def sci(v,sig=3):
    if v==0:return '$0$'
    m,e=f'{v:.{sig-1}e}'.split('e');return '$'+m+r'\!\times\!10^{'+str(int(e))+'}$'

def median(values):return st.median(list(values))

replace('main.tex','with Hardware Validation','with Hardware Demonstration','Use demonstration in the title')
replace('main.tex','A matched 200-run proposal ablation finds no consistent SB advantage',
    'The 30-bus exploration does not reach the feasibility target. A matched 200-run proposal ablation finds no consistent SB advantage','Expose the unsolved 30-bus case in the abstract')
intro='''A power network is represented by buses (nodes) connected by transmission lines. Generators inject active power, which supplies demand and losses, and reactive power, which is coupled to voltage control. Power flow computes the bus voltages for specified injections. ACOPF also chooses generator outputs to minimize cost while enforcing those network equations, voltage limits, generator limits, and thermal line ratings. A low-cost point is useful only if it satisfies these conditions; a small equality residual alone does not establish optimality.'''
replace('main.tex','\\section{Introduction}\n','\\section{Introduction}\n'+intro+'\n\n','Add an ACOPF primer for quantum-computing readers')
anchor='Our goal is different. We use an Ising or quantum sampler to propose points for the continuous ACOPF problem.'
related=r'''Hardware power-flow studies already include HHL-based three- and five-bus experiments on IBM processors \cite{saevarsson2022hardware}, noise-resilient variational power flow \cite{feng2023noiseresilient}, and a six-qubit truncated power-flow demonstration \cite{liu2024quantum}. Quantum hardware-in-the-loop work has also coupled quantum and digital annealers to a real-time power-system simulator \cite{kaseb2025hardwareloop}. Our hardware study instead tests QHD proposals in voltage-reduced LALM subproblems and measures their correction on the original ACOPF residuals.'''
replace('main.tex',anchor,anchor+'\n\n'+related,'Position the hardware demonstration against real-device prior work')
replace('main.tex','and $b_a$ is the line-charging parameter.',
    r'and $b_a$ is the shunt charging susceptance at one line end, i.e., half the total charging in the adopted $\pi$ equivalent. The implementation treats the supplied charging entry directly as this per-end value; it does not automatically halve a MATPOWER total-charging field.',
    'Clarify the half-charging convention without changing the implemented model')
replace('main.tex','The five-seed protocol is given in Section~\\ref{sec:twostage}.',
    r'The five-seed protocol is given in Section~\ref{sec:twostage}; the matched initial-point protocols are described separately below. Table~\ref{tab:residual-metrics} identifies the residual and iterate convention used in each study.',
    'Cross-reference explicit per-experiment metrics')
paragraph('main.tex','The numerical study uses classical SB on systems',
    r'The numerical study uses classical SB on systems with 2, 3, 5, 9, 14, and 30 buses, and compares alternative proposal engines on the 2- to 14-bus systems. The systems follow MATPOWER data conventions \cite{zimmerman2011matpower} and use the branch model of Section~\ref{sec:model}. All reported cost gaps use newly solved IPOPT references on this same rectangular model: $f_{\mathrm{IPOPT}}=0.609639734673$, $0.531710655973$, $9.195046541275$, $4.098132218828$, and $4.875288043295$ for 2, 3, 5, 9, and 14 buses. Every reference has $r_2<10^{-8}$ and satisfies the engineering bounds. These are feasible local references, not global optimality certificates. A lower cost at an infeasible point is not an improvement.',
    'Use native-model IPOPT references throughout the numerical study')

metrics=r'''\begin{table*}[!t]
\caption{Residual and iterate conventions. The norms use the unchanged native residual blocks, without normalization. Threshold hits and final values are different statistics.}
\label{tab:residual-metrics}
\centering\footnotesize
\begin{tabular}{l|l|l}
\hline
Study & Feasibility metric & Reported point or threshold convention\\\hline
Coarse/refined diagnostics & $r_\infty$, $r_2$ & Per-round coarse and refined points\\
Legacy width-1 comparison & $r_\infty$ & Best $(r_\infty,r_2)$ point, paired cost\\
Beam and TNC repeats & $r_\infty$ & Best, final, first hit; five paired starts\\
Five-seed search and policy C & $r_2$ & Stage-specific hits, best, and final\\
Matched proposal ablation & $r_2$ & Ever-hit counts and actual final point\\
30-bus exploration & $r_\infty$ or $r_2$ & Best $r_\infty$; checkpoint continuations: final $r_2$\\
IBM closed loop & $r_2$, bound violation & Selected coarse best and actual final; absolute cost gap\\
First-order audit & $r_{\mathrm{KKT}}$ & Fixed-point dual-fit stationarity and complementarity\\\hline
\end{tabular}
\end{table*}

\paragraph{First-order diagnostics}
At a reported point $x$, let $s=\nabla f(x)+J(x)^T\widehat\lambda-\widehat\nu^L+\widehat\nu^U$, with nonnegative bound multipliers. We estimate the duals by a linear program minimizing the maximum stationarity and bound-complementarity residual while holding $x$ fixed. No active-set tolerance is needed: both bound multipliers are included for every coordinate. With $c=\max\{\|\widehat\nu^L\odot(x-\underline x)\|_\infty,\|\widehat\nu^U\odot(\overline x-x)\|_\infty\}$ and largest bound violation $b(x)$, we report
\begin{equation}
r_{\mathrm{KKT}}=\max\{r_\infty(x),b(x),\|s\|_\infty,c\}.
\label{eq:opf-kkt-audit}
\end{equation}
This is a post-hoc first-order diagnostic, not the multiplier residual produced by an algorithm or a global optimality certificate. It does not change the primal point. It is distinct from the inner-QP test in \eqref{eq:exactqp-kkt}. The five IPOPT references have audited $r_{\mathrm{KKT}}<10^{-9}$.
'''
replace('main.tex',r'\subsection{Coarse Proposals and Refined Points}',metrics+'\n'+r'\subsection{Coarse Proposals and Refined Points}','Add the metrics table and native-model KKT diagnostic')

for old,new in ((r'x_k^{\mathrm{QHD}}',r'x_k^{\mathrm{SB}}'),(r'x^{\mathrm{QHD}}',r'x^{\mathrm{SB}}'),('SB/QHD settings','SB settings'),('adaptive QHD settings','adaptive SB settings'),('SB/QHD+TNC','SB+TNC'),('SB/QHD with TNC','SB with TNC'),('width-1 SB/QHD runs','width-1 SB runs')):
    if old in texts['main.tex']:
        texts['main.tex']=texts['main.tex'].replace(old,new)
        ops.append(dict(file='main.tex',reason='Numerical naming: '+old+' -> '+new))
paragraph('main.tex','SB finds low Ising energies',
    r'SB finds low Ising energies by integrating classical nonlinear dynamics \cite{goto2021highperformance,Ageron_Simulated_Bifurcation_SB_2025}. This numerical backend uses classical variables; it is neither a quantum processor nor an exact quantum simulation. The QHDOPT software compiles the unary-encoded polynomial into the Ising energy',
    'Reserve QHD dynamics terminology for the quantum method, not the SB backend')
replace('main.tex','In a beam, each candidate uses the multipliers and proximal center of its own parent.',
    'In the evaluated beam implementation, candidates share the current multiplier vector and use the proximal center of their own parent.',
    'Match the shared-dual implementation used by the repeated beam study')
replace('main.tex',r'\subsection{Multi-State Primal--Dual Beam}',r'\subsection{Multi-State Beam Search}','Use the implemented shared-dual beam name')
paragraph('main.tex','For beam width $N>1$',
    r'For beam width $N>1$, the evaluated implementation keeps $N$ primal centers with one shared multiplier vector. Each parent generates SB samples. Duplicates are removed, and a low-energy prefilter is applied. The remaining candidates are evaluated on the original objective and residuals, and at most $\min(N,3)$ are refined. All candidates are then ranked by feasibility, residual band, and penalized merit. A normalized-distance filter retains the next primal centers. The best retained candidate determines the shared dual update. Beam width controls search breadth; it does not multiply the refinement budget beyond three.',
    'Correct the beam description to the checkpointed solver that is actually rerun')

start=texts['main.tex'].index('\\begin{figure*}',texts['main.tex'].index('To show how proposal, refinement, and contraction'))
end=texts['main.tex'].index('\\end{figure*}',start)+len('\\end{figure*}')
figure=r'''\begin{figure*}[!t]
\centering
\includegraphics[width=0.96\textwidth]{sb_search_interface.pdf}
\caption{Illustrative SB proposal, nonlinear TNC correction, and search-box contraction. The same number of grid levels gives a finer spacing in a smaller box. Contours and points are schematic, not recorded ACOPF data. Refinement uses the engineering bounds, independently of the contracted proposal box.}
\label{fig:qhd-search-field}
\end{figure*}'''
replace('main.tex',texts['main.tex'][start:end],figure,'Replace numerical QHD labels with an editable SB schematic')
replace('main.tex','3-bus_qhd_convergence_diagnostics.pdf','3bus_sb_convergence_ipopt.pdf','Replot numerical diagnostics with SB labels and the native IPOPT reference')

ii=json.loads((DATA/'legacy_table_II_ipopt.json').read_text())
lines=[r'\begin{table}[!t]',r'\caption{Best iterates of legacy width-1 SB runs. Reference costs are native-model IPOPT solutions. Index is zero-based; gaps are signed percentages at the displayed point.}',r'\label{tab:conf-results}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{2.5pt}',r'\begin{tabular}{c|r|r|r|r|r}',r'\hline',r'Case & Index & IPOPT cost & SB cost & Gap (\%) & $r_\infty$\\\hline']
for r in ii:
    lines.append(f"{r['bus']} & {r['iteration']} & {r['ipopt_reference']:.8f} & {r['objective']:.8f} & {r['signed_gap_pct']:.4g} & {sci(r['rinf'])}"+r'\\')
lines += [r'\hline',r'\end{tabular}',r'\end{table}']
table('main.tex','tab:conf-results','\n'.join(lines))

seed_source=Path(r'E:\ZZQ_python_script\OPF-python-SC\reports\two_stage_C_20261012\results.json')
seeds=json.loads(seed_source.read_text());audits=json.loads((DATA/'legacy_multiseed_ipopt_kkt.json').read_text())
lines=[r'\begin{table*}[!t]',r'\caption{Five-seed two-stage results. Hits are stage-specific and final denotes the actual last point. Residuals, signed final IPOPT gaps, and fixed-point KKT diagnostics are medians over five runs.}',r'\label{tab:multiseed}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{c|c|c|c|c|r|r|r|r|r}',r'\hline',r'& Stage 1 hits & C hits & C hits & C final & \multicolumn{3}{c|}{Median $r_2$} & Final gap & Final\\',r'Case & $10^{-4}$ & $10^{-4}$ & $10^{-5}$ & $\leq10^{-5}$ & Stage 1 best & C best & C final & (\%) & $r_{\mathrm{KKT}}$\\\hline']
for bus in (2,3,5,9,14):
    rr=[r for r in seeds if r['bus']==bus];aa=[a for a in audits if a['bus']==bus]
    counts=[sum(r[k] for r in rr) for k in ('warmup_hit_1e4','polish_hit_1e4','polish_hit_1e5')]+[sum(r['polish_final']<=1e-5 for r in rr)]
    lines.append(str(bus)+' & '+' & '.join(str(v)+'/5' for v in counts)+' & '+ ' & '.join(sci(median(r[k] for r in rr)) for k in ('warmup_best','polish_best','polish_final'))+f" & {median(a['signed_gap_pct'] for a in aa):.4g} & {sci(median(a['audit']['kkt_inf'] for a in aa))}"+r'\\')
lines += [r'\hline',r'\end{tabular}',r'\end{table*}']
table('main.tex','tab:multiseed','\n'.join(lines))
replace('main.tex','the final costs are within 0.004\\% of the reference.',
    'the final costs are within 0.0035\\% of the native-model IPOPT reference.',
    'Recompute the seed-study cost-gap claim from full-precision final costs')

rr=json.loads((ABL/'reports/20261126_033622_408870/run_metrics.json').read_text())
stat={a['source_sha256']:a for p in (DATA/'stationarity/ablation').glob('*.json') for a in [json.loads(p.read_text())]}
lines=[r'\begin{table*}[!t]',r'\caption{Matched proposal ablation, five paired starts per case. Hits count runs ever reaching $r_2\leq10^{-5}$; all other entries are medians at the actual final point or medians of per-run mean times. On/off denotes TNC. Gaps are signed percentages relative to native-model IPOPT, shown with TNC only. The full-model $r_{\mathrm{KKT}}$ is defined in \eqref{eq:opf-kkt-audit}; it is not the inner-QP residual.}',r'\label{tab:exactqp-ablation}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{c|l|c|r|r|r|c|r|r}',r'\hline',r'Case & Proposal & Hits & \multicolumn{2}{c|}{Final $r_2$} & Gap (\%): & s/round & \multicolumn{2}{c}{Final $r_{\mathrm{KKT}}$}\\',r'& & on/off & on & off & on & on/off & on & off\\\hline']
from hashlib import sha256
for bus in (2,3,5,9,14):
    for method in ('sb','exact','snapped','exact_perturbed'):
        on=[r for r in rr if (r['bus'],r['proposal'],r['refine'])==(bus,method,'on')]
        off=[r for r in rr if (r['bus'],r['proposal'],r['refine'])==(bus,method,'off')]
        def kkt(rows):
            return median(stat[sha256((ABL/r['path']).read_bytes()).hexdigest()]['kkt_inf'] for r in rows)
        label={'sb':'SB','exact':'Exact','snapped':'Snapped','exact_perturbed':'Exact + pert.'}[method]
        hits=[sum(r['rounds_to_1e-05'] is not None for r in z) for z in (on,off)]
        line=f'{bus} & {label} & {hits[0]}/{hits[1]} & '+sci(median(r['final_r2'] for r in on))+' & '+sci(median(r['final_r2'] for r in off))+f" & {median(r['cost_gap_pct'] for r in on):.3g} & {median(r['seconds_per_round'] for r in on):.2f}/{median(r['seconds_per_round'] for r in off):.2f} & "+sci(kkt(on))+' & '+sci(kkt(off))+r'\\'
        lines.append(line)
    lines.append(r'\hline')
lines += [r'\end{tabular}',r'\end{table*}']
texts['ablation_exactqp_table.tex']='\n'.join(lines)+'\n'

hw=json.loads((DATA/'hardware_points_ipopt_kkt.json').read_text())
lines=[r'\begin{table*}[!t]',r'\caption{Existing hardware and local iterates, audited on the native model. Best denotes the smallest coarse-only IBM residual; final denotes the last accepted point. Gaps are absolute percentages relative to the new native-model IPOPT reference. $r_{\mathrm{KKT}}$ uses fixed-point fitted duals, not the joint primal/cost stopping rule.}',r'\label{tab:ibm-outcomes}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{cllrrrrr}',r'\hline',r'Buses & Procedure & Point & Round & $r_2$ & Original cost & Gap (\%) & $r_{\mathrm{KKT}}$\\\hline']
for r in hw:
    lines.append(f"{r['bus']} & {r['procedure']} & {r['point']} & {r['round']} & {sci(r['r2'],4)} & {r['objective']:.9f} & {r['absolute_gap_pct']:.6f} & {sci(r['audit']['kkt_inf'])}"+r'\\')
lines += [r'\hline',r'\end{tabular}',r'\end{table*}']
table('hardware_section.tex','tab:ibm-outcomes','\n'.join(lines))
replace('hardware_section.tex','The reference costs are $0.6096397347$ for two buses and $0.5317106560$ for three buses.',
    'The reference costs are the native-model IPOPT values $0.609639734673$ for two buses and $0.531710655973$ for three buses.',
    'Unify the hardware outcome references')
replace('hardware_section.tex','ibm_reduced_trajectories.pdf','ibm_reduced_trajectories_ipopt.pdf','Recompute hardware cost-gap curves while retaining the existing plotted rounds')
replace('hardware_section.tex','With TNC, the IBM and local runs accept the same points, so the sampler no longer changes the result in these small cases.',
    r'With TNC, the IBM and local runs accept the same points, so the sampler no longer changes the result in these small cases. The three-bus refined endpoint has $r_{\mathrm{KKT}}=1.46\times10^{-5}$ despite its smaller primal residual; meeting the stated joint primal/cost criteria is not a stationarity or global-optimality certificate.',
    'Distinguish hardware primal accuracy from first-order optimality')

resource=r'''Following the separation of encoding and algorithmic resource costs in \cite{wu2026benchmarking}, we distinguish qubit count, logical compilation, potential construction, and hardware routing. With $M=2^m$ grid points in each of $d$ coordinates, binary encoding uses $q=dm$ qubits and represents $M^d$ points. Figure~\ref{fig:qhd-resource-blocks} shows state preparation and the kinetic/potential split steps. A dense implementation combines the full evolution into a $2^q\times2^q$ unitary. Generic dense synthesis has exponential $O(4^q)$ cost. A degree-one Walsh potential contains only one-qubit $Z$ rotations; it removes every cross-bit potential coupling. Higher-degree terms require parity networks and more two-qubit gates.

Table~\ref{tab:qhd-resource-scaling} gives a reproducible offline compilation comparison for representative coupled quadratic grid potentials, with four Strang steps, Qiskit 2.5.2, the same logical basis, and compiler settings for both methods. These are logical circuit counts, not additional hardware experiments or evidence of ACOPF accuracy. They are separate from the routed counts in Table~\ref{tab:ibm-sampling}. For the voltage-reduced 14-bus problem, $d=26$ and $M=4$ require 52 qubits but $4^{26}\simeq4.50\times10^{15}$ grid values. The degree-one template compiles to depth 47 and 234 CNOTs under all-to-all connectivity, but no exact 14-bus potential is evaluated. A dense unitary matrix alone would occupy about $3.25\times10^{32}$ bytes in complex128 storage. The small Walsh circuit is therefore not evidence that the full profiled potential can be implemented accurately or prepared cheaply.

\input{qhd_resource_table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.92\textwidth]{qhd_resource_blocks.pdf}
\caption{Logical QHD circuit blocks for $d$ registers of $m=\log_2M$ qubits. $A_M$ prepares each register, kinetic evolution acts register-wise, and the diagonal potential can couple registers. Degree-one Walsh truncation replaces the potential by separable $Z$ rotations. Adjacent half steps can be merged; the last diagonal phase is unnecessary for immediate computational-basis sampling. The diagram is not a routed gate-level circuit.}
\label{fig:qhd-resource-blocks}
\end{figure*}

\paragraph{Classical enumeration and a larger-scale workflow}
In the present experiments we classically profile every grid point before building the potential. The resulting table already reveals the exact grid minimizer; a classical enumeration baseline can select it directly without a quantum circuit. The hardware results therefore demonstrate candidate sampling and closed-loop integration on small grids, not an optimization speedup over enumeration. Merely profiling only the measured points would not solve the separate problem of constructing the quantum potential.

A larger-scale implementation would first need a structured potential circuit or an explicitly fitted approximation, with its classical training/evaluation cost and error recorded. After measurement, it could cache conditional solves only for the sampled voltage points and incumbent, evaluate the original nonlinear residuals, and refine the selected candidate. New samples could update the fitted model. This sampled-point profiling workflow avoids exhaustive post-measurement reconstruction, but it is a proposed extension, not the implementation evaluated here. Its potential-construction cost, approximation error, and total classical-plus-quantum work must be benchmarked before any scaling or advantage claim.'''
paragraph('hardware_section.tex','The quantum runs cover only these reduced subproblems.',resource,'Add resource analysis and explicitly acknowledge the enumeration baseline')

resources=json.loads((DATA/'resources/summary.json').read_text())
lines=[r'\begin{table*}[!t]',r'\caption{Offline logical resource comparison. Four Strang steps and register-wise state preparation; basis $\{R_z,\mathrm{SX},X,\mathrm{CX}\}$, all-to-all connectivity, optimization level 1, seed 19. Representative potentials use fixed seed 73021. Counts exclude routing, error correction and measurement. Large rows compile only a degree-one template; dense $O(4^q)$ entries are scaling estimates, not measured counts.}',r'\label{tab:qhd-resource-scaling}',r'\centering\footnotesize',r'\begin{tabular}{rrr|rr|rr|l}',r'\hline',r'$M$ & $d$ & Qubits $q$ & \multicolumn{2}{c|}{Dense synthesis} & \multicolumn{2}{c|}{Walsh degree 1} & Scope\\',r'& & & Depth & CNOTs & Depth & CNOTs & \\\hline']
for r in resources:
    dense=r['dense'];depth=str(dense['depth']) if dense else '$O(4^{'+str(r['qubits'])+'})$';cx=str(dense['two_qubit']) if dense else depth
    scope='Compiled representative grid' if dense else ('14-bus reduced template' if r['d']==26 else 'Structure-only template')
    lines.append(f"{r['M']} & {r['d']} & {r['qubits']} & {depth} & {cx} & {r['walsh']['depth']} & {r['walsh']['two_qubit']} & {scope}"+r'\\')
lines += [r'\hline',r'\end{tabular}',r'\end{table*}']
with (PAPER/'qhd_resource_table.tex').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines)+'\n')

# Remove the Discussion's blue added sentence, rather than merely recoloring it.
discussion=texts['main.tex'].index('\\section{Discussion}')
conclusion=texts['main.tex'].index('\\section{Conclusion}')
chunk=texts['main.tex'][discussion:conclusion]
updated=re.sub(r'\\newtext\{[^{}]*\}\s*','',chunk)
updated=updated.replace('That hardware control addresses','The hardware controls of Section~\\ref{sec:ibm-hardware} address')
texts['main.tex']=texts['main.tex'][:discussion]+updated+texts['main.tex'][conclusion:]
assert r'\newtext' not in updated
ops.append(dict(file='main.tex',reason='Remove the blue-added Discussion text'))

bib=texts['qhd_acopf_ref.bib']
extra=r'''

@inproceedings{saevarsson2022hardware,
  author = {S{\ae}varsson, Brynjar and Chatzivasileiadis, Spyros and J{\'o}hannsson, Hj{\"o}rtur and {\O}stergaard, Jacob},
  title = {Quantum Computing for Power Flow Algorithms: Testing on Real Quantum Computers},
  booktitle = {11th Bulk Power Systems Dynamics and Control Symposium (IREP)},
  year = {2022}, note = {Paper 54}, url = {https://arxiv.org/abs/2204.14028}
}
@article{feng2023noiseresilient,
  author = {Feng, Fei and Zhou, Yi-Fan and Zhang, Peng},
  title = {Noise-resilient quantum power flow},
  journal = {iEnergy}, volume = {2}, number = {1}, pages = {63--70}, year = {2023},
  doi = {10.23919/IEN.2023.0008}
}
@misc{kaseb2025hardwareloop,
  author = {Kaseb, Zeynab and Rane, Rahul and Leki{\'c}, Aleksandra and M{\"o}ller, Matthias and Khodaei, Amin and Palensky, Peter and Vergara, Pedro P.},
  title = {Quantum Hardware-in-the-Loop for Optimal Power Flow in Renewable-Integrated Power Systems},
  year = {2025}, eprint = {2505.13356}, archivePrefix = {arXiv}, url = {https://arxiv.org/abs/2505.13356}
}
'''
assert 'saevarsson2022hardware' not in bib
bib+=extra
protected=('Hamiltonian','Lagrangian','CVQLS','DC','Benders','ACOPF','QHDOPT','QHD','VQLS','IBM')
updated=[]
for line in bib.splitlines():
    if re.match(r'\s*title\s*=',line):
        for word in protected:
            line=re.sub(r'(?<![\w{])'+word+r'(?![\w}])','{'+word+'}',line,flags=re.IGNORECASE)
    updated.append(line)
texts['qhd_acopf_ref.bib']='\n'.join(updated)+'\n'
ops.append(dict(file='qhd_acopf_ref.bib',reason='Protect proper-name/acronym capitalization; add verified real-hardware power-flow sources'))

for name,text in texts.items():
    assert (PAPER/name).read_bytes()==ORIGINAL[name],f'Concurrent draft change: {name}'
    newline='\r\n' if b'\r\n' in ORIGINAL[name] else '\n'
    (PAPER/name).write_bytes(text.replace('\n',newline).encode('utf-8'))
    diff=''.join(difflib.unified_diff(ORIGINAL[name].decode().replace('\r\n','\n').splitlines(True),text.splitlines(True),fromfile='before/'+name,tofile='after/'+name))
    (BACKUP/(name+'.patch')).write_text(diff,encoding='utf-8')
with (BACKUP/'apply_report.json').open('x',encoding='utf-8') as stream:
    json.dump(dict(backup=str(BACKUP),operations=ops,experiment_results_modified=False,
        source_tables={name:hashlib.sha256((DATA/name).read_bytes()).hexdigest() for name in ('legacy_multiseed_ipopt_kkt.json','legacy_table_II_ipopt.json','hardware_points_ipopt_kkt.json')},
        pending='Paired legacy beam/SB runs for Tables III/IV are running; those two tables will be replaced from completed results, not fabricated.',
        hardware_experiments='No hardware repetitions, new grids or noisy simulations requested in excluded item 3 were run.'),stream,indent=2)
print(str(BACKUP))
