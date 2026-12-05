from pathlib import Path
import json,math,statistics as st,hashlib,difflib,shutil,importlib.util
from datetime import datetime,timezone,timedelta
ROOT=Path(r'C:/Users/zzhao3/.codex/visualizations/2026/11/23/01a20ac7-105f-7c61-b395-16810f9190f2/paused_repo_upload_20261204/repo');WORK=Path(__file__).resolve().parent;PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
rows=json.loads((WORK/'run_metrics.json').read_text());assert len(rows)==54
spec=importlib.util.spec_from_file_location('repeat_format',ROOT/'output/paper_ablation_revision_20261129/finalize_repeat_tables.py');fmt=importlib.util.module_from_spec(spec);spec.loader.exec_module(fmt)
def subset(bus,kind,w=1):
 rr=sorted([r for r in rows if r['bus']==bus and r['kind']==kind and (kind=='tnc' or r['width']==w)],key=lambda r:r['initial_index'])
 assert len(rr)==(4 if kind=='beam' and w==2 else 5);return rr
def col(rr,k,integer=False):return fmt.interval([r[k] for r in rr],integer)
def val(v):return '$'+fmt.number(v)+'$'
beam=[r'\begin{table*}[!t]',r'\caption{14-bus paired-start runs with beam widths 1 and 2 and TNC enabled. Numeric terminal metrics refer only to completed runs. The paused run has 341 completed rounds at its checkpoint. Best residual and signed IPOPT gap refer to the same best point; KKT refers to the actual final point. Solve time is completed-work time in hours. Initial point 0 is the original center.}',r'\label{tab:14bus-ablation}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{cc|l|r|r|r|r|r}',r'\hline',r'Initial & Beam & State & Rounds & Best $r_\infty$ & Best gap (\%) & Final $r_{\mathrm{KKT}}$ & Solve (h)\\\hline']
for i in range(5):
 for w in (1,2):
  found=[r for r in subset(14,'beam',w) if r['initial_index']==i]
  if found:
   r=found[0];beam.append(f'{i} & {w} & Complete & {r["rounds"]} & '+ ' & '.join((val(r['best_rinf']),val(r['best_gap_pct']),val(r['final_kkt_inf']),f'{r["solve_seconds"]/3600:.2f}'))+r'\\')
  else:beam.append(r'3 & 2 & Paused & 341$^{*}$ & -- & -- & -- & --\\')
 if i<4:beam.append(r'\hline')
beam.extend([r'\hline',r'\end{tabular}',r'\end{table*}'])
base=[r'\begin{table*}[!t]',r'\caption{Continuous-only TNC penalty versus single-stage width-1 SB+TNC, five paired nominal initial points per system. Entries are median [minimum, maximum]. Best residual and signed IPOPT gap refer to the same best point; KKT refers to the actual final point. $K_{10^{-4}}$ counts TNC updates or SB outer rounds. NR remains $+\infty$ in threshold statistics. Panel (b) reports completed-work solve time and nonlinear TNC merit evaluations; internal SB energy operations are included in solve time, not nfev.}',r'\label{tab:tnc-baseline}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'(a) Feasibility, cost, and first-order diagnostics\par\smallskip',r'\begin{tabular}{cl|r|r|r|r}',r'\hline',r'Case & Method & Best $r_\infty$ & Best gap (\%) & Final $r_{\mathrm{KKT}}$ & $K_{10^{-4}}$\\\hline']
for bus in (2,3,5,9,14):
 for kind,label in (('tnc','TNC'),('beam','SB+TNC')):
  rr=subset(bus,kind);base.append(f'{bus} & {label} & '+ ' & '.join((col(rr,'best_rinf'),col(rr,'best_gap_pct'),col(rr,'final_kkt_inf'),col(rr,'first_rinf_1e4',True)))+r'\\')
 base.append(r'\hline')
base.extend([r'\end{tabular}',r'\par\medskip',r'(b) Measured computational work\par\smallskip',r'\begin{tabular}{cl|r|r}',r'\hline',r'Case & Method & Solve time (s) & TNC nfev\\\hline'])
for bus in (2,3,5,9,14):
 for kind,label in (('tnc','TNC'),('beam','SB+TNC')):
  rr=subset(bus,kind);base.append(f'{bus} & {label} & '+col(rr,'solve_seconds')+' & '+col(rr,'tnc_nfev',True)+r'\\')
 base.append(r'\hline')
base.extend([r'\end{tabular}',r'\end{table*}'])
beam_body=r'''We compare beam widths $N=1$ and $N=2$ on the same five nominal initial points used by the matched proposal ablation. These repeats retain the original single-stage settings: $\rho_{\max}=512$, fixed $r=25$, 4096 SB agents, 42000 steps, native backend precision, and SB seed 42. They do not use adaptive stages or policy C. Each retained primal center supplies one linearized proposal problem, and the centers share one multiplier vector. At these widths, every retained coarse candidate may receive the original TNC refinement.

Table~\ref{tab:14bus-ablation} reports all five completed width-1 runs and the four completed width-2 runs individually. The remaining width-2 run was paused after 341 completed rounds; it is not counted as converged and has no terminal statistics. No completion-selected four-run median is presented as a five-point comparison. Width 1 reaches $r_\infty\leq10^{-4}$ in all five runs, first at a median of 67 rounds [66, 73], and stops after a median of 182 rounds [178, 184]. The four completed width-2 runs also reach $10^{-4}$, but these observations do not establish a systematic advantage for the wider beam. The incomplete paired run prevents a complete five-start ranking.

Fig.~\ref{fig:beam12-repeats} separates feasibility from objective gap. The curves show actual iterates, including late residual increases. A cost near the IPOPT reference is not sufficient for feasibility: the width-1 final $r_2$ median is $3.06\times10^{-4}$, although its final signed cost-gap median is only $0.0530\%$. These single-stage results are distinct from the polished runs in Section~\ref{sec:twostage}.

\input{paired_beam12_table}

\begin{figure*}[!t]
\centering
\includegraphics[width=0.98\textwidth]{14bus_beam12_paired.pdf}
\caption{14-bus paired-start histories for widths 1 and 2. (a) Actual Euclidean residual. (b) Signed objective gap to the native-model IPOPT reference on a linear vertical axis; the inset enlarges the late rounds. Thin curves are individual runs, and thick curves and shading give median and min--max only over the common observed prefix of all five histories. Completed runs are not padded. The dashed width-2 trajectory and open triangle denote the paused run, not a terminal result.}
\label{fig:beam12-repeats}
\end{figure*}'''
ratios=[];earlier=0;faster=0
for bus in (2,3,5,9,14):
 a=subset(bus,'tnc');b=subset(bus,'beam');by={r['initial_index']:r for r in a}
 ratios.append(st.median(r['solve_seconds']/by[r['initial_index']]['solve_seconds'] for r in b))
 faster+=st.median(r['solve_seconds'] for r in a)<st.median(r['solve_seconds'] for r in b)
 earlier+=st.median(r['first_rinf_1e4'] if r['first_rinf_1e4'] is not None else math.inf for r in b)<st.median(r['first_rinf_1e4'] if r['first_rinf_1e4'] is not None else math.inf for r in a)
tnc_hits=sum(r['best_rinf']<=1e-5 for r in rows if r['kind']=='tnc')
sb_hits=sum(r['best_rinf']<=1e-5 for r in rows if r['kind']=='beam' and r['width']==1)
assert tnc_hits==25 and sb_hits==15 and earlier==5 and faster==5
assert abs(min(ratios)/5151.416249564289-1)<1e-10 and abs(max(ratios)/31852.931836532276-1)<1e-10
baseline_body=r'''We compare the original TNC penalty baseline and the single-stage width-1 SB+TNC procedure at five paired nominal initial points on each of the 2-, 3-, 5-, 9-, and 14-bus systems. All 50 runs are complete. The five 14-bus width-1 runs are shared with Section~\ref{sec:beam}, not counted twice. Both methods use the same objective, residual model and engineering bounds. The four added perturbed starts satisfy these bounds. TNC projects an out-of-bounds supplied start; specifically, the original 14-bus reference voltage 1.06 is projected to the tight reference-bus bounds before its first solve, while the legacy SB trajectory retains the original center for reproducibility.

TNC uses the original seven penalty stages, from 128 to 524288, with at most 1800 merit evaluations per stage and the tolerances of Table~\ref{tab:settings}. A stage starts from the last point of its predecessor; the procedure stops after a stage whose best point has $r_\infty\leq10^{-5}$. It receives symbolic analytic derivatives of the same residual model. SB uses the fixed legacy settings in Section~\ref{sec:beam}. The starts are saved nominal points from Section~\ref{sec:exactqp-ablation}, but SB seed 42 and this single-stage protocol differ from that proposal ablation.

Table~\ref{tab:tnc-baseline} reports medians and min--max across the five starts. The best point minimizes $(r_\infty,r_2)$; its gap is evaluated at that same point. The final KKT diagnostic of \eqref{eq:opf-kkt-audit} is evaluated at the actual last point. Negative gaps do not certify improvement over a feasible reference. First-hit counts have method-specific units: one SB round includes proposal construction, sampling and refinement, whereas a TNC update belongs to a continuous penalty stage.

TNC reaches a best $r_\infty\leq10^{-5}$ in 25/25 runs, compared with 15/25 for SB+TNC. SB has a smaller median first-hit count at $10^{-4}$ on all five systems, but TNC has lower median measured solve time on all five. Median paired SB/TNC solve-time ratios range from $5.15\times10^3$ to $3.19\times10^4$. These measurements show no computational advantage for this SB-based procedure. They compare whole procedures; the controlled replacement in Section~\ref{sec:exactqp-ablation} isolates the proposal engine.

SB times sum completed outer rounds, including surrogate construction, sampling, ranking and refinement; TNC times cover all continuous penalty solves. Initial symbolic model/derivative compilation, queueing, checkpoint I/O and incomplete generations discarded on scheduler requeue are excluded. These are completed-work solve times, not total allocated GPU hours. SB uses an A100 and the baseline runs on CPU; concurrent cluster measurements are not isolated latency benchmarks. Nfev counts nonlinear TNC merit evaluations, not internal SB energy operations.

\input{paired_tnc_baseline_table}'''
original=(PAPER/'main.tex').read_bytes();before=original.decode().replace('\r\n','\n');text=before;ops=[]
def replace_section(label,body):
 global text
 a=text.index('\\label{'+label+'}')+len('\\label{'+label+'}');b=text.index('\\subsection{',a)
 old=text[a:b];new='\n'+body.strip()+'\n\n';text=text[:a]+new+text[b:]
 ops.append(dict(label=label,old_sha256=hashlib.sha256(old.encode()).hexdigest(),new_sha256=hashlib.sha256(new.encode()).hexdigest()))
replace_section('sec:beam',beam_body);replace_section('sec:baseline',baseline_body)
replacements=[('for the single-run 14-bus hybrid experiments and for the continuous-only baseline. The baseline uses SciPy~1.16.3.','for the legacy single-stage hybrid repeats and for the continuous-only baseline. The paired repeats use SciPy~1.11.4.'),('Settings of the single-run 14-bus hybrid experiments and the continuous-only TNC baseline.','Settings of the legacy single-stage hybrid repeats and the continuous-only TNC baseline.'),(r'Beam width / refinement limit & $1/1$, $2/2$, $5/3$, $10/3$ & One continuous trajectory per case\\',r'Beam width / refinement limit & $1/1$, $2/2$ & One continuous trajectory per start\\'),('In the single-run studies, the best iterate has','In the single-run studies and paired legacy repeats, the best iterate has'),('The beam comparison, the baseline comparison, and the 30-bus runs use one run per configuration.','The penalty-baseline comparison uses five paired initial points per system and fixed SB seed 42. The 14-bus width-2 comparison remains incomplete (four of five runs); its paused run is disclosed and no complete five-point summary is claimed. The earlier width-1 diagnostics and the 30-bus configurations remain single runs.')]
for old,new in replacements:
 assert old in text,repr(old);text=text.replace(old,new,1);ops.append(dict(exact_replace=old))
line=next(x for x in text.splitlines(True) if x.startswith('Coarse-only configuration &'))
text=text.replace(line,'',1);ops.append(dict(exact_delete=line))
assert 'Widths 5 and 10 refine' not in text and 'Width $10$, refinement disabled' not in text
stamp=datetime.now(timezone(timedelta(hours=-5))).strftime('%Y%m%d_%H%M%S');archive=PAPER/('revision_integrated_'+stamp);archive.mkdir()
for name in ('main.tex','main.pdf','REVISION_STATUS_20261129.md'):shutil.copy2(PAPER/name,archive/(Path(name).stem+'_before'+Path(name).suffix))
record=dict(mode='targeted LaTeX patch, no full re-emission',main_before_sha256=hashlib.sha256(original).hexdigest(),operations=ops,metrics_sha256=hashlib.sha256((WORK/'run_metrics.json').read_bytes()).hexdigest(),archive=str(archive),work=str(WORK),paused_runs_included_as_terminal=False,completed_baseline_runs=50,paired_time_ratios_by_bus=ratios)
(archive/'revision_patch.json').write_text(json.dumps(record,indent=2))
(archive/'main.patch').write_text(''.join(difflib.unified_diff(before.splitlines(True),text.splitlines(True),fromfile='before/main.tex',tofile='after/main.tex')),encoding='utf-8')
assert hashlib.sha256((PAPER/'main.tex').read_bytes()).hexdigest()==record['main_before_sha256']
for name,body in [('paired_beam12_table.tex',beam),('paired_tnc_baseline_table.tex',base)]:
 with (PAPER/name).open('x',encoding='utf-8') as stream:stream.write('\n'.join(body)+'\n')
(PAPER/'main.tex').write_bytes(text.replace('\n','\r\n' if b'\r\n' in original else '\n').encode())
(WORK/'INTEGRATION.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
