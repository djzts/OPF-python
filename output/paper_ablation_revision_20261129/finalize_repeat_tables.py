# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: digest, initialize, number, interval, replace_table.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""Update only the authorized repeat tables, with a manuscript hash precondition."""
from pathlib import Path
from datetime import datetime
import argparse
import difflib
import hashlib
import json
import math
import re
import shutil
import statistics as st
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'results/paper_revision_20261129'
PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
GUARD=DATA/'deployment/manuscript_before_repeat_tables.json'

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def initialize():
    record={n:digest(PAPER/n) for n in ('main.tex','hardware_section.tex','ablation_exactqp_section.tex','ablation_exactqp_table.tex','qhd_acopf_ref.bib','qhd_resource_table.tex')}
    with GUARD.open('x',encoding='utf-8') as stream:json.dump(record,stream,indent=2)

def number(v):
    if v is None or not math.isfinite(v):return r'\mathrm{NR}'
    if v==0:return '0'
    if abs(v)>=1e-2 and abs(v)<1e5:return f'{v:.3g}'
    m,e=f'{v:.2e}'.split('e');return m+r'\!\times\!10^{'+str(int(e))+'}'

def interval(values,integer=False):
    values=[math.inf if v is None else float(v) for v in values]
    a,b,c=st.median(values),min(values),max(values)
    if integer:
        fmt=lambda v:r'\mathrm{NR}' if not math.isfinite(v) else f'{int(v)}'
        return '$'+fmt(a)+r'\, ['+fmt(b)+','+fmt(c)+']$'
    if math.isfinite(a) and a!=0:
        exponent=math.floor(math.log10(abs(a)))
        if exponent<-2 or exponent>4:
            scale=10.**exponent
            fmt=lambda v:f'{v/scale:.3g}' if math.isfinite(v) else r'\mathrm{NR}'
            return '$'+fmt(a)+r'\, ['+fmt(b)+','+fmt(c)+r']\!\times\!10^{'+str(exponent)+'}$'
    return '$'+number(a)+r'\, ['+number(b)+','+number(c)+']$'

def replace_table(text,label,new):
    anchor=text.index('\\label{'+label+'}')
    begin=list(re.finditer(r'\\begin\{table\*?\}',text[:anchor]))[-1]
    env='table*' if '*' in begin.group() else 'table'
    end=text.index('\\end{'+env+'}',anchor)+len('\\end{'+env+'}')
    return text[:begin.start()]+new+text[end:]

def replace_subsection_body(text,label,new_body):
    anchor=text.index('\\label{'+label+'}')+len('\\label{'+label+'}')
    next_heading=text.index('\\subsection{',anchor)
    return text[:anchor]+'\n'+new_body.strip()+'\n\n'+text[next_heading:]

def main():
    p=argparse.ArgumentParser();p.add_argument('--initialize-guard',action='store_true');args=p.parse_args()
    if args.initialize_guard:initialize();return
    marker=json.loads((DATA/'BENCHMARKS_COMPLETE.json').read_text())
    assert marker['beam_runs']==45 and marker['tnc_runs']==25 and marker['preflight_float64_excluded']
    expected=json.loads(GUARD.read_text())
    for name,sha in expected.items():
        if digest(PAPER/name)!=sha:raise RuntimeError(f'Manuscript changed during the repeats: {name}; retain new data and rebase the localized table patch before applying.')
    source=DATA/'reports/native_precision/run_metrics.json'
    rows=json.loads(source.read_text());assert len(rows)==70
    for row in rows:assert digest(DATA/row['path'])==row['source_sha256']
    def members(bus,kind,width=1,refine='on'):
        selected=[r for r in rows if r['bus']==bus and r['kind']==kind and (kind=='tnc' or (r['width'],r['refine'])==(width,refine))]
        assert len(selected)==5;return selected
    def column(rr,key,integer=False):return interval([r[key] for r in rr],integer)
    beam=[r'\begin{table*}[!t]',r'\caption{14-bus single-stage beam repeats over five paired initial points. Entries are median [minimum, maximum]; NR is retained as $+\infty$ in threshold statistics. Hits count $r_\infty\leq10^{-4}$ at least once. Costs/gaps belong to the best $(r_\infty,r_2)$ point, whereas $r_{\mathrm{KKT}}$ is audited at the actual final point. All gaps use native-model IPOPT.}',r'\label{tab:14bus-ablation}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{2pt}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{rc|c|r|r|r|r|r|r}',r'\hline',r'Width & TNC & Hits & First $10^{-4}$ & Best $r_\infty$ & Best gap (\%) & Final $r_{\mathrm{KKT}}$ & Solve time (s) & TNC nfev\\\hline']
    for width,refine in ((10,'off'),(1,'on'),(2,'on'),(5,'on'),(10,'on')):
        rr=members(14,'beam',width,refine);hits=sum(r['first_rinf_1e4'] is not None for r in rr)
        beam.append(f'{width} & {refine} & {hits}/5 & '+ ' & '.join((column(rr,'first_rinf_1e4',True),column(rr,'best_rinf'),column(rr,'best_gap_pct'),column(rr,'final_kkt_inf'),column(rr,'solve_seconds'),column(rr,'tnc_nfev',True)))+r'\\')
    beam += [r'\hline',r'\end{tabular}}',r'\end{table*}']
    baseline=[r'\begin{table*}[!t]',r'\caption{Paired TNC penalty and width-1 SB+TNC repeats, five nominal initial points per case. Entries are median [minimum, maximum]. Best feasibility and signed IPOPT gaps refer to the same selected point; KKT refers to the actual final point. $K_{10^{-4}}$ counts TNC optimizer steps or SB outer rounds, respectively. Solve times exclude model setup and queueing. Nfev counts nonlinear TNC merit evaluations; internal SB energy operations are included in wall time, not this evaluation count.}',r'\label{tab:tnc-baseline}',r'\centering\scriptsize',r'\setlength{\tabcolsep}{2pt}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{cl|r|r|r|r|r|r}',r'\hline',r'Case & Method & Best $r_\infty$ & Best gap (\%) & Final $r_{\mathrm{KKT}}$ & $K_{10^{-4}}$ & Solve time (s) & TNC nfev\\\hline']
    for bus in (2,3,5,9,14):
        for kind,label in (('tnc','TNC penalty'),('beam','SB+TNC')):
            rr=members(bus,kind)
            baseline.append(f'{bus} & {label} & '+' & '.join((column(rr,'best_rinf'),column(rr,'best_gap_pct'),column(rr,'final_kkt_inf'),column(rr,'first_rinf_1e4',True),column(rr,'solve_seconds'),column(rr,'tnc_nfev',True)))+r'\\')
        baseline.append(r'\hline')
    baseline += [r'\end{tabular}}',r'\end{table*}']
    original=(PAPER/'main.tex').read_bytes();text=original.decode('utf-8').replace('\r\n','\n')
    text=replace_table(text,'tab:14bus-ablation','\n'.join(beam))
    text=replace_table(text,'tab:tnc-baseline','\n'.join(baseline))
    # Replace the bodies while retaining their heading and label, including the
    # corresponding table so the operation cannot delete an unrelated float.
    beam_body=r'''We repeat the five original 14-bus configurations on the five nominal initial points of Section~\ref{sec:exactqp-ablation}: width 10 without refinement, and widths 1, 2, 5, and 10 with refinement. The legacy single-stage settings are retained: $\rho_{\max}=512$, fixed $r=25$, 4096 SB agents, 42000 steps, native backend precision, seed 42, and the original stopping and contraction rules. There is no policy-C stage. At most $\min(N,3)$ candidates are refined, and the retained primal beam has width $N$ with a shared multiplier vector. This protocol differs from the two-stage proposal ablation.

Table~\ref{tab:14bus-ablation} reports variation across the five starts, not sampler-seed variance. Threshold nonattainment remains in the statistics. The budget limit on refinement is held fixed beyond width 3, so the comparison changes search breadth without granting every candidate a continuous correction. Best-point feasibility, final KKT, solve time and nonlinear TNC evaluations are reported separately.

'''+ '\n'.join(beam)
    text=replace_subsection_body(text,'sec:beam',beam_body)
    faster_cases=0;round_cases=0;ratios=[]
    for bus in (2,3,5,9,14):
        tnc=members(bus,'tnc');sb=members(bus,'beam')
        if st.median(r['solve_seconds'] for r in tnc)<st.median(r['solve_seconds'] for r in sb):faster_cases+=1
        a=st.median(math.inf if r['first_rinf_1e4'] is None else r['first_rinf_1e4'] for r in sb)
        b=st.median(math.inf if r['first_rinf_1e4'] is None else r['first_rinf_1e4'] for r in tnc)
        round_cases+=a<b
        by={r['initial_index']:r for r in tnc}
        ratios.append(st.median(r['solve_seconds']/by[r['initial_index']]['solve_seconds'] for r in sb))
    tnc_hits=sum(r['best_rinf']<=1e-5 for r in rows if r['kind']=='tnc')
    sb_hits=sum(r['best_rinf']<=1e-5 for r in rows if r['kind']=='beam' and r['width']==1 and r['refine']=='on')
    baseline_body=r'''We repeat the original TNC penalty baseline and the single-stage width-1 SB+TNC procedure at the same five nominal initial points on each of the 2-, 3-, 5-, 9-, and 14-bus systems. The 14-bus width-1 repeats are shared with Section~\ref{sec:beam}; they are not counted as additional trials. TNC uses the original seven penalty stages, from 128 to 524288, with at most 1800 evaluations per stage, and stops after a stage whose best point has $r_\infty\leq10^{-5}$. It receives the symbolic analytic gradient of the same residual model. SB uses the legacy single-stage settings and fixed seed 42. TNC clips an out-of-bounds supplied start; in particular, the legacy 14-bus reference voltage is projected before its first TNC solve, whereas the SB path retains the original center for reproducibility. The other four starts already satisfy the engineering bounds.

The best point minimizes $(r_\infty,r_2)$, and its cost gap is computed at that same point. Final $r_{\mathrm{KKT}}$ is evaluated independently at the actual last point. Table~\ref{tab:tnc-baseline} adds measured solve time and nonlinear TNC merit evaluations to the method-specific update counts. SB time is the sum of completed outer-round measurements, including proposal construction and sampling, ranking and refinement; TNC time covers all penalty stages. Setup, queueing, checkpoint serialization and any incomplete generations discarded on scheduler requeue are excluded. The time is therefore completed-work solve time, not total allocated GPU time. Sampler energy operations are not TNC merit evaluations, and concurrent measurements are not isolated latency benchmarks.

'''+f'TNC reaches a best $r_\\infty\\leq10^{{-5}}$ in {tnc_hits}/25 runs; the width-1 SB procedure does so in {sb_hits}/25. The SB median first-hit count at $10^{{-4}}$ is smaller in {round_cases}/5 systems, but these counts have different units. TNC has lower median measured solve time in {faster_cases}/5 systems; the median paired SB/TNC time ratios range from {min(ratios):.3g} to {max(ratios):.3g} across systems. Thus update counts alone do not establish a computational advantage. This comparison concerns whole procedures; Section~\\ref{{sec:exactqp-ablation}} isolates proposal replacement inside an identical outer loop.\n\n'+'\n'.join(baseline)
    text=replace_subsection_body(text,'sec:baseline',baseline_body)
    old='The beam comparison, the baseline comparison, and the 30-bus runs use one run per configuration.'
    assert old in text
    text=text.replace(old,'The 30-bus configurations use one run each. The beam and penalty-baseline repeats use five paired initial points with fixed SB seed 42.')
    text=text.replace('The baseline uses SciPy~1.16.3.','The paired baseline repeats use SciPy~1.11.4.')
    archive=PAPER/('revision_repeat_tables_'+datetime.now().strftime('%Y%m%d_%H%M%S'));archive.mkdir()
    shutil.copy2(PAPER/'main.tex',archive/'main_before.tex')
    if (PAPER/'main.pdf').exists():shutil.copy2(PAPER/'main.pdf',archive/'main_before.pdf')
    assert digest(PAPER/'main.tex')==expected['main.tex']
    (PAPER/'main.tex').write_bytes(text.replace('\n','\r\n' if b'\r\n' in original else '\n').encode())
    (archive/'main.patch').write_text(''.join(difflib.unified_diff(original.decode().replace('\r\n','\n').splitlines(True),text.splitlines(True),fromfile='before/main.tex',tofile='after/main.tex')),encoding='utf-8')
    build=archive/'build';build.mkdir();shutil.copy2(PAPER/'qhd_acopf_ref.bib',build)
    def command(args,cwd):
        r=subprocess.run(args,cwd=cwd,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
        with (archive/(args[0]+'_'+str(len(list(archive.glob(args[0]+'*.log'))))+'.log')).open('x',encoding='utf-8') as stream:stream.write(r.stdout)
        if r.returncode:raise RuntimeError(f'{args[0]} failed; see {archive}')
    latex=['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error',f'-output-directory={build}','main.tex']
    command(latex,PAPER);command(['bibtex','main'],build);command(latex,PAPER);command(latex,PAPER)
    log=(build/'main.log').read_text(errors='replace')
    if 'Overfull \\hbox' in log or 'undefined references' in log or 'undefined citations' in log:raise RuntimeError('LaTeX layout/reference issue requires review')
    import fitz
    document=fitz.open(build/'main.pdf');alltext=''.join(p.get_text() for p in document)
    assert 'still open' not in alltext and 'Hardware Demonstration' in alltext
    qa=archive/'rendered';qa.mkdir()
    for i,page in enumerate(document):page.get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(str(qa/f'page_{i+1:02d}.png'))
    shutil.copy2(build/'main.pdf',PAPER/'main.pdf')
    package=PAPER/('ACOPF_2026_Overleaf_'+archive.name.removeprefix('revision_repeat_tables_')+'.zip')
    used=set()
    for filename in ('main.tex','hardware_section.tex','ablation_exactqp_section.tex','ablation_exactqp_table.tex','qhd_resource_table.tex'):
        used.add(Path(filename))
        for figure in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',(PAPER/filename).read_text()):
            used.add(Path('Pictures')/figure)
    used.add(Path('qhd_acopf_ref.bib'))
    used.add(Path('figure_sources/qhd_resource_blocks.tex'))
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for relative in sorted(used):z.write(PAPER/relative,str(relative).replace('\\','/'))
    record=dict(paper=str(PAPER),archive=str(archive),pdf=str(PAPER/'main.pdf'),rendered=str(qa),
        overleaf_package=str(package),
        source_metrics_sha256=digest(source),source_markers=marker,pages=len(document),
        native_precision=True,preflight_excluded=True,tnc_hits=tnc_hits,sb_hits=sb_hits,
        tnc_lower_time_cases=faster_cases,paired_time_ratio_by_case=ratios,
        manual_visual_review_required=True,experiment_results_modified=False)
    with (DATA/'MANUSCRIPT_TABLES_UPDATED.json').open('x',encoding='utf-8') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()
