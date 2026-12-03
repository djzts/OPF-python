# HANDOVER-NOTE: Project helper code. Use the existing documentation, functions, parameters, and I/O calls below as the behavioral reference.
# Reading entry points: schematic, diagnostics, hardware_gaps, circuit, grid.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
# Contains a __main__ entry point; review CLI/default settings, dependencies, and the working directory before running.
"""New vector assets and native-IPOPT figure data; preserve old figures."""
from pathlib import Path
import csv
import importlib.util
import json
import sys
import types
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ablation_experiment import ROOT,OUT as ABLATION,write_json,sha
from paper_revision_benchmarks import OUT

PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
ASSETS=OUT/'assets_v1'
ASSETS.mkdir(parents=True,exist_ok=True)

def schematic():
    target=ASSETS/'sb_search_interface.pdf'
    if target.exists(): return
    plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,3,figsize=(7.15,2.35),layout='constrained')
    a=np.linspace(0,1,180);X,Y=np.meshgrid(a,a)
    Z=(X-.48)**2+1.5*(Y-.47)**2+.035*np.sin(8*X)*np.cos(6*Y)
    blue='#17669B';green='#207450'
    for ax in axs:
        ax.contour(X,Y,Z,levels=8,colors='.78',linewidths=.55)
        ax.add_patch(Rectangle((0,0),1,1,fill=False,color='.2',lw=.8))
        ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),aspect='equal',xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set_visible(False)
    def grid(ax,x0,y0,width):
        for t in np.linspace(0,width,10):
            ax.plot([x0+t,x0+t],[y0,y0+width],c='.67',lw=.4)
            ax.plot([x0,x0+width],[y0+t,y0+t],c='.67',lw=.4)
        ax.add_patch(Rectangle((x0,y0),width,width,fill=False,color='.15',lw=.8))
    grid(axs[0],.05,.05,.9)
    coarse=np.array([.75,.65]);refined=np.array([.54,.43])
    axs[0].scatter(*coarse,s=23,c=blue,zorder=4);axs[0].scatter(*refined,s=23,c=green,zorder=4)
    axs[0].annotate('',refined,coarse,arrowprops=dict(arrowstyle='->',color=green,lw=1.1))
    axs[0].text(.59,.75,r'$x_k^{\mathrm{SB}}$',color=blue)
    axs[0].text(.33,.31,r'$x_k^{\mathrm{CRF}}$',color=green)
    axs[0].text(.06,.97,r'$\mathcal{B}_k$',va='bottom')
    grid(axs[1],.34,.23,.4)
    axs[1].scatter(*refined,s=20,c=green,zorder=4)
    axs[1].scatter(.65,.54,s=20,c=blue,zorder=4)
    axs[1].annotate('',(.48,.48),(.65,.54),arrowprops=dict(arrowstyle='->',color=green,lw=1.1))
    axs[1].text(.31,.69,r'$\mathcal{B}_{k+1}$')
    centers=[(.5,.5),(.54,.52),(.52,.51),(.5,.49)]
    for center,width,color in zip(centers,[.9,.6,.35,.18],['.6','.4',blue,green]):
        axs[2].add_patch(Rectangle((center[0]-width/2,center[1]-width/2),width,width,fill=False,ec=color,lw=1.2))
    axs[2].scatter(.5,.49,s=23,c=green,zorder=4)
    for ax,title in zip(axs,['(a) SB proposal and TNC correction','(b) Contracted proposal box','(c) Successive search boxes']):
        ax.set_title(title,fontsize=8.1,pad=6)
    fig.savefig(target);fig.savefig(target.with_suffix('.png'),dpi=220);plt.close(fig)

def diagnostics():
    target=ASSETS/'3bus_sb_convergence_ipopt.pdf'
    if target.exists():return
    original=ROOT/'plot_qhd_convergence_diagnostics.py'
    source=original.read_text(encoding='utf-8')
    source=source.replace('QHD objective - standard objective','SB objective - IPOPT reference')
    source=source.replace('L2 distance to standard','L2 distance to IPOPT point')
    module=types.ModuleType('paper_sb_diagnostics');module.__file__=str(original)
    sys.modules[module.__name__]=module
    exec(compile(source,str(original),'exec'),module.__dict__)
    case=module.load_case(3,ROOT)
    ref=json.loads((ABLATION/'reference/3bus.json').read_text())
    assert np.linalg.norm(case.h(np.asarray(ref['x'])))<1e-8
    log=ROOT/'logs/before-multi-beam/Buses-3_06-13-2026_01-17-16.txt'
    records=module.parse_log(log,case)
    history=[module.record_iteration_metrics(row,ref,case) for row in records]
    history.sort(key=lambda row:(row['iteration'],row['answer_type']!='coarse'))
    assert len(history)==1530
    module.write_history_csv(history,ASSETS/'3bus_sb_ipopt_metrics.csv')
    png,pdf,_=module.plot_convergence_diagnostics(history,ref,'3-bus',ASSETS)
    pdf.rename(target);png.rename(target.with_suffix('.png'))
    write_json(ASSETS/'3bus_figure_provenance.json',dict(source_log=str(log),source_sha256=sha(log),
        source_plotter_sha256=sha(original),reference_sha256=sha(ABLATION/'reference/3bus.json'),
        records=len(history),changes='Only display naming and reference point/objective; original logged iterates unchanged'),exclusive=True)

def hardware_gaps():
    target=ASSETS/'hardware_comparison_trajectories.csv'
    original=PAPER/'hardware_comparison_trajectories.csv'
    rows=list(csv.DictReader(original.open()))
    refs={b:json.loads((ABLATION/'reference'/f'{b}bus.json').read_text())['objective'] for b in (2,3)}
    for row in rows:
        reference=refs[int(row['buses'])]
        row['relative_gap']=abs(float(row['objective'])-reference)/abs(reference)
    if not target.exists():
        with target.open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    spec=importlib.util.spec_from_file_location('paper_hardware_plot',PAPER/'plot_hardware_trajectories.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ASSETS;(ASSETS/'Pictures').mkdir(exist_ok=True)
    plt.rcdefaults()
    if (ASSETS/'Pictures/ibm_reduced_trajectories.pdf').exists(): return
    module.plot()
    write_json(ASSETS/'hardware_gap_provenance_v2.json',dict(source=str(original),source_sha256=sha(original),
        reference_costs=refs,hardware_jobs_submitted=0,experiment_trajectories_changed=False,
        plot_round_range_changed=False,note='Existing plotting range retained; only reference denominator recomputed.'),exclusive=True)

def circuit():
    target=ASSETS/'qhd_resource_blocks.tex'
    if target.exists():return
    tex=r'''\documentclass[tikz,border=5pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\usetikzlibrary{fit,positioning,decorations.pathreplacing}
\begin{document}
\begin{tikzpicture}[font=\small,x=1cm,y=1cm]
\foreach \y/\j in {0/1,-.75/2,-2/\mathit d}{
  \node[anchor=east] at (-.15,\y) {$|0\rangle^{\otimes m}$};
  \draw (-.05,\y)--(1.35,\y);
  \draw[fill=blue!7] (.1,\y-.22) rectangle (1.25,\y+.22);
  \node at (.67,\y) {$A_M^{(\j)}$};
  \draw (1.25,\y)--(7.95,\y);
  \draw[fill=green!8] (3.3,\y-.23) rectangle (4.95,\y+.23);
  \node at (4.12,\y) {$e^{-i\Delta t\,a_j K_M}$};
  \draw[fill=white] (7.35,\y-.22) rectangle (7.8,\y+.22);
  \draw (7.42,\y-.1) arc[start angle=180,end angle=0,radius=.14];
  \draw[->] (7.56,\y-.1)--(7.66,\y+.12);
}
\node at (.67,-1.35) {$\vdots$};\node at (4.12,-1.35) {$\vdots$};
\draw[fill=orange!9] (1.65,.35) rectangle (2.95,-2.35);
\node[rotate=90] at (2.30,-1) {$e^{-i\Delta t\,b_j\widetilde F_k/2}$};
\draw[fill=orange!9] (5.3,.35) rectangle (6.6,-2.35);
\node[rotate=90] at (5.95,-1) {$e^{-i\Delta t\,b_j\widetilde F_k/2}$};
\draw[decorate,decoration={brace,amplitude=5pt}] (1.58,.55)--(6.68,.55)
 node[midway,yshift=15pt] {Repeat for $j=1,\ldots,L$};
\node[align=center] at (.67,-2.9) {Prepare\\registers};
\node[align=center] at (2.3,-2.9) {Potential\\half step};
\node[align=center] at (4.12,-2.9) {Register-wise\\kinetic step};
\node[align=center] at (5.95,-2.9) {Potential\\half step};
\node[align=center] at (7.6,-2.9) {Measure\\grid indices};
\end{tikzpicture}
\end{document}
'''
    with target.open('x',encoding='utf-8') as stream:stream.write(tex)

if __name__=='__main__':
    schematic();diagnostics();hardware_gaps();circuit()
    print(f'Generated new assets under {ASSETS}',flush=True)
