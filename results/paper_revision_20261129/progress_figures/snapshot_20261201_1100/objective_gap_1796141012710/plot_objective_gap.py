from pathlib import Path
import os,json,csv
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
snap=json.loads((OUT.parent/'snapshot.json').read_text());runs=snap['runs']
refs=json.loads((OUT/'references.json').read_text())
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
colors=['#17669B','#207450','#C77C24','#9064A0','#BC4A44']
def select(bus,w=1,refine='on'):
    rows=sorted([r for r in runs if (r['bus'],r['width'],r['refine'])==(bus,w,refine)],key=lambda r:r['initial'])
    assert len(rows)==5;return rows

def values(run,metric):
    if metric=='r2':return np.array([r['l2_norm_h'] for r in run['history']])
    reference=refs[str(run['bus'])]['objective']
    return 100*(np.array([r['objective'] for r in run['history']])-reference)/abs(reference)

def curves(ax,rows,color,label,metric='gap'):
    for r in rows:
        if not r['history']:continue
        x=np.array([h['iter']+1 for h in r['history']]);y=values(r,metric)
        assert np.all(np.isfinite(y))
        ax.plot(x,y,color=color,lw=.65,alpha=.35)
        ax.scatter(x[-1],y[-1],s=15,color=color,marker='o' if r['completed'] else '>',zorder=4)
    common=min(len(r['history']) for r in rows)
    if common:
        x=np.array([h['iter']+1 for h in rows[0]['history'][:common]])
        y=np.array([values(r,metric)[:common] for r in rows])
        ax.fill_between(x,y.min(axis=0),y.max(axis=0),color=color,alpha=.13,lw=0)
        ax.plot(x,np.median(y,axis=0),lw=1.7,color=color,label=label)

def style(ax,metric='gap'):
    ax.set_xlabel('Completed outer round')
    if metric=='gap':
        ax.set_yscale('symlog',linthresh=1e-3,linscale=.7)
        ax.set_ylabel('Signed IPOPT cost gap (%)')
        ax.axhline(0,color='.2',lw=.7,ls='--')
    else:
        ax.set_yscale('log');ax.set_ylabel(r'$r_2=\|h(x)\|_2$')
        for threshold in (1e-4,1e-5):ax.axhline(threshold,color='.45',lw=.65,ls='--')
    ax.grid(axis='y',color='.86',lw=.4);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(2,3,figsize=(10.5,6.2),layout='constrained')
summary=[]
for ax,bus,color in zip(axs.flat,(2,3,5,9,14),colors):
    rows=select(bus);assert all(r['completed'] for r in rows)
    curves(ax,rows,color,'Median / range');style(ax);ax.set_title(f'{bus}-bus, beam 1 + TNC')
    finals=[values(r,'gap')[-1] for r in rows]
    residuals=[values(r,'r2')[-1] for r in rows]
    summary.append(dict(bus=bus,median_final_gap_pct=float(np.median(finals)),min_final_gap_pct=min(finals),max_final_gap_pct=max(finals),median_final_r2=float(np.median(residuals))))
axs.flat[-1].axis('off')
axs.flat[-1].text(.03,.98,'Gap = 100 '+r'$(f-f_{\mathrm{IPOPT}})/|f_{\mathrm{IPOPT}}|$'+'\n\n25 completed single-beam runs\nFive paired initial points per case\nOriginal single-stage settings\n\nThick / band: median / min–max\nThin: individual trajectories\nDots: actual stopping points\nNo padding after stopping\n\nSigned symmetric-log axis\n(linear for '+r'$|\mathrm{gap}|<0.001\%$'+')\n\nNegative gap at an infeasible point\nis not evidence of a better solution.',va='top',fontsize=9,linespacing=1.4)
fig.suptitle('Single-beam objective gap to native-model IPOPT',fontsize=12)
save(fig,'single_beam_objective_gap')

fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for w,color in zip((1,2,5,10),colors):
    rows=select(14,w);label=f'Beam {w}: {sum(r["completed"] for r in rows)}/5 complete'
    curves(axs[0,0],rows,color,label,'gap');curves(axs[1,0],rows,color,label,'r2')
rows=select(14,10,'off');label=f'Beam 10: {sum(r["completed"] for r in rows)}/5 complete'
curves(axs[0,1],rows,colors[4],label,'gap');curves(axs[1,1],rows,colors[4],label,'r2')
for col in (0,1):
    style(axs[0,col],'gap');style(axs[1,col],'r2')
    axs[0,col].legend(loc='best',fontsize=8)
axs[0,0].set_title('TNC refinement ON');axs[0,1].set_title('TNC refinement OFF')
fig.suptitle('14-bus: cost gap and feasibility — interim histories',fontsize=12)
fig.supxlabel('Snapshot: Dec 1, 2026 11:00 EST. Median/range over the common observed prefix only.\nCircles: completed; triangles: unfinished. Negative gap does not establish optimality.',fontsize=8)
save(fig,'14bus_objective_gap_and_residual')
(OUT/'final_single_beam_summary.json').write_text(json.dumps(summary,indent=2))
with (OUT/'objective_gap_history.csv').open('x',newline='',encoding='utf-8') as stream:
    writer=csv.writer(stream);writer.writerow(['bus','width','refine','initial','completed','round','objective','ipopt_reference','signed_gap_pct','r2'])
    for r in runs:
        for h,gap in zip(r['history'],values(r,'gap')):
            writer.writerow([r['bus'],r['width'],r['refine'],r['initial'],r['completed'],h['iter']+1,h['objective'],refs[str(r['bus'])]['objective'],gap,h['l2_norm_h']])
print(json.dumps(summary),flush=True)
