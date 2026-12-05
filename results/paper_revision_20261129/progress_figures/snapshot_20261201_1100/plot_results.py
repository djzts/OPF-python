from pathlib import Path
import csv,json
from datetime import datetime,timezone,timedelta
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[key]="1"
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
snapshot=json.loads((OUT/'snapshot.json').read_text())
runs=snapshot['runs']
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
colors=['#17669B','#207450','#C77C24','#9064A0','#BC4A44']
stamp=datetime.fromisoformat(snapshot['utc']).astimezone(timezone(timedelta(hours=-5))).strftime('%b %d, %Y %H:%M EST')
def select(bus,width=1,refine='on'):
    rows=sorted([r for r in runs if (r['bus'],r['width'],r['refine'])==(bus,width,refine)],key=lambda r:r['initial'])
    assert len(rows)==5
    return rows

def curves(ax,rows,color,label):
    nonempty=[r for r in rows if r['history']]
    for run in nonempty:
        h=run['history']; x=np.array([r['iter']+1 for r in h]); y=np.array([r['l2_norm_h'] for r in h])
        assert np.all(np.isfinite(y)) and np.all(y>0)
        ax.plot(x,y,color=color,lw=.65,alpha=.35)
        ax.scatter(x[-1],y[-1],s=15,color=color,marker='o' if run['completed'] else '>',zorder=4)
    if len(nonempty)==5:
        common=min(len(r['history']) for r in rows)
        ys=np.array([[h['l2_norm_h'] for h in r['history'][:common]] for r in rows])
        xs=np.array([h['iter']+1 for h in rows[0]['history'][:common]])
        assert all([h['iter'] for h in r['history'][:common]]==[h['iter'] for h in rows[0]['history'][:common]] for r in rows)
        ax.fill_between(xs,ys.min(axis=0),ys.max(axis=0),color=color,alpha=.13,lw=0)
        ax.plot(xs,np.median(ys,axis=0),color=color,lw=1.7,label=label)
    else:
        ax.plot([],[],color=color,lw=1.7,label=label)

def axes(ax):
    ax.set_yscale('log');ax.set_xlabel('Completed outer round');ax.set_ylabel(r'$r_2=\|h(x)\|_2$')
    for value in (1e-4,1e-5):ax.axhline(value,color='.45',lw=.7,ls='--',alpha=.6)
    ax.grid(axis='y',which='major',lw=.4,color='.86');ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)

fig,axs=plt.subplots(2,3,figsize=(10.5,6),layout='constrained')
for ax,bus,color in zip(axs.flat,(2,3,5,9,14),colors):
    rows=select(bus);assert all(r['completed'] for r in rows)
    curves(ax,rows,color,'Median and min–max');axes(ax)
    counts=[len(r['history']) for r in rows]
    ax.set_title(f'{bus}-bus: median {np.median(counts):.0f} rounds [{min(counts)}, {max(counts)}]',fontsize=9)
axs.flat[-1].axis('off')
axs.flat[-1].text(.03,.95,'All 25 single-beam runs complete\n\nSB + TNC, beam = 1\nOriginal single-stage settings, seed 42\nFive paired initial points per system\n\nThick line / band: median / min–max\nThin lines: individual histories\nDots: actual stopping points\n\nMedian / band shown only while\nall five histories exist; no padding.\nDashed lines: '+r'$10^{-4}$ and $10^{-5}$',va='top',linespacing=1.5,fontsize=9)
fig.suptitle('Single-beam convergence across five paired initial points',fontsize=12)
save(fig,'single_beam_convergence')

fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for x,bus,color in zip(range(1,6),(2,3,5,9,14),colors):
    counts=np.array([len(r['history']) for r in select(bus)])
    lo,med,hi=counts.min(),np.median(counts),counts.max()
    ax.vlines(x,lo,hi,color=color,lw=2);ax.hlines([lo,hi],x-.08,x+.08,color=color,lw=1.2)
    ax.scatter(x+np.linspace(-.16,.16,5),counts,s=36,color=color,edgecolor='white',lw=.5,zorder=4)
    ax.hlines(med,x-.24,x+.24,color='black',lw=2,zorder=5)
    ax.text(x,hi+23,f'{med:.0f} [{lo}, {hi}]',ha='center',fontsize=9)
ax.set(xticks=range(1,6),xticklabels=[f'{b}-bus' for b in (2,3,5,9,14)],ylabel='Total outer rounds at stopping',ylim=(50,565),xlim=(.4,5.6))
ax.set_title('Single beam + TNC: median [min, max] over five initial points',pad=12)
ax.grid(axis='y',color='.88',lw=.5);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
ax.text(.02,.97,'Dots: five individual runs   |   Black bar: median',transform=ax.transAxes,va='top',fontsize=8.5,color='.3')
save(fig,'single_beam_rounds')

fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained',sharey=True)
for w,color in zip((1,2,5,10),colors):
    rows=select(14,w);n=sum(r['completed'] for r in rows)
    curves(axs[0],rows,color,f'Beam {w}: {n}/5 complete')
rows=select(14,10,'off')
curves(axs[1],rows,colors[4],f'Beam 10: {sum(r["completed"] for r in rows)}/5 complete')
for ax in axs:
    axes(ax);ax.legend(loc='upper right',frameon=True,fontsize=8)
axs[0].set_title('(a) TNC refinement ON');axs[1].set_title('(b) TNC refinement OFF')
fig.suptitle('14-bus beam comparison — interim histories',fontsize=12)
fig.supxlabel('Snapshot: '+stamp+' | Bold/band: median/range over common prefix of all five histories.\nThin: individual histories; circles: completed; triangles: unfinished. No extrapolation.',fontsize=8)
save(fig,'14bus_beam_progress')
with (OUT/'history_snapshot.csv').open('x',newline='',encoding='utf-8') as stream:
    writer=csv.writer(stream);writer.writerow(['bus','width','refine','initial','completed','round','r2','rinf'])
    for run in runs:
        for h in run['history']:writer.writerow([run['bus'],run['width'],run['refine'],run['initial'],run['completed'],h['iter']+1,h['l2_norm_h'],h['max_abs_h']])
(OUT/'README.md').write_text('Read-only snapshot of native legacy-protocol beam histories. Source hashes are in snapshot.json. No existing results or manuscript files modified.\nSingle-beam stopping counts refer to entire completed runs, not first threshold hits. Residual curves show actual current r2, not best-so-far.\nMedian/range use only the common observed prefix of all five paired histories. Completed trajectories are not padded; incomplete ones are not extrapolated.\n14-bus wide-beam results are interim, not final comparisons.\nSnapshot: '+stamp,encoding='utf-8')
print(json.dumps(dict(folder=str(OUT),single_beam_runs=25,snapshot_utc=snapshot['utc'])))
