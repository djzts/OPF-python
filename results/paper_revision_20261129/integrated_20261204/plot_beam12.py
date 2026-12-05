from pathlib import Path
import os,json
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
ROOT=Path(r'C:/Users/zzhao3/.codex/visualizations/2026/11/23/01a20ac7-105f-7c61-b395-16810f9190f2/paused_repo_upload_20261204/repo');PAPER=Path(r'C:\Users\zzhao3\Documents\QHD LALM ACOPF 2026-clean')
DATA=ROOT/'results/paper_revision_20261129/paused_20261205T001451Z/beam_legacy/14bus'
ref=json.loads((ROOT/'results/ablation_exactqp/reference/14bus.json').read_text())['objective']
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':8,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(7.15,2.65),layout='constrained')
zoom=inset_axes(axs[1],width='47%',height='43%',loc='lower right',borderpad=1)
for width,color in ((1,'#17669B'),(2,'#207450')):
 rows=[]
 for i in range(5):
  folder=DATA/f'w{width}_on'/f'init_{i}';done=(folder/'result.json').exists()
  h=json.loads((folder/('history.json' if done else 'partial_history.json')).read_text())
  x=np.array([v['iter']+1 for v in h]);r2=np.array([v['l2_norm_h'] for v in h]);gap=100*(np.array([v['objective'] for v in h])-ref)/abs(ref)
  for ax,y in ((axs[0],r2),(axs[1],gap),(zoom,gap)):
   ax.plot(x,y,color=color,lw=.6,alpha=.38 if done else .75,ls='-' if done else '--')
   ax.scatter(x[-1],y[-1],s=11,marker='o' if done else '^',facecolors=color if done else 'white',edgecolors=color,lw=.7,zorder=4)
  rows.append((x,r2,gap))
 common=min(len(v[0]) for v in rows)
 for ax,pos in ((axs[0],1),(axs[1],2),(zoom,2)):
  y=np.array([v[pos][:common] for v in rows]);x=rows[0][0][:common]
  ax.fill_between(x,y.min(axis=0),y.max(axis=0),color=color,alpha=.12,lw=0)
  ax.plot(x,np.median(y,axis=0),color=color,lw=1.3,label=f'Beam {width} ({5 if width==1 else 4}/5 complete)')
axs[0].set_yscale('log');axs[0].set_ylabel(r'$r_2=\|h(x)\|_2$')
axs[0].axhline(1e-4,color='.5',ls=':',lw=.6);axs[0].axhline(1e-5,color='.5',ls=':',lw=.6)
axs[0].legend(loc='upper right',fontsize=7,frameon=False)
axs[1].set_ylabel('Signed IPOPT gap (%)');axs[1].axhline(0,color='.45',ls=':',lw=.6)
zoom.set(xlim=(60,345),ylim=(-.015,.125));zoom.tick_params(labelsize=5.5);zoom.set_title('Late rounds (linear)',fontsize=6,pad=2)
zoom.axhline(0,color='.5',lw=.5,ls=':')
for ax in axs:
 ax.set_xlabel('Completed outer round');ax.grid(axis='y',color='.86',lw=.4);ax.spines[['top','right']].set_visible(False)
axs[0].set_title('(a) Feasibility');axs[1].set_title('(b) Objective gap (linear)')
fig.savefig(PAPER/'Pictures/14bus_beam12_paired.pdf',bbox_inches='tight')
fig.savefig(Path(__file__).parent/'14bus_beam12_paired.png',dpi=200,bbox_inches='tight')
print('Figure created',flush=True)
