# HANDOVER-NOTE: Visualization script reading saved numerical results or logs and plotting convergence/comparisons.
# I/O and run instructions: the matching file page under QHD_project_website/pages/code/.
"""Plot verified completed single-beam stopping counts, preserving old figures."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/paper_revision_20261129/progress_figures'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT.mkdir(parents=True, exist_ok=False)
ROUNDS = {2:[102,97,94,109,92],3:[182,204,247,297,256],
          5:[359,395,347,494,399],9:[182,188,432,181,185],
          14:[183,182,178,184,180]}
meta = dict(protocol='Original single-stage SB, beam=1 + TNC, seed42; five paired initial points',
            source='Read-only server result.json round counts, verified 2026-12-01; values ordered by initial_index0..4',
            metric='Total completed outer rounds at stopping; not first threshold hit',rounds=ROUNDS)
(OUT/'source_data.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
with (OUT/'source_data.csv').open('x',newline='',encoding='utf-8') as stream:
    writer=csv.writer(stream);writer.writerow(['bus','initial_index','total_outer_rounds'])
    for bus,values in ROUNDS.items():
        for i,value in enumerate(values):writer.writerow([bus,i,value])
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'stix','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
colors=['#17669B','#207450','#C77C24','#9064A0','#BC4A44']
for x,(bus,values),color in zip(range(1,6),ROUNDS.items(),colors):
    values=np.array(values);median=np.median(values)
    ax.vlines(x,values.min(),values.max(),color=color,lw=2,zorder=2)
    ax.hlines([values.min(),values.max()],x-.075,x+.075,color=color,lw=1.2)
    offsets=np.array([-.17,-.085,0,.085,.17])
    for i,(offset,value) in enumerate(zip(offsets,values)):
        ax.scatter(x+offset,value,s=38,c=color,marker='o',edgecolors='white',lw=.6,zorder=4)
        ax.annotate(str(value),(x+offset,value),xytext=(0,7 if i%2==0 else -14),textcoords='offset points',ha='center',fontsize=7.5,color=color)
    ax.hlines(median,x-.25,x+.25,color='black',lw=2.1,zorder=5)
    ax.text(x,values.max()+35,f'Median {median:.0f}',ha='center',fontsize=9)
ax.set(xticks=range(1,6),xticklabels=[f'{b}-bus' for b in ROUNDS],ylabel='Total outer rounds at stopping',ylim=(50,570),xlim=(.45,5.55))
ax.set_title('Single-beam SB + TNC: five paired initial points',pad=12)
ax.grid(axis='y',color='.88',lw=.6);ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.text(.01,.98,'Dots: individual runs   |   Black: median   |   Colored line: min–max',transform=ax.transAxes,va='top',fontsize=8.5,color='.3')
fig.savefig(OUT/'single_beam_rounds.pdf')
fig.savefig(OUT/'single_beam_rounds.png',dpi=200)
plt.close(fig)
print(OUT,flush=True)
