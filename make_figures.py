import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark import A, STRATA
root=Path(__file__).resolve().parent
r=list(csv.DictReader((root/'results/metrics.csv').open()))
names=['edge','rewired','noedge','heat','join_count','gnn','history','final','bayes']
colors=['#0072B2','#D55E00','#777777','#009E73','#CC79A7','#E69F00','#56B4E9','#BBBBBB','#000000']
fig,ax=plt.subplots(figsize=(9,5))
for n,c in zip(names,colors):
    levels=sorted(set(float(x['noise']) for x in r))
    vals=[np.mean([float(x['pair_rank']) for x in r if x['model']==n and float(x['noise'])==s]) for s in levels]
    ax.plot(levels,vals,'o-',label=n,color=c,linewidth=1.8)
ax.set(xlabel='Gaussian observation noise (σ)',ylabel='Matched-pair ranking accuracy',ylim=(.35,1.025),title='Frozen models: adjacency sensitivity under observation noise')
ax.axhline(.5,color='gray',linestyle=':',linewidth=.8); ax.grid(alpha=.2)
ax.legend(ncol=3,fontsize=8,loc='lower left'); fig.tight_layout();fig.savefig(root/'results/noise_curve.png',dpi=180);plt.close(fig)
stratum=next(iter(STRATA)); fig,axs=plt.subplots(1,2,figsize=(8,3))
for y,ax in enumerate(axs):
    losses=STRATA[stratum][y][0]
    xy=np.array([[i%4,-i//4] for i in range(8)])
    xy=np.array([[i%4,-(i//4)] for i in range(8)])
    for i,j in zip(*np.where(np.triu(A,1)>0)): ax.plot(*xy[[i,j]].T,color='#9ca3af',zorder=1)
    for i,(x,z) in enumerate(xy):
        ax.scatter(x,z,s=600,c='#c2410c' if i in losses else '#15803d',zorder=2,edgecolors='white')
        ax.text(x,z,str(i),ha='center',va='center',color='white',fontsize=9,zorder=3)
    ax.set_title('Contiguous clearing' if y else 'Scattered gaps');ax.axis('off');ax.set_xlim(-.4,3.4);ax.set_ylim(-1.4,.4);ax.set_aspect('equal')
fig.suptitle('Same loss count and degree stratum, different adjacency\nHistorical observation only; final observations match',fontsize=11)
fig.tight_layout();fig.savefig(root/'results/pair_example.png',dpi=180);plt.close(fig)
