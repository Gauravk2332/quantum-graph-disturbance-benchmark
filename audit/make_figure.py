import json; from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
h=Path(__file__).resolve().parent; m=json.loads((h/'results_supplement/summary.json').read_text())['mean']
L=[('gnn','Trained GNN'),('edge_sums','Classical edge sums, linear SVM'),('edge','Quantum map, true edges (exact)'),('heat_fair','Heat diffusion, 16 settings'),('join_count','Join count'),('edge_65536_shots','Quantum map, 65,536 shots per date'),('edge_1024_shots','Quantum map, 1,024 shots per date'),('noedge','Quantum map, no edges'),('rewired','Quantum map, rewired edges')][::-1]
f,a=plt.subplots(figsize=(8.5,4.6)); v=[100*m[k]['pair_rank'] for k,_ in L]
a.barh([n for _,n in L],v,color=['#0072B2' if 'Quantum' in n else '#8A8F98' for _,n in L],height=.65)
for i,(k,_) in enumerate(L):
    s=[100*q for q in m[k]['pair_rank_per_seed']]; a.plot(s,[i]*5,'o',ms=3,color='black',alpha=.6); a.text(max(max(s),v[i])+1,i,f'{v[i]:.1f}%',va='center',fontsize=9)
a.axvline(50,color='black',ls=':',lw=1); a.set(xlim=(0,110),xlabel='Pair-ranking accuracy, % (dotted line: chance; dots: five training seeds)'); a.set_title('Fresh audit test set, 1,000 pairs, noise 0.2',fontsize=11)
for s in ('top','right'): a.spines[s].set_visible(False)
f.tight_layout(); f.savefig(h/'results_supplement/comparison.png',dpi=180)
