"""Derive static frontend data from the unchanged reviewed benchmark."""
import sys, itertools, json, csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import benchmark as b
protocol=json.loads((root/'audit/protocol_supplement.json').read_text())
summary=json.loads((root/'audit/results_supplement/summary.json').read_text())
data=b.sample_pairs(protocol['test_pairs'], protocol['fresh_test_seed'])
x,a,r=b.observed(data,protocol['noise'])
latent=data[0]
pairs=[]
for k in range(8):
    i=2*k
    # Find a deterministic mapping onto the reference grid by exact graph isomorphism.
    adj=a[i]
    deg=adj.sum(1)
    grid_perm=next(p for p in itertools.permutations(range(8)) if np.array_equal(deg[list(p)],b.DEG) and np.array_equal(adj[np.ix_(p,p)],b.A))
    p=list(grid_perm)
    maps={}
    for name,graph in [('true',a),('rewired',r),('none',np.zeros_like(a))]:
        mat=graph[i][np.ix_(p,p)]
        f=b.phase_features(x[i:i+2],graph[i:i+2],b.CFG['quantum_grid'][0]).reshape(2,4,9)
        maps[name]={'edges':[list(map(int,v)) for v in np.argwhere(np.triu(mat,1))],'hist':(4*f*f).round(9).tolist()}
    pairs.append({'index':k,'disturbance_date':int(data[4][k][0]),'observed':x[i:i+2][:,:,p].round(4).tolist(),'latent':latent[i:i+2][:,:,p].astype(int).tolist(),'maps':maps})
out={'results':summary,'pairs':pairs,'settings':b.CFG['quantum_grid'][0],'test_seed':protocol['fresh_test_seed'],'noise':protocol['noise'],'test_pairs':protocol['test_pairs'],'fits':len(b.CFG['train_seeds'])}
# UTF-8 and LF are explicit so that the output is the same on Windows, macOS and Linux.
docs=Path(__file__).resolve().parent
payload=json.dumps(out,separators=(',',':'))
(docs/'demo-data.json').write_text(payload,encoding='utf-8',newline='\n')
template=(docs/'index.template.html').read_text(encoding='utf-8')
(docs/'index.html').write_text(template.replace('__DATA__',payload),encoding='utf-8',newline='\n')
