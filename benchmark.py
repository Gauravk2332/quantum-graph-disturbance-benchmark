"""Synthetic continuity-pattern classification. CPU only, no external data."""
import argparse, itertools, json, time, csv
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, expit
from scipy.linalg import expm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'protocol.json').read_text())
N=8; T=4
A=np.zeros((N,N))
for i in range(N):
    for j in range(i+1,N):
        if abs(i//4-j//4)+abs(i%4-j%4)==1: A[i,j]=A[j,i]=1
DEG=A.sum(1).astype(int)
PAIRS=list(itertools.combinations(range(N),2))
STRATA={}
for i,j in PAIRS:
    key=tuple(sorted([DEG[i],DEG[j]]))
    STRATA.setdefault(key,{0:[],1:[]})[int(A[i,j])].append((i,j))
STRATA={k:v for k,v in STRATA.items() if all(v.values())}
BITS=((np.arange(2**N)[:,None] >> np.arange(N)) & 1)
Z=1-2*BITS
HIST=np.eye(N+1)[BITS.sum(1)]
UPPER=np.triu_indices(N,1)

def sample_pairs(n, seed):
    """Each pair matches date, loss count, degrees, graph, and final noise.
    Noise independent between historical samples; common terminal noise.
    Rewire is a uniformly drawn within-degree permutation, independent of
    labels and losses, shared by paired samples."""
    r=np.random.default_rng(seed)
    latent=np.ones((2*n,T,N)); noise=r.normal(size=latent.shape)
    graphs=np.empty((2*n,N,N)); rewired=np.empty_like(graphs)
    keys=list(STRATA)
    truth=[]
    for k in range(n):
        deg=keys[r.integers(len(keys))]
        date=r.integers(T-1)
        perm=r.permutation(N)
        wrong=np.arange(N)
        for degree in np.unique(DEG):
            idx=np.flatnonzero(DEG==degree)
            wrong[idx]=r.permutation(idx)
        graph=A[np.ix_(perm,perm)]
        ar=A[np.ix_(wrong,wrong)][np.ix_(perm,perm)]
        for y in (0,1):
            i,j=STRATA[deg][y][r.integers(len(STRATA[deg][y]))]
            latent[2*k+y,date,np.isin(perm,[i,j])]=0
            graphs[2*k+y]=graph
            rewired[2*k+y]=ar
        noise[2*k+1,-1]=noise[2*k,-1]
        truth.append((date,deg))
    return latent,noise,graphs,rewired,truth

def observed(data,sigma):
    x,z,a,r,_=data
    return x+sigma*z,a,r

def phase_features(x, a, params, batch=128, edges=True):
    h,g,b=params
    hist=[]
    for start in range(0,len(x),batch):
        xs=x[start:start+batch]; adj=a[start:start+batch]
        # H on |0>^n; local field and commuting ZZ interactions.
        field=xs@Z.T
        if edges:
            zz=np.einsum('bi,ki->bk',adj[:,UPPER[0],UPPER[1]],Z[:,UPPER[0]]*Z[:,UPPER[1]],optimize=True)
            field=h*field+g*zz[:,None,:]
        else: field=h*field
        psi=np.exp(-1j*field)/np.sqrt(2**N)
        # Product of e^(-i beta X) on each qubit; little-endian bit convention.
        c=np.cos(b); s=-1j*np.sin(b)
        for q in range(N):
            v=psi.reshape(*psi.shape[:-1],-1,2,2**q)
            low=v[...,0,:].copy(); high=v[...,1,:].copy()
            v[...,0,:]=c*low+s*high
            v[...,1,:]=s*low+c*high
        prob=(np.abs(psi)**2)@HIST
        if not np.allclose(prob.sum(-1),1,atol=1e-12): raise ValueError("non-normalized probabilities")
        hist.append(prob)
    return np.sqrt(np.maximum(np.concatenate(hist),0)).reshape(len(x),-1)/np.sqrt(T)

def actual_dense(x,a,params):
    h,g,b=params
    # Independent dense Kronecker construction, index little-endian.
    I=np.eye(2); z=np.diag([1.,-1.]); X=np.array([[0,1],[1,0]])
    def op(q,m):
        o=np.array([[1.]])
        for k in reversed(range(N)): o=np.kron(o,m if k==q else I)
        return o
    zs=[op(i,z) for i in range(N)]
    ham=h*sum(x[i]*zs[i] for i in range(N))
    for i,j in PAIRS:
        if a[i,j]: ham+=g*(zs[i]@zs[j])
    # diagonal Hamiltonian; factorized mixer from explicit 2x2 dense exponential
    U=np.array([[1.+0j]])
    for i in range(N): U=np.kron(U,expm(-1j*b*X))
    state=U@(np.exp(-1j*np.diag(ham))/np.sqrt(2**N))
    return np.bincount(BITS.sum(1),weights=np.abs(state)**2,minlength=N+1)

def no_graph(x): return np.sort(x,axis=-1).reshape(len(x),-1)
def final_only(x): return np.sort(x[:,-1],axis=-1)
def join_count(x,a):
    loss=1-x
    return np.max(np.einsum('bti,bij,btj->bt',loss,a,loss)/2,axis=1)
def heat(x,a):
    lap=np.eye(N)[None,:,:]*a.sum(-1)[:,:,None]-a
    e,v=np.linalg.eigh(lap)
    c=np.einsum('btn,bnk->btk',1-x,v)
    powers=[(c*c*np.exp(-t*e[:,None,:])).sum(-1) for t in (0,.25,1,4)]
    return np.concatenate([np.stack(powers,-1).reshape(len(x),-1), no_graph(x)],axis=1)
def bayes(x,a,sigma):
    """Exact class likelihood under *marginal* known generator; no pair ID
    or latent loss locations. Prior on shared degree strata is uniform.
    Gaussian noise with independent historical coordinates."""
    if sigma==0: return join_count(x,a)-.5
    out=np.zeros(len(x))
    for k,(obs,adj) in enumerate(zip(x,a)):
        deg=adj.sum(-1).astype(int)
        sums=[[],[]]; loss=1-obs
        options={}
        for i,j in PAIRS:
            key=tuple(sorted([deg[i],deg[j]]))
            options.setdefault(key,{0:[],1:[]})[int(adj[i,j])].append((i,j))
        for key in STRATA:
            for y in (0,1):
                p=options[key][y]
                # Log likelihood ratio of flipping two entries from 1 to 0.
                scores=[(loss[t,i]+loss[t,j]-1)/sigma**2 for t in range(T-1) for i,j in p]
                sums[y].extend(np.array(scores)-np.log(len(p)*(T-1)*len(STRATA)))
        out[k]=logsumexp(sums[1])-logsumexp(sums[0])
    return out

def metrics(scores, threshold=0):
    q=scores.reshape(-1,2)
    delta=q[:,1]-q[:,0]
    rank=(delta>1e-9).astype(float)+.5*(np.abs(delta)<=1e-9)
    pred=(q>threshold)
    return rank.mean(), ((~pred[:,0]).mean()+pred[:,1].mean())/2, rank

class GNN:
    """Two learned spatial message-passing layers, sum pool, temporal linear head.
    NumPy backprop and Adam; no fixed feature extractor masquerading as GNN."""
    def __init__(self,width,lr,seed):
        r=np.random.default_rng(seed); self.lr=lr
        self.p=[r.normal(0,.4,(2,width)),np.zeros(width),
                r.normal(0,np.sqrt(1/width),(2*width,width)),np.zeros(width),
                r.normal(0,.15,(T*width,)),np.zeros(1)]
    @staticmethod
    def aggregate(a,x): return np.einsum('bij,btjh->btih',a,x,optimize=True)
    def forward(self,x,a):
        a=a/np.maximum(a.sum(-1,keepdims=True),1)
        u=(1-x)[...,None]
        v=np.concatenate([u,self.aggregate(a,u)],axis=-1)
        w,b,w2,b2,w3,b3=self.p
        z=v@w+b; h=np.maximum(z,0)
        n=np.concatenate([h,self.aggregate(a,h)],axis=-1)
        z2=n@w2+b2; h2=np.maximum(z2,0)
        pooled=h2.mean(2).reshape(len(x),-1)
        return pooled@w3+b3[0],(a,v,z,h,n,z2,pooled)
    def fit(self,x,a,y,seed):
        r=np.random.default_rng(seed); m=[np.zeros_like(p) for p in self.p]; v=[np.zeros_like(p) for p in self.p]; step=0
        for epoch in range(CFG['gnn_epochs']):
            order=r.permutation(len(y))
            for ids in np.array_split(order,7):
                yy=y[ids]; s,(adj,inp,z,h,n,z2,pool)=self.forward(x[ids],a[ids])
                err=(expit(s)-yy)/len(ids); w,b,w2,b2,w3,b3=self.p
                d3=pool.T@err; db3=np.array([err.sum()])
                d2=(err[:,None]*w3).reshape(len(ids),T,1,-1)/N*(z2>0)
                dw2=n.reshape(-1,n.shape[-1]).T@d2.reshape(-1,d2.shape[-1])
                db2=d2.sum((0,1,2))
                dh=d2@w2.T; dself,dneigh=np.split(dh,2,axis=-1)
                d1=(dself+self.aggregate(adj.transpose(0,2,1),dneigh))*(z>0)
                d1w=inp.reshape(-1,2).T@d1.reshape(-1,d1.shape[-1]); db1=d1.sum((0,1,2))
                step+=1
                for i,g in enumerate([d1w,db1,dw2,db2,d3,db3]):
                    m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                    self.p[i]-=self.lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
        return self
    def predict(self,x,a): return self.forward(x,a)[0]

def choose_svm(train,val,mode):
    xt,at,rt=train; xv,av,rv=val
    y=np.tile([0,1],len(xt)//2)
    best=None
    grid=CFG['quantum_grid'] if mode in ('edge','rewired','noedge') else [None]
    for params in grid:
        def feat(x,a,r):
            if mode=='heat': return heat(x,a)
            if mode=='history': return no_graph(x)
            if mode=='final': return final_only(x)
            return phase_features(x,r if mode=='rewired' else a,params,edges=mode!='noedge')
        tr,va=feat(xt,at,rt),feat(xv,av,rv)
        for C in CFG['svm_C']:
            model=make_pipeline(StandardScaler(with_std=mode not in ('edge','rewired','noedge')),SVC(kernel='linear' if params else 'rbf',C=C))
            model.fit(tr,y); score=metrics(model.decision_function(va))[:2]
            if best is None or score>best[0]: best=(score, params,C,model)
    return best

def evaluate_model(name,fit,x,a,r):
    _,params,C,model=fit
    if name=='heat': f=heat(x,a)
    elif name=='history': f=no_graph(x)
    elif name=='final': f=final_only(x)
    else: f=phase_features(x,r if name=='rewired' else a,params,edges=name!='noedge')
    return model.decision_function(f)

def run():
   t0=time.time()
   names=['edge','rewired','noedge','heat','history','final']
   trained=[]; choices=[]
   for ts,vs in zip(CFG['train_seeds'],CFG['validation_seeds']):
       tr=observed(sample_pairs(CFG['train_pairs'],ts),CFG['primary_noise'])
       va=observed(sample_pairs(CFG['validation_pairs'],vs),CFG['primary_noise'])
       models={name:choose_svm(tr,va,name) for name in names}
       best=None; y=np.tile([0,1],len(tr[0])//2)
       for width,lr in CFG['gnn_grid']:
           g=GNN(width,lr,ts).fit(tr[0],tr[1],y,ts)
           s=metrics(g.predict(va[0],va[1]))[:2]
           if best is None or s>best[0]: best=(s,width,lr,g)
       trained.append((ts,models,best))
       choices.append({"train_seed":ts,"svm":{k:{"validation_rank":v[0][0],"validation_balanced":v[0][1],"params":v[1],"C":v[2]} for k,v in models.items()},"gnn":{"validation_rank":best[0][0],"validation_balanced":best[0][1],"width":best[1],"lr":best[2]}})
       print("fit seed",ts,flush=True)
   (ROOT/'results'/'selected_models.json').write_text(json.dumps(choices,indent=2))
   data=sample_pairs(CFG['test_pairs'],CFG['test_seed'])
   records=[]; allrank={}; scoresfile=[]
   for sigma in CFG['noise_levels']:
       x,a,r=observed(data,sigma)
       fixed={'join_count':join_count(x,a)-.5,'bayes':bayes(x,a,sigma)}
       feature_cache={}
       for ts,models,g in trained:
           scores=fixed.copy()
           for name,fit in models.items():
               _,params,C,model=fit
               key=(name,tuple(params) if params else None)
               if key not in feature_cache:
                   feature_cache[key]= (heat(x,a) if name=='heat' else no_graph(x) if name=='history' else final_only(x) if name=='final' else phase_features(x,r if name=='rewired' else a,params,edges=name!='noedge'))
               scores[name]=model.decision_function(feature_cache[key])
           scores['gnn']=g[3].predict(x,a)
           for name,s in scores.items():
               rank,acc,per=metrics(s)
               records.append([sigma,ts,name,rank,acc])
               allrank[(sigma,ts,name)]=per
               if sigma==CFG['primary_noise']:
                   for i,(a0,a1) in enumerate(s.reshape(-1,2)): scoresfile.append([ts,name,i,a0,a1])
       print("evaluated noise",sigma,flush=True)
   def write_csv(name,headers,rows):
       with (ROOT/'results'/name).open('w',newline='') as f:
           w=csv.writer(f); w.writerow(headers); w.writerows(rows)
   write_csv('metrics.csv',['noise','train_seed','model','pair_rank','balanced_accuracy'],records)
   write_csv('primary_pair_scores.csv',['train_seed','model','pair','score_scattered','score_contiguous'],scoresfile)
   d=np.stack([allrank[(CFG['primary_noise'],ts,'edge')]-allrank[(CFG['primary_noise'],ts,'rewired')] for ts in CFG['train_seeds']])
   d=d.mean(0) # common held-out pairs; training seed variability shown separately
   rng=np.random.default_rng(CFG['bootstrap_seed'])
   boot=np.mean(d[rng.integers(len(d),size=(CFG['bootstrap_replicates'],len(d)))],axis=1)
   summary={'edge_minus_rewired_primary':float(d.mean()),'pair_bootstrap_95_CI':np.quantile(boot,[.025,.975]).tolist(),
            'elapsed_seconds':time.time()-t0,'test_pairs':len(d),'note':'CI conditional on five trained models; shared test pairs bootstrapped jointly, not 5000 independent observations.'}
   (ROOT/'results'/'summary.json').write_text(json.dumps(summary,indent=2))
   print(summary,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    if parser.parse_args().run: run()
