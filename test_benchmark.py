import unittest
import numpy as np
from benchmark import *
class Checks(unittest.TestCase):
    def setUp(self): self.data=sample_pairs(24,CFG['pilot_seed'])
    def test_pair_invariants(self):
        x,z,a,r,truth=self.data
        for k,(date,deg) in enumerate(truth):
            u,v=2*k,2*k+1
            np.testing.assert_array_equal(a[u],a[v])
            np.testing.assert_array_equal(r[u],r[v])
            np.testing.assert_array_equal(x[u,-1]+z[u,-1],x[v,-1]+z[v,-1])
            np.testing.assert_array_equal(x[u].sum(1),x[v].sum(1))
            for j,y in [(u,0),(v,1)]:
                loss=np.flatnonzero(x[j,date]==0)
                self.assertEqual(len(loss),2)
                self.assertEqual(tuple(sorted(a[j].sum(1)[loss])),deg)
                self.assertEqual(a[j,loss[0],loss[1]],y)
                np.testing.assert_array_equal(a[j].sum(1),r[j].sum(1))
    def test_degree_matched_strata(self):
        self.assertTrue(all(len(x[0]) and len(x[1]) for x in STRATA.values()))
    def test_rewire_exchangeability(self):
        # Exhaust all degree-preserving permutations; edge probability depends
        # only on degree stratum, never on original adjacency label.
        groups=[np.flatnonzero(DEG==d) for d in np.unique(DEG)]
        matrices=[]
        for pp in itertools.product(*(list(itertools.permutations(g)) for g in groups)):
            p=np.arange(N)
            for g,pg in zip(groups,pp): p[g]=pg
            matrices.append(A[np.ix_(p,p)])
        mean=np.mean(matrices,axis=0)
        for key,group in STRATA.items():
            vals=[mean[i,j] for y in (0,1) for i,j in group[y]]
            np.testing.assert_allclose(vals,vals[0],atol=1e-12)
    def test_determinism(self):
        for x,y in zip(self.data[:4],sample_pairs(24,CFG['pilot_seed'])[:4]): np.testing.assert_array_equal(x,y)
    def test_final_identical(self):
        x,a,r=observed(self.data,.2)
        np.testing.assert_array_equal(final_only(x)[::2],final_only(x)[1::2])
        self.assertEqual(metrics(final_only(x).sum(1))[0],.5)
    def test_no_graph_clean_pairs_identical(self):
        x,a,r=observed(self.data,0); np.testing.assert_array_equal(no_graph(x)[::2],no_graph(x)[1::2])
    def test_join_clean(self):
        x,a,r=observed(self.data,0); self.assertEqual(metrics(join_count(x,a)-.5)[:2],(1.,1.))
    def test_dense_independent(self):
        x,a,r=observed(self.data,.2); params=(.7,.55,.35)
        p=phase_features(x[:2],a[:2],params).reshape(2,T,N+1)**2*T
        for i in range(2):
            np.testing.assert_allclose(p[i,1],actual_dense(x[i,1],a[i],params),atol=1e-12)
    def test_kernel(self):
        x,a,r=observed(self.data,.2); f=phase_features(x,a,(.7,.55,.35)); k=f@f.T
        np.testing.assert_allclose(k,k.T,atol=1e-12)
        np.testing.assert_allclose(k.diagonal(),1,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(k).min(),-1e-10)
    def test_relabeling(self):
        x,a,r=observed(self.data,.2); p=np.random.default_rng(12).permutation(N)
        f=phase_features(x,a,(.7,.55,.35))
        g=phase_features(x[:,:,p],a[:,p,:][:,:,p],(.7,.55,.35))
        np.testing.assert_allclose(f,g,atol=1e-12)
    def test_nontrivial_edges(self):
        x,a,r=observed(self.data,0)
        f=phase_features(x,a,(.7,.55,.35)); g=phase_features(x,a,(.7,.55,.35),edges=False)
        self.assertGreater(np.max(np.abs(f-g)),1e-3)
    def test_zero_gamma(self):
        x,a,r=observed(self.data,.2)
        np.testing.assert_allclose(phase_features(x,a,(.7,0,.35)),phase_features(x,a,(.7,0,.35),edges=False),atol=1e-12)
    def test_bayes_clean(self):
        x,a,r=observed(self.data,0); self.assertEqual(metrics(bayes(x,a,0))[:2],(1.,1.))
    def test_gnn_permutation(self):
        x,a,r=observed(self.data,.2); p=np.random.default_rng(44).permutation(N); g=GNN(12,.01,15)
        np.testing.assert_allclose(g.predict(x,a),g.predict(x[:,:,p],a[:,p,:][:,:,p]),atol=1e-12)
    def test_gnn_gradient_learns(self):
        x,a,r=observed(sample_pairs(60,CFG['pilot_seed']),0); y=np.tile([0,1],60)
        g=GNN(12,.01,15); before=np.mean(np.logaddexp(0,g.predict(x,a))-y*g.predict(x,a))
        g.fit(x,a,y,15); after=np.mean(np.logaddexp(0,g.predict(x,a))-y*g.predict(x,a))
        self.assertLess(after,before)
    def test_seed_disjoint(self):
        seeds=CFG['train_seeds']+CFG['validation_seeds']+[CFG['test_seed'],CFG['pilot_seed']]
        self.assertEqual(len(seeds),len(set(seeds)))
if __name__=='__main__': unittest.main()
