"""Extra tests from the independent audit. Run from the package root: python -m unittest audit.test_audit -v"""
import itertools, sys, unittest
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as b
IU = np.triu_indices(8, 1)

class Audit(unittest.TestCase):
    def setUp(self): self.d = b.sample_pairs(30, 990001); self.x, self.a, self.r = b.observed(self.d, .2)
    def test_joint_rewiring_law(self):
        """The whole rewired graph with the two lost cells marked has the same law in both classes."""
        c, m = [0, 3, 4, 7], [1, 2, 5, 6]; graphs = []
        for p in itertools.permutations(c):
            for q in itertools.permutations(m):
                w = np.arange(8); w[c] = p; w[m] = q; graphs.append(b.A[np.ix_(w, w)].astype(int))
        uniq = Counter(g.tobytes() for g in graphs)
        def canon(g, i, j):
            o = [k for k in range(8) if k not in (i, j)]
            return min(g[np.ix_(p, p)][IU].tobytes() for e in ((i, j), (j, i)) for q in itertools.permutations(o) for p in [[*e, *q]])
        for v in b.STRATA.values():
            laws = []
            for y in (0, 1):
                t = Counter(); i, j = v[y][0]
                for g, n in uniq.items(): t[canon(np.frombuffer(g, dtype=int).reshape(8, 8), i, j)] += n
                laws.append(t)
            self.assertEqual(laws[0], laws[1])
    def test_gate_by_gate_circuit(self):
        """H, Rz, CNOT-Rz-CNOT and Rx gates applied one at a time, no shared code."""
        def one(s, U, q): return np.moveaxis(np.tensordot(U, s, ([1], [q])), 0, q)
        def cx(s, c, t):
            s = s.copy(); ix = [slice(None)] * 8; ix[c] = 1; s[tuple(ix)] = np.flip(s[tuple(ix)], axis=t - (t > c)); return s
        rz = lambda t: np.diag([np.exp(-1j * t), np.exp(1j * t)]); ones = np.indices((2,) * 8).sum(0).ravel()
        for h, g, be in b.CFG['quantum_grid']:
            f = b.phase_features(self.x[:2], self.a[:2], (h, g, be)).reshape(2, 4, 9)
            for k, t in ((0, 0), (1, 2)):
                s = np.zeros((2,) * 8, complex); s[(0,) * 8] = 1
                for q in range(8): s = one(one(s, np.array([[1, 1], [1, -1]]) / 2**.5, q), rz(h * self.x[k, t, q]), q)
                for i, j in zip(*np.where(np.triu(self.a[k]))): s = cx(one(cx(s, i, j), rz(g), j), i, j)
                for q in range(8): s = one(s, np.array([[np.cos(be), -1j * np.sin(be)], [-1j * np.sin(be), np.cos(be)]]), q)
                np.testing.assert_allclose(4 * f[k, t]**2, np.bincount(ones, (abs(s)**2).ravel(), 9), atol=1e-12)
    def test_gnn_backprop_finite_difference(self):
        """Gradients recovered from fit() (one full batch, first Adam moment) against central differences."""
        import inspect, textwrap
        src = textwrap.dedent(inspect.getsource(b.GNN.fit)).replace('np.array_split(order,7)', '[np.arange(len(y))]').replace("range(CFG['gnn_epochs'])", 'range(1)').replace('step+=1', 'step+=1; self.g=[d1w,db1,dw2,db2,d3,db3]')
        ns = dict(vars(b)); exec(src, ns); y = np.tile([0, 1], 30); g = b.GNN(12, .01, 15).fit(self.x, self.a, y, 0)
        loss = lambda: np.mean(np.logaddexp(0, g.predict(self.x, self.a)) - y * g.predict(self.x, self.a))
        def kinks(): c = g.forward(self.x, self.a)[1]; return np.concatenate([(c[2] > 0).ravel(), (c[5] > 0).ravel()])
        base = kinks(); num = []; smooth = []
        for p in g.p:
            q = np.zeros_like(p); k = np.ones(p.shape, bool)
            for ix in np.ndindex(p.shape):
                o = p[ix]; p[ix] = o + 1e-6; u = loss(); k[ix] &= (kinks() == base).all(); p[ix] = o - 1e-6; v = loss(); k[ix] &= (kinks() == base).all(); p[ix] = o; q[ix] = (u - v) / 2e-6
            num.append(q); smooth.append(k)
        ns['fit'](g, self.x, self.a, y, 0); checked = sum(k.sum() for k in smooth)
        self.assertGreater(checked, 370)    # of 385; a ReLU switching inside the step has no valid difference
        for u, v, k in zip(num, g.g, smooth): np.testing.assert_allclose(u[k], v[k], atol=1e-8)
    def test_bayes_brute_force(self):
        out = []
        for o, a in zip(self.x[:20], self.a[:20]):
            deg = a.sum(1); L = [[], []]; groups = {}
            for i, j in itertools.combinations(range(8), 2): groups.setdefault((tuple(sorted((deg[i], deg[j]))), int(a[i, j])), []).append((i, j))
            for (_, y), ps in groups.items():
                for t in range(3):
                    for p in ps: mu = np.ones((4, 8)); mu[t, list(p)] = 0; L[y].append(norm.logpdf(o, mu, .2).sum() - np.log(9 * len(ps)))
            out.append(logsumexp(L[1]) - logsumexp(L[0]))
        np.testing.assert_allclose(out, b.bayes(self.x[:20], self.a[:20], .2), atol=1e-8)
    def test_reported_scores_match_raw(self):
        import csv; root = Path(b.__file__).parent / 'results'; raw = {}
        for r in csv.DictReader((root / 'primary_pair_scores.csv').read_text().splitlines()): raw.setdefault((r['train_seed'], r['model']), []).append((float(r['score_scattered']), float(r['score_contiguous'])))
        n = 0
        for r in csv.DictReader((root / 'metrics.csv').read_text().splitlines()):
            if float(r['noise']) != .2: continue
            s = np.array(raw[r['train_seed'], r['model']]); d = s[:, 1] - s[:, 0]; n += 1
            self.assertAlmostEqual(np.where(abs(d) <= 1e-9, .5, d > 0).mean(), float(r['pair_rank'])); self.assertAlmostEqual(((s[:, 0] <= 0).mean() + (s[:, 1] > 0).mean()) / 2, float(r['balanced_accuracy']))
        self.assertEqual(n, 45)
if __name__ == '__main__': unittest.main()
