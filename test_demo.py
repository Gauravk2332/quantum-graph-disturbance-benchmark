"""Checks that the published demo page shows the saved evidence, using circuit code separate from benchmark.py."""
import json
import re
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
GRID = {(i, j) for i in range(8) for j in range(i + 1, 8) if (j - i == 1 and i % 4 != 3) or j - i == 4}

def bit_count_distribution(x, edges, h, g, beta):
    """Uniform superposition, diagonal Z and ZZ phases, X rotations as one 256x256 matrix, then count ones."""
    z = np.array([[1 - 2 * (b >> q & 1) for q in range(8)] for b in range(256)])
    phase = h * z @ np.asarray(x) + g * sum((z[:, i] * z[:, j] for i, j in edges), np.zeros(256))
    rx = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
    mixer = np.eye(1)
    for _ in range(8):
        mixer = np.kron(mixer, rx)
    prob = abs(mixer @ np.exp(-1j * phase) / 16)**2
    return np.bincount((z == -1).sum(1), prob, 9)

class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / 'docs/index.html').read_text(encoding='utf-8')
        raw = re.search(r'<script id="dataset" type="application/json">(.*?)</script>', cls.html, re.S)[1]
        cls.raw, cls.d = raw, json.loads(raw)
        cls.summary = json.loads((ROOT / 'audit/results_supplement/summary.json').read_text())

    def test_page_is_built_from_template_and_data(self):
        self.assertEqual(self.raw, (ROOT / 'docs/demo-data.json').read_text(encoding='utf-8'))
        template = (ROOT / 'docs/index.template.html').read_text(encoding='utf-8')
        self.assertEqual(self.html, template.replace('__DATA__', self.raw))

    def test_results_and_fixed_text_match_saved_summary(self):
        self.assertEqual(self.d['results'], self.summary)
        m, c = self.summary['mean'], self.summary['contrast']['edge minus rewired']
        for key, name in (('stat-edge', 'edge'), ('stat-rewire', 'rewired'), ('stat-gnn', 'gnn')):
            shown = re.search(rf'id="{key}">([\d.]+)%', self.html)[1]
            self.assertEqual(shown, f"{100 * m[name]['pair_rank']:.2f}")
        lo, hi = c['ci95_pairs_and_seeds']
        self.assertIn(f"{100 * c['difference']:.2f} percentage points", self.html)
        self.assertIn(f"{100 * lo:.2f} to {100 * hi:.2f} points", self.html)

    def test_pairs_match_the_frozen_generator(self):
        import benchmark as b
        latent, noise, _, _, truth = b.sample_pairs(self.d['test_pairs'], self.d['test_seed'])
        x = latent + self.d['noise'] * noise
        self.assertEqual(len(self.d['pairs']), 8)
        for k, p in enumerate(self.d['pairs']):
            self.assertEqual(p['disturbance_date'], truth[k][0])
            for y in (0, 1):    # one relabelling is applied per pair, so compare each date as a multiset
                np.testing.assert_allclose(np.sort(p['observed'][y]), np.sort(x[2 * k + y]), atol=5.1e-5)

    def test_pair_invariants(self):
        degree = lambda edges: [sum(q in e for e in edges) for q in range(8)]
        for p in self.d['pairs']:
            t, latent = p['disturbance_date'], np.array(p['latent'])
            true, rewired = ([tuple(e) for e in p['maps'][m]['edges']] for m in ('true', 'rewired'))
            self.assertEqual(set(true), GRID)
            self.assertEqual((len(rewired), degree(rewired)), (10, degree(true)))
            self.assertEqual(p['maps']['none']['edges'], [])
            self.assertEqual(p['observed'][0][3], p['observed'][1][3])
            self.assertLess(t, 3)
            self.assertEqual((latent == 0).sum(), 4)
            lost = [tuple(int(i) for i in np.flatnonzero(latent[y, t] == 0)) for y in (0, 1)]
            self.assertEqual([len(q) for q in lost], [2, 2])
            self.assertEqual([q in GRID for q in lost], [False, True])

    def test_distributions_are_exact_circuit_output(self):
        for p in self.d['pairs']:
            for m in p['maps'].values():
                self.assertEqual(m['hist'][0][3], m['hist'][1][3])
                for y in (0, 1):
                    for t in range(4):    # observations in the page are rounded to four decimals
                        np.testing.assert_allclose(
                            bit_count_distribution(p['observed'][y][t], m['edges'], *self.d['settings']),
                            m['hist'][y][t], atol=2e-5)

if __name__ == '__main__':
    unittest.main()
