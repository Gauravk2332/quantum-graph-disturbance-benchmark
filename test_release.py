"""Checks of the saved supplementary evidence and the documented scope."""
import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path
import numpy as np
import benchmark as b

ROOT = Path(__file__).resolve().parent

class ReleaseChecks(unittest.TestCase):
    def test_fresh_scores_reproduce_metrics(self):
        p = ROOT / 'audit/results_supplement'
        by = defaultdict(list)
        with (p / 'pair_scores.csv').open() as f:
            for r in csv.DictReader(f):
                by[r['train_seed'], r['model']].append(
                    (int(r['pair']), float(r['score_scattered']), float(r['score_contiguous'])))
        with (p / 'metrics.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(by), len(rows))
        self.assertEqual(len(rows), 55)
        means = defaultdict(list)
        for r in rows:
            z = sorted(by[r['train_seed'], r['model']])
            self.assertEqual([a[0] for a in z], list(range(1000)))
            scores = np.array([a[1:] for a in z])
            delta = scores[:, 1] - scores[:, 0]
            ranking = np.where(abs(delta) <= 1e-9, .5, delta > 0).mean()
            acc = ((scores[:, 0] <= 0).mean() + (scores[:, 1] > 0).mean()) / 2
            self.assertAlmostEqual(ranking, float(r['pair_rank']))
            self.assertAlmostEqual(acc, float(r['balanced_accuracy']))
            means[r['model']].append((ranking, acc))
        summary = json.loads((p/'summary.json').read_text())['mean']
        for m, v in means.items():
            ranking, acc = np.mean(v, axis=0)
            self.assertAlmostEqual(round(ranking, 4), summary[m]['pair_rank'])
            self.assertAlmostEqual(round(acc, 4), summary[m]['balanced_accuracy'])

    def test_scope_and_rewiring_invariants(self):
        latent, noise, a, r, _ = b.sample_pairs(1000, 463201)
        loss = 1 - latent
        self.assertTrue(np.all(loss.sum(axis=(1, 2)) == 2))
        self.assertTrue(np.all((loss.sum(axis=1) == 0).sum(axis=1) == 6))
        np.testing.assert_array_equal(loss.sum(axis=2)[::2], loss.sum(axis=2)[1::2])
        np.testing.assert_array_equal(latent[::2, -1], latent[1::2, -1])
        np.testing.assert_array_equal(noise[::2, -1], noise[1::2, -1])
        np.testing.assert_array_equal(a.sum(-1), r.sum(-1))
        np.testing.assert_allclose(np.linalg.eigvalsh(a), np.linalg.eigvalsh(r), atol=1e-12)
        x = latent + 0.2 * noise
        np.testing.assert_allclose(b.join_count(x, a), b.join_count(x[:, ::-1], a))

    def test_frozen_protocol_comparison_limit(self):
        p = json.loads((ROOT/'protocol.json').read_text())
        s = json.loads((ROOT/'audit/protocol_supplement.json').read_text())
        self.assertEqual(max(p['svm_C']), 100000)
        self.assertEqual(max(s['shot_C']), 1000)
        self.assertNotEqual(p['test_seed'], s['fresh_test_seed'])

if __name__ == '__main__':
    unittest.main()
