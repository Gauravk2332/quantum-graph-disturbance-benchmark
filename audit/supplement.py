"""Audit supplement: imports the unchanged v1 benchmark.py and follows protocol_supplement.json."""
import csv, json, sys, warnings
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import benchmark as b
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
warnings.filterwarnings('ignore', category=ConvergenceWarning)   # cap is part of the protocol
P = json.loads((HERE / 'protocol_supplement.json').read_text()); C1 = b.CFG

def edge_sums(x, a):
    l = 1 - x; deg = a.sum(-1)[:, None]
    f = [(l).sum(-1), (l * deg).sum(-1), (l**2).sum(-1), (l**2 * deg).sum(-1)]
    f += [np.einsum('bti,bij,btj->bt', l**p, a, l**q) for p, q in ((1, 1), (1, 2), (2, 2))]
    return np.concatenate(f, 1)

def tune(options, val_y=None):
    """options: iterable of (label, model, train, val, test). First best validation score wins."""
    best = None
    for label, model, tr, va, te in options:
        y = np.tile([0, 1], len(tr) // 2)
        model.fit(tr, y); s = b.metrics(model.decision_function(va))[:2]
        if best is None or s > best[0]: best = (s, label, model, te)
    s, label, model, te = best
    return model.decision_function(te), {'validation_rank': float(s[0]), 'validation_balanced': float(s[1]), 'choice': label}

def shots(d, params, n, rng):
    p = (np.sqrt(b.T) * b.phase_features(d[0], d[1], params).reshape(-1, b.T, b.N + 1))**2
    p /= p.sum(-1, keepdims=True)
    return (np.sqrt(rng.multinomial(n, p) / n) / np.sqrt(b.T)).reshape(len(p), -1)

def one_seed(k):
    s = P['noise']; ts, vs = C1['train_seeds'][k], C1['validation_seeds'][k]
    tr = b.observed(b.sample_pairs(C1['train_pairs'], ts), s); va = b.observed(b.sample_pairs(C1['validation_pairs'], vs), s)
    v1 = {m: b.choose_svm(tr, va, m) for m in ('edge', 'rewired', 'noedge', 'heat')}
    y = np.tile([0, 1], C1['train_pairs']); g = None
    for w, lr in C1['gnn_grid']:
        net = b.GNN(w, lr, ts).fit(tr[0], tr[1], y, ts); q = b.metrics(net.predict(va[0], va[1]))[:2]
        if g is None or q > g[0]: g = (q, net)
    te = b.observed(b.sample_pairs(P['test_pairs'], P['fresh_test_seed']), s)   # after all v1 fits
    out = {m: b.evaluate_model(m, f, *te) for m, f in v1.items()}; choice = {}
    out['heat_v1'] = out.pop('heat'); out['gnn'] = g[1].predict(te[0], te[1]); out['join_count'] = b.join_count(te[0], te[1]) - .5
    h = [b.heat(d[0], d[1]) for d in (tr, va, te)]; cut = 4 * b.T; G = P['heat_fair_grid']
    out['heat_fair'], choice['heat_fair'] = tune(([f, ker, C], make_pipeline(StandardScaler(), SVC(kernel=ker, C=C, max_iter=P['svm_max_iter'])), *[(q[:, :cut] if f == 'heat' else q) for q in h])
        for f in G['features'] for ker in G['kernel'] for C in G['C'])
    e = [edge_sums(d[0], d[1]) for d in (tr, va, te)]
    out['edge_sums'], choice['edge_sums'] = tune((C, make_pipeline(StandardScaler(), SVC(kernel='linear', C=C, max_iter=P['svm_max_iter'])), *e) for C in P['edge_sums']['C'])
    for n in P['shots_per_date']:
        rng = np.random.default_rng([P['shot_seed'], k, n]); opts = []
        for par in C1['quantum_grid']:
            f = [shots(d, par, n, rng) for d in (tr, va, te)]
            opts += [([*par, C], make_pipeline(StandardScaler(with_std=False), SVC(kernel='linear', C=C, max_iter=P['svm_max_iter'])), *f) for C in P['shot_C']]
        out[f'edge_{n}_shots'], choice[f'edge_{n}_shots'] = tune(opts)
    return ts, out, choice

if __name__ == '__main__':
    res = HERE / 'results_supplement'; res.mkdir(exist_ok=False)    # refuses to overwrite a finished run
    with Pool(4) as pool: runs = pool.map(one_seed, range(5), chunksize=1)
    rows = []; raw = []; rank = {}
    for ts, out, _ in runs:
        for m, s in out.items():
            r, acc, per = b.metrics(s); rows.append([ts, m, r, acc]); rank.setdefault(m, []).append(per)
            raw += [[ts, m, i, *map(float, q)] for i, q in enumerate(s.reshape(-1, 2))]
    for name, head, data in (('metrics.csv', ['train_seed', 'model', 'pair_rank', 'balanced_accuracy'], rows), ('pair_scores.csv', ['train_seed', 'model', 'pair', 'score_scattered', 'score_contiguous'], raw)):
        with (res / name).open('w', newline='') as f: w = csv.writer(f); w.writerow(head); w.writerows(data)
    (res / 'choices.json').write_text(json.dumps({str(t): c for t, _, c in runs}, indent=1))
    rng = np.random.default_rng(P['bootstrap']['seed']); B = P['bootstrap']['replicates']; summary = {'mean': {}, 'contrast': {}}
    for m in rank: summary['mean'][m] = {'pair_rank': round(float(np.mean(rank[m])), 4), 'balanced_accuracy': round(float(np.mean([r[3] for r in rows if r[1] == m])), 4), 'pair_rank_per_seed': [round(float(q.mean()), 4) for q in rank[m]]}
    for u, v in (('edge', 'rewired'), ('edge', 'heat_fair'), ('edge', 'edge_sums'), ('gnn', 'edge')):
        D = np.stack(rank[u]) - np.stack(rank[v]); n = D.shape[1]; d = D.mean(0)
        a = [d[rng.integers(n, size=n)].mean() for _ in range(B)]; c = [D[rng.integers(5, size=5)][:, rng.integers(n, size=n)].mean() for _ in range(B)]
        summary['contrast'][f'{u} minus {v}'] = {'difference': round(float(d.mean()), 4), 'ci95_pairs': np.quantile(a, [.025, .975]).round(4).tolist(), 'ci95_pairs_and_seeds': np.quantile(c, [.025, .975]).round(4).tolist()}
    (res / 'summary.json').write_text(json.dumps(summary, indent=1)); print(json.dumps(summary, indent=1))
