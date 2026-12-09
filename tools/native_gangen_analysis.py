"""
Native-protocol GANGen analysis from scores.csv (raw logits): single models vs logit-average fusion,
with a paired bootstrap that resamples SHARED real images jointly across subsets.

Real images repeated across subsets (same decoded-pixel sha256) are resampled once per cluster of subsets
that share them, so subsets are not treated as independent when they are not.

Usage:
    python tools/native_gangen_analysis.py --dir results/native_gangen/native --n_boot 1000
"""
import os, csv, argparse
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

METRICS = ['acc', 'real_acc', 'fake_acc', 'ap', 'auc', 'f1']
EPS = 1e-7


def load(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r['subset'], r['relpath'])] = (int(r['label']), float(r['logit']), r['sha256'])
    return d


def wmetrics(y, z, w):
    """Weighted metrics at logit threshold 0; w = bootstrap multiplicity."""
    p = z > 0
    tp = np.sum(w * (p & (y == 1))); tn = np.sum(w * (~p & (y == 0)))
    fp = np.sum(w * (p & (y == 0))); fn = np.sum(w * (~p & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn)
    return {'acc': (tp + tn) / w.sum(), 'real_acc': tn / (tn + fp), 'fake_acc': rec,
            'ap': average_precision_score(y, z, sample_weight=w),
            'auc': roc_auc_score(y, z, sample_weight=w),
            'f1': 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def clusters(real_hashes):
    """Union-find over subsets that share any real image hash."""
    par = {s: s for s in real_hashes}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    owner = {}
    for s, hs in real_hashes.items():
        for h in hs:
            if h in owner:
                par[find(s)] = find(owner[h])
            else:
                owner[h] = s
    out = defaultdict(list)
    for s in real_hashes:
        out[find(s)].append(s)
    return list(out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/native_gangen/native')
    ap.add_argument('--a', default='NPR')
    ap.add_argument('--b', default='npr_adaptive_aug')
    ap.add_argument('--n_boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/native_gangen/analysis.csv')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    A = load(os.path.join(args.dir, args.a, 'scores.csv'))
    B = load(os.path.join(args.dir, args.b, 'scores.csv'))
    assert A.keys() == B.keys(), 'image sets differ'
    subs = sorted({k[0] for k in A})
    za, zb, y, hsh = {}, {}, {}, {}
    for s in subs:
        keys = sorted(k for k in A if k[0] == s)
        y[s] = np.array([A[k][0] for k in keys])
        za[s] = np.array([A[k][1] for k in keys]); zb[s] = np.array([B[k][1] for k in keys])
        hsh[s] = np.array([A[k][2] for k in keys])
    systems = {
        args.a: za, args.b: zb,
        'fusion_logit': {s: (za[s] + zb[s]) / 2 for s in subs},
        # clipped-probability fusion, for the raw-vs-clipped question
        'fusion_prob': {s: _logit((_sig(za[s]) + _sig(zb[s])) / 2) for s in subs},
    }

    real_h = {s: set(hsh[s][y[s] == 0]) for s in subs}
    groups = clusters(real_h)
    print('independent real-image clusters:', [sorted(g) for g in groups])

    # unique real hashes per cluster -> index, for joint resampling
    cl_index = []
    for g in groups:
        uni = sorted(set().union(*[real_h[s] for s in g]))
        cl_index.append((g, {h: i for i, h in enumerate(uni)}, len(uni)))

    def mean_metrics(sys_z, wts):
        acc = defaultdict(list)
        for s in subs:
            for m, v in wmetrics(y[s], sys_z[s], wts[s]).items():
                acc[m].append(v)
        return {m: float(np.mean(v)) for m, v in acc.items()}

    ones = {s: np.ones(len(y[s])) for s in subs}
    point = {n: mean_metrics(z, ones) for n, z in systems.items()}

    boot = {n: {m: [] for m in METRICS} for n in systems}
    for _ in range(args.n_boot):
        wts = {}
        for s in subs:  # fake images: independent within each subset
            w = np.zeros(len(y[s]))
            f = np.flatnonzero(y[s] == 1)
            np.add.at(w, rng.choice(f, len(f)), 1)
            wts[s] = w
        for g, idx, n_uni in cl_index:  # real images: one multinomial draw per cluster, shared by its subsets
            cnt = rng.multinomial(n_uni, np.full(n_uni, 1 / n_uni))
            for s in g:
                r = np.flatnonzero(y[s] == 0)
                wts[s][r] = cnt[[idx[h] for h in hsh[s][r]]]
        for n, z in systems.items():
            for m, v in mean_metrics(z, wts).items():
                boot[n][m].append(v)

    rows = []
    for base in (args.a, args.b):
        for n in ('fusion_logit', 'fusion_prob'):
            for m in METRICS:
                d = np.array(boot[n][m]) - np.array(boot[base][m])
                lo, hi = np.percentile(d, [2.5, 97.5])
                p = min(1.0, 2 * min((np.sum(d <= 0) + 1), (np.sum(d >= 0) + 1)) / (len(d) + 1))
                rows.append({'system': n, 'vs': base, 'metric': m,
                             'base': f'{point[base][m]*100:.2f}', 'fused': f'{point[n][m]*100:.2f}',
                             'diff': f'{(point[n][m]-point[base][m])*100:+.2f}',
                             'ci95_low': f'{lo*100:+.2f}', 'ci95_high': f'{hi*100:+.2f}', 'p_boot': f'{p:.4f}'})
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print('\nmean over 9 GANGen subsets (native, threshold 0):')
    for n in systems:
        print(f'  {n:18s}' + ' '.join(f'{m}={point[n][m]*100:6.2f}' for m in METRICS))
    print('\nper-subset acc:')
    for s in subs:
        print(f'  {s:11s}' + ' '.join(f'{n}={wmetrics(y[s], z[s], ones[s])["acc"]*100:6.2f}' for n, z in systems.items()))
    print('\npaired bootstrap (diff, 95% CI, p):')
    for r in rows:
        if r['metric'] in ('acc', 'auc', 'ap'):
            print(f"  {r['system']:12s} vs {r['vs']:17s} {r['metric']:4s} {r['diff']:>7s} [{r['ci95_low']}, {r['ci95_high']}] p={r['p_boot']}")


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


if __name__ == '__main__':
    main()
