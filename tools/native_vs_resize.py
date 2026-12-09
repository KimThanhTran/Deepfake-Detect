"""
GANGen: native (no resize) vs resize-256 protocol, same checkpoints and same image files.

Reads results/scores/{NPR,npr_adaptive_aug}_GANGen-Detection/scores.csv (resize-256, probabilities) and
results/native_gangen/native/{NPR,npr_adaptive_aug,adaptive_only}/scores.csv (native, raw logits).
Reports: mean metrics per protocol, per-image decision flips, native per-subset accuracy,
and exact McNemar on UNIQUE images (a real image shared by several subsets counts once).

Usage (inside the train container):
    python tools/native_vs_resize.py --out results/native_gangen/native_vs_resize.json
"""
import os, csv, json, argparse
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

EPS = 1e-7


def read(path, col):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r['subset'], r['relpath'])] = (int(r['label']), float(r[col]), r.get('sha256', ''))
    return d


def logit_clip(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.round(np.log(p / (1 - p)), 6)


def per_subset(keys, y, z):
    """mean over subsets of acc / real-acc / fake-acc (threshold z > 0) and AUC."""
    subs = sorted({k[0] for k in keys})
    out = defaultdict(list); per = {}
    for s in subs:
        m = np.array([k[0] == s for k in keys])
        ys, zs = y[m], z[m]
        p = zs > 0
        acc = np.mean(p == (ys == 1)); real = np.mean(~p[ys == 0]); fake = np.mean(p[ys == 1])
        out['acc'].append(acc); out['real_acc'].append(real); out['fake_acc'].append(fake)
        out['auc'].append(roc_auc_score(ys, zs)); per[s] = acc
    return {k: float(np.mean(v)) for k, v in out.items()}, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resize', default='results/scores/{}_GANGen-Detection/scores.csv')
    ap.add_argument('--native', default='results/native_gangen/native/{}/scores.csv')
    ap.add_argument('--out', default='results/native_gangen/native_vs_resize.json')
    args = ap.parse_args()

    nat = {n: read(args.native.format(n), 'logit') for n in ('NPR', 'npr_adaptive_aug', 'adaptive_only')}
    res = {}
    for n in ('NPR', 'npr_adaptive_aug'):
        res[n] = read(args.resize.format(n), 'score')
    keys = sorted(nat['NPR'])
    for n in nat:
        assert sorted(nat[n]) == keys
    for n in res:
        assert sorted(res[n]) == keys, 'resize/native image lists differ'
    y = np.array([nat['NPR'][k][0] for k in keys])
    hs = np.array([nat['NPR'][k][2] for k in keys])
    z_nat = {n: np.array([nat[n][k][1] for k in keys]) for n in nat}
    z_nat['fusion'] = (z_nat['NPR'] + z_nat['npr_adaptive_aug']) / 2
    z_res = {n: logit_clip(np.array([res[n][k][1] for k in keys])) for n in res}
    z_res['fusion'] = (z_res['NPR'] + z_res['npr_adaptive_aug']) / 2   # same rule as the stored 256 tables

    out = {'native': {}, 'resize256': {}, 'flips': {}, 'native_subset_acc': {}, 'mcnemar_unique': {}}
    for n, z in z_nat.items():
        out['native'][n], out['native_subset_acc'][n] = per_subset(keys, y, z)
    for n, z in z_res.items():
        out['resize256'][n], _ = per_subset(keys, y, z)

    # decisions that change between protocols (same checkpoint, same file); fused score is a function of both branches
    for n in z_res:
        a, b = z_res[n] > 0, z_nat[n] > 0
        flip = a != b
        out['flips'][n] = {
            'n_images': int(len(y)), 'n_flips': int(flip.sum()),
            'real_fake_to_real_native': int((flip & (y == 0) & a).sum()),   # real image: fake at 256 -> real native
            'real_real_to_fake_native': int((flip & (y == 0) & ~a).sum()),
            'fake_fake_to_real_native': int((flip & (y == 1) & a).sum()),
            'fake_real_to_fake_native': int((flip & (y == 1) & ~a).sum()),
            'max_abs_logit_diff_256x256_subsets': float(np.max(np.abs(
                (z_res[n] - z_nat[n])[[k[0] in ('AttGAN', 'RelGAN', 'S3GAN') for k in keys]]))),
        }

    # unique images: shared real images counted once (key = label + decoded-pixel hash)
    uniq = {}
    for i, (l, h) in enumerate(zip(y, hs)):
        uniq.setdefault((l, h), i)
    idx = np.array(sorted(uniq.values()))
    out['n_unique_images'] = int(len(idx)); out['n_rows'] = int(len(y))
    out['n_unique_real'] = int((y[idx] == 0).sum()); out['n_unique_fake'] = int((y[idx] == 1).sum())
    ok = {n: ((z_nat[n] > 0) == (y == 1))[idx] for n in z_nat}
    for other in ('NPR', 'npr_adaptive_aug'):
        b_only = int(np.sum(ok[other] & ~ok['fusion'])); f_only = int(np.sum(~ok[other] & ok['fusion']))
        p = binomtest(f_only, b_only + f_only, 0.5).pvalue if b_only + f_only else 1.0
        out['mcnemar_unique'][other] = {'only_other_correct': b_only, 'only_fusion_correct': f_only, 'p_exact': p}
    ps = sorted((v['p_exact'], k) for k, v in out['mcnemar_unique'].items())  # Holm over the 2 comparisons
    for rank, (p, k) in enumerate(ps):
        out['mcnemar_unique'][k]['p_holm'] = min(1.0, p * (len(ps) - rank))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
