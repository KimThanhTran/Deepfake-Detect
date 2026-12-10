"""
One benchmark: native (no resize) vs resize-256 protocol, same checkpoints, same image files.

Native scores: results/native_scores/{model}_{bench}/scores.csv (tools/run_native_suite.sh, raw logits).
Resize scores: results/scores/{NPR,npr_adaptive_aug}_{bench}/scores.csv (probabilities); adaptive_only only has
metrics.csv under results/adaptive_only_{bench}/ for the resize protocol.
Only subsets that were evaluated natively by ALL three models are compared (the others hold images whose sides are
not divisible by 2 or 4 and have no native result).

Usage (inside the train container):
    python tools/native_vs_resize_bench.py Diffusion1kStep
    python tools/native_vs_resize_bench.py DiffusionForensics -crop4   # native scores from run_native_crop_df.sh
"""
import os, sys, csv, json
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from tools.native_vs_resize import read, logit_clip, per_subset

MODELS = ('NPR', 'npr_adaptive_aug', 'adaptive_only')


def main(bench, suffix=''):
    nat = {m: read(f'results/native_scores/{m}_{bench}{suffix}/scores.csv', 'logit') for m in MODELS}
    subs_per = {m: {k[0] for k in nat[m]} for m in MODELS}
    common = sorted(set.intersection(*subs_per.values()))
    all_native = sorted(set.union(*subs_per.values()))
    keys = sorted(k for k in nat['NPR'] if k[0] in common)
    for m in MODELS:
        assert sorted(k for k in nat[m] if k[0] in common) == keys
    y = np.array([nat['NPR'][k][0] for k in keys])
    hs = np.array([nat['NPR'][k][2] for k in keys])
    sizes = [(nat['NPR'][k], ) for k in keys]
    z_nat = {m: np.array([nat[m][k][1] for k in keys]) for m in MODELS}
    z_nat['fusion'] = (z_nat['NPR'] + z_nat['npr_adaptive_aug']) / 2

    res = {m: read(f'results/scores/{m}_{bench}/scores.csv', 'score') for m in ('NPR', 'npr_adaptive_aug')}
    z_res = {}
    for m in res:
        miss = [k for k in keys if k not in res[m]]
        assert not miss, f'{len(miss)} native images missing from resize scores, e.g. {miss[:2]}'
        z_res[m] = logit_clip(np.array([res[m][k][1] for k in keys]))
    z_res['fusion'] = (z_res['NPR'] + z_res['npr_adaptive_aug']) / 2

    out = {'bench': bench, 'subsets_compared': common, 'subsets_without_native': sorted(set(os.listdir(
        {'Diffusion1kStep': 'dataset/Diffusion1kStep/Diffusion1kStep', 'UniversalFakeDetect': 'dataset/UniversalFakeDetect/UniversalFakeDetect',
         'ForenSynths-test': 'dataset/ForenSynths/ForenSynths/test', 'DiffusionForensics': 'dataset/DiffusionForensics/DiffusionForensics'}[bench])) - set(common)),
           'native': {}, 'resize256': {}, 'subset_acc_native': {}, 'subset_acc_resize': {}, 'flips': {}}
    for m, z in z_nat.items():
        out['native'][m], out['subset_acc_native'][m] = per_subset(keys, y, z)
    for m, z in z_res.items():
        out['resize256'][m], out['subset_acc_resize'][m] = per_subset(keys, y, z)
    # adaptive_only resize: only metrics.csv exists (same subsets, mean over the compared ones)
    mp = f'results/adaptive_only_{bench}/metrics.csv'
    if os.path.exists(mp):
        rows = {r['subset']: r for r in csv.DictReader(open(mp)) if r['subset'] != 'Mean'}
        sel = [rows[s] for s in common if s in rows]
        out['resize256']['adaptive_only'] = {k: float(np.mean([float(r[k]) for r in sel])) / 100 for k in ('acc', 'real_acc', 'fake_acc')}
    for m in z_res:
        a, b = z_res[m] > 0, z_nat[m] > 0
        out['flips'][m] = {'n': int(len(y)), 'n_flips': int((a != b).sum()),
                           'real_to_real_native': int(((a != b) & (y == 0) & a).sum()),
                           'real_to_fake_native': int(((a != b) & (y == 0) & ~a).sum()),
                           'fake_to_real_native': int(((a != b) & (y == 1) & a).sum()),
                           'fake_to_fake_native': int(((a != b) & (y == 1) & ~a).sum())}
    # McNemar on unique images (shared real images counted once)
    uniq = {}
    for i, (l, h) in enumerate(zip(y, hs)):
        uniq.setdefault((l, h), i)
    idx = np.array(sorted(uniq.values()))
    out['n_rows'], out['n_unique'] = int(len(y)), int(len(idx))
    ok = {m: ((z_nat[m] > 0) == (y == 1))[idx] for m in z_nat}
    out['mcnemar_unique'] = {}
    for other in ('NPR', 'npr_adaptive_aug'):
        bo = int(np.sum(ok[other] & ~ok['fusion'])); fo = int(np.sum(~ok[other] & ok['fusion']))
        out['mcnemar_unique'][other] = {'only_other': bo, 'only_fusion': fo,
                                        'p_exact': binomtest(fo, bo + fo, 0.5).pvalue if bo + fo else 1.0}
    ps = sorted((v['p_exact'], k) for k, v in out['mcnemar_unique'].items())
    for r, (p, k) in enumerate(ps):
        out['mcnemar_unique'][k]['p_holm'] = min(1.0, p * (len(ps) - r))
    os.makedirs('results/native_scores', exist_ok=True)
    json.dump(out, open(f'results/native_scores/native_vs_resize_{bench}{suffix}.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '')
