"""
Mean accuracy / Real-Acc / Fake-Acc per checkpoint and benchmark: native (scores.csv logit > 0) versus the stored
256x256 metrics.csv, both restricted to the subsets that have a native result. Standard library only.

Usage: python tools/native_vs_resize_means.py            (writes results/native_scores/means_native_vs_resize.json)
"""
import csv, json, os
from collections import defaultdict

BENCHES = {'GANGen-Detection': '', 'Diffusion1kStep': '', 'UniversalFakeDetect': '', 'ForenSynths-test': '',
           'DiffusionForensics': '-crop4'}  # DiffusionForensics native = center-cropped to multiple of 4
MODELS = {'NPR': 'baseline_NPR', 'npr_aug': 'npr_aug', 'npr_adaptive_aug': 'npr_adaptive_aug',
          'adaptive_mild': 'adaptive_mild', 'adaptive_only': 'adaptive_only'}  # name -> resize results dir prefix
R = 'results'


def native(model, bench, suffix):
    hit = defaultdict(lambda: [0, 0, 0, 0])  # tn, fp, fn, tp per subset
    for r in csv.DictReader(open(f'{R}/native_scores/{model}_{bench}{suffix}/scores.csv', encoding='utf8')):
        h = hit[r['subset']]
        h[2 * int(r['label']) + (float(r['logit']) > 0)] += 1
    return {s: ((h[0] + h[3]) / sum(h), h[0] / (h[0] + h[1]), h[3] / (h[2] + h[3])) for s, h in hit.items()}


def resize(prefix, bench, subsets):
    d = f'{R}/{prefix}_{bench}' if os.path.isdir(f'{R}/{prefix}_{bench}') else f'{R}/{prefix}'  # NPR on ForenSynths-test is stored as baseline_NPR
    rows = {r['subset']: r for r in csv.DictReader(open(f'{d}/metrics.csv', encoding='utf8'))}
    return {s: tuple(float(rows[s][k]) / 100 for k in ('acc', 'real_acc', 'fake_acc')) for s in subsets}


def mean(d):
    return [sum(v[i] for v in d.values()) / len(d) for i in range(3)]


out = {}
for bench, suf in BENCHES.items():
    for m, prefix in MODELS.items():
        if not os.path.exists(f'{R}/native_scores/{m}_{bench}{suf}/scores.csv'):
            continue
        n = native(m, bench, suf)
        rs = resize(prefix, bench, n)
        out.setdefault(bench, {})[m] = {'subsets': len(n), 'native': mean(n), 'resize256': mean(rs)}
json.dump(out, open(f'{R}/native_scores/means_native_vs_resize.json', 'w'), indent=1)
for bench, d in out.items():
    print(bench)
    for m, v in d.items():
        print(f'  {m:17s} n={v["subsets"]}  native acc/real/fake = ' + '/'.join(f'{x*100:.2f}' for x in v['native']) +
              '   resize256 = ' + '/'.join(f'{x*100:.2f}' for x in v['resize256']))
