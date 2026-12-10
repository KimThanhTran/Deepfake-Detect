"""
Evaluate an NPR checkpoint on ForenSynths-style test sets and produce a full
metrics report: accuracy, real/fake accuracy, AP, ROC-AUC, and confusion
matrices (CSV + PNG figures) suitable for a paper.

Default protocol (ForenSynths): Resize (256, 256) bilinear, no crop, ImageNet
normalization. With --native the images are fed at their decoded size (no
resize, no crop), as the official NPR test.py does for GANGen; batch size is 1
and any image whose sides are not divisible by 2 (fixed NPR) or 4 (adaptive and
other archs) aborts the run before inference. Nothing is cropped or padded.
--save_scores also writes the raw logit, size and decoded-pixel hash per image.

Usage (inside the train container):
    python tools/eval_report.py --model_path weights/NPR.pth \
        --dataroot dataset/ForenSynths --out_dir results/baseline \
        --subsets progan stylegan stylegan2 biggan cyclegan stargan gaugan deepfake
"""
import os
import sys
import csv
import hashlib
import argparse

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from util import build_npr_model

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


def collect_samples(subset_dir):
    """Return [(path, label)] for a subset. Handles both layouts:
    <subset>/{0_real,1_fake}/... and <subset>/<class>/{0_real,1_fake}/..."""
    samples = []

    def add_dir(d, label):
        for root, _, files in os.walk(d):
            for f in files:
                if os.path.splitext(f)[1].lower() in IMG_EXTS:
                    samples.append((os.path.join(root, f), label))

    entries = sorted(os.listdir(subset_dir))
    if '0_real' in entries or '1_fake' in entries:
        class_dirs = [subset_dir]
    else:
        class_dirs = [os.path.join(subset_dir, e) for e in entries
                      if os.path.isdir(os.path.join(subset_dir, e))]
    for cd in class_dirs:
        real_d = os.path.join(cd, '0_real')
        fake_d = os.path.join(cd, '1_fake')
        if os.path.isdir(real_d):
            add_dir(real_d, 0)
        if os.path.isdir(fake_d):
            add_dir(fake_d, 1)
    return samples


class ListDataset(Dataset):
    def __init__(self, samples, transform, hash_pixels=False):
        self.samples = samples
        self.transform = transform
        self.hash_pixels = hash_pixels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        w, h = img.size
        digest = hashlib.sha256(img.tobytes()).hexdigest() if self.hash_pixels else ''
        return self.transform(img), label, w, h, digest


def check_native_sizes(samples, multiple):
    """Raise listing every image whose sides are not divisible by `multiple`."""
    bad = []
    for path, _ in samples:
        with Image.open(path) as im:
            w, h = im.size
        if w % multiple or h % multiple:
            bad.append(f'{path} ({w}x{h})')
    if bad:
        raise ValueError(f'{len(bad)} image(s) not divisible by {multiple} for native input, e.g.: '
                         + '; '.join(bad[:5]))


class CropToMultiple:
    """Center-crop each side down to the nearest multiple of m (at most m-1 pixels removed per side)."""
    def __init__(self, m):
        self.m = m

    def __call__(self, img):
        w, h = img.size
        return transforms.functional.center_crop(img, [h // self.m * self.m, w // self.m * self.m])


def evaluate_subset(model, device, subset_dir, batch_size, num_workers, center_crop=0,
                    native=False, multiple=2, hash_pixels=False, crop_multiple=0):
    samples = collect_samples(subset_dir)
    if not samples:
        return None
    if native:
        if crop_multiple:
            steps = [CropToMultiple(crop_multiple)]
        else:
            check_native_sizes(samples, multiple)
            steps = []
    else:
        steps = [transforms.Resize((256, 256))]
    if center_crop:
        steps.append(transforms.CenterCrop(center_crop))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    tf = transforms.Compose(steps)
    # native images differ in size, so they cannot be stacked into a batch
    loader = DataLoader(ListDataset(samples, tf, hash_pixels), batch_size=1 if native else batch_size,
                        shuffle=False, num_workers=num_workers)
    y_true, y_score, logits, dims, hashes = [], [], [], [], []
    with torch.no_grad():
        for imgs, labels, ws, hs, digests in loader:
            out = model(imgs.to(device)).flatten()
            logits.extend(out.cpu().numpy().tolist())
            y_score.extend(torch.sigmoid(out).cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())
            dims.extend(zip(ws.tolist(), hs.tolist()))
            hashes.extend(digests)
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    row = metrics_row(y_true, y_score)
    row['_scores'] = [(os.path.relpath(p, subset_dir).replace(os.sep, '/'), l, s, lg, w, h, d)
                      for (p, l), s, lg, (w, h), d in zip(samples, y_score, logits, dims, hashes)]
    return row


def metrics_row(y_true, y_score):
    y_pred = (y_score > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    row = {
        'n_real': int((y_true == 0).sum()),
        'n_fake': int((y_true == 1).sum()),
        'acc': accuracy_score(y_true, y_pred),
        'real_acc': accuracy_score(y_true[y_true == 0], y_pred[y_true == 0]) if (y_true == 0).any() else np.nan,
        'fake_acc': accuracy_score(y_true[y_true == 1], y_pred[y_true == 1]) if (y_true == 1).any() else np.nan,
        'ap': average_precision_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan,
        'auc': roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan,
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }
    row.update(derived_metrics(tn, fp, fn, tp))
    return row


def derived_metrics(tn, fp, fn, tp):
    """Precision/recall/F1/etc. for the fake (positive) class from confusion counts."""
    tn, fp, fn, tp = float(tn), float(fp), float(fn), float(tp)
    precision = tp / (tp + fp) if (tp + fp) else float('nan')
    recall = tp / (tp + fn) if (tp + fn) else float('nan')          # = fake_acc (TPR)
    specificity = tn / (tn + fp) if (tn + fp) else float('nan')     # = real_acc (TNR)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float('nan')
    balanced_acc = (recall + specificity) / 2
    fpr = fp / (fp + tn) if (fp + tn) else float('nan')
    mcc_den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else float('nan')
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'balanced_acc': balanced_acc, 'fpr': fpr, 'mcc': mcc}


def plot_confusions(rows, out_path, model_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(rows)
    cols = min(4, n)
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 3.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis('off')
    for ax, (subset, r) in zip(axes, rows.items()):
        cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = 'white' if cm_norm[i, j] > 0.5 else 'black'
                ax.text(j, i, f'{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)',
                        ha='center', va='center', fontsize=9, color=color)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Real', 'Fake'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Real', 'Fake'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f'{subset} (acc {r["acc"]*100:.1f}%)', fontsize=10)
    fig.suptitle(f'Confusion matrices — {model_label}', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--dataroot', default='dataset/ForenSynths')
    p.add_argument('--subsets', nargs='*', default=None,
                   help='subset folder names; default: all folders in dataroot')
    p.add_argument('--out_dir', default='results/eval')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--label', default=None, help='model label used in figures')
    p.add_argument('--center_crop', type=int, default=0,
                   help='center-crop size after resize (e.g. 224 to match a model trained on crops); 0 = off')
    p.add_argument('--native', action='store_true',
                   help='no resize, no crop (official GANGen protocol); batch size forced to 1; '
                        'aborts if any side is not divisible by 2 (fixed NPR) or 4 (adaptive/other archs)')
    p.add_argument('--skip_invalid', action='store_true',
                   help='with --native: skip (and list) subsets that contain a side not divisible by the multiple the model '
                        'requires, instead of aborting')
    p.add_argument('--native_crop_multiple', type=int, default=0,
                   help='with --native: instead of requiring divisible sides, center-crop each side down to the nearest '
                        'multiple of this value (use 4 for every model so fused scores see the same pixels). '
                        'Not the official protocol: removes up to m-1 pixels per side')
    p.add_argument('--arch', choices=['npr', 'hybrid', 'hsf'], default='npr',
                   help='npr: plain NPR checkpoint; hybrid: HybridNPRDetector checkpoint; '
                        'hsf: HybridSpatialFrequencyModel (Deepfake-Detect-baseline repo)')
    p.add_argument('--spatial_model_path', default='weights/NPR.pth',
                   help='spatial NPR checkpoint used to construct the hybrid model')
    p.add_argument('--save_scores', action='store_true',
                   help='also write per-image fake probabilities, raw logits, size and decoded-pixel '
                        'hash to scores.csv (input for tools/fuse_scores.py)')
    args = p.parse_args()
    if args.native and args.center_crop:
        p.error('--native and --center_crop are mutually exclusive')
    if args.native_crop_multiple and not args.native:
        p.error('--native_crop_multiple requires --native')
    if args.native_crop_multiple and args.native_crop_multiple % (4 if args.arch != 'npr' else 2):
        p.error('--native_crop_multiple must be a multiple of the model requirement (use 4)')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.arch == 'hybrid':
        from networks.frequency_branch import HybridNPRDetector
        model = HybridNPRDetector(spatial_model_path=args.spatial_model_path)
        model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
        adaptive = False
    elif args.arch == 'hsf':
        from networks.hsf_model import build_hybrid_model
        ck = torch.load(args.model_path, map_location='cpu', weights_only=False)
        sd = ck.get('model', ck) if isinstance(ck, dict) else ck
        model = build_hybrid_model()
        model.load_state_dict(sd)
        adaptive = False
    else:
        model, adaptive = build_npr_model(args.model_path)
    model.to(device).eval()
    label = args.label or os.path.basename(args.model_path)
    multiple = 4 if adaptive or args.arch != 'npr' else 2
    print(f'Model: {args.model_path} (adaptive_npr={adaptive}) on {device}; '
          f'input={"native" if args.native else "resize256"}')

    subsets = args.subsets or sorted(
        d for d in os.listdir(args.dataroot) if os.path.isdir(os.path.join(args.dataroot, d)))
    os.makedirs(args.out_dir, exist_ok=True)

    rows = {}
    for s in subsets:
        sd = os.path.join(args.dataroot, s)
        if not os.path.isdir(sd):
            print(f'[skip] {s}: not found')
            continue
        try:
            r = evaluate_subset(model, device, sd, args.batch_size, args.num_workers, args.center_crop,
                                args.native, multiple, args.save_scores, args.native_crop_multiple)
        except ValueError as e:
            if not (args.native and args.skip_invalid):
                raise
            print(f'[skip] {s}: {e}')
            continue
        if r is None:
            print(f'[skip] {s}: no images')
            continue
        rows[s] = r
        print(f'{s:12s} acc={r["acc"]*100:6.2f}%  real={r["real_acc"]*100:6.2f}%  '
              f'fake={r["fake_acc"]*100:6.2f}%  AP={r["ap"]*100:6.2f}%  AUC={r["auc"]*100:6.2f}%  '
              f'[TN={r["tn"]} FP={r["fp"]} FN={r["fn"]} TP={r["tp"]}]')

    if not rows:
        print('No subsets evaluated.')
        return

    write_report(rows, args.out_dir, label)

    if args.save_scores:
        scores_path = os.path.join(args.out_dir, 'scores.csv')
        with open(scores_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['subset', 'relpath', 'label', 'score', 'logit', 'width', 'height', 'sha256'])
            for s, r in rows.items():
                for relpath, lab, score, logit, wd, ht, digest in r['_scores']:
                    w.writerow([s, relpath, int(lab), f'{score:.9g}', f'{logit:.9g}', wd, ht, digest])
        print(f'Saved {scores_path}')


METRIC_KEYS = ['acc', 'real_acc', 'fake_acc', 'ap', 'auc',
               'precision', 'recall', 'f1', 'balanced_acc', 'fpr', 'mcc']


def write_report(rows, out_dir, label):
    """Print the mean row and write metrics.csv + confusion_matrices.png for {subset: row}."""
    mean = {k: float(np.nanmean([r[k] for r in rows.values()])) for k in METRIC_KEYS}
    print(f'{"MEAN":12s} acc={mean["acc"]*100:6.2f}%  real={mean["real_acc"]*100:6.2f}%  '
          f'fake={mean["fake_acc"]*100:6.2f}%  AP={mean["ap"]*100:6.2f}%  AUC={mean["auc"]*100:6.2f}%  '
          f'P={mean["precision"]*100:6.2f}%  R={mean["recall"]*100:6.2f}%  F1={mean["f1"]*100:6.2f}%')

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'n_real', 'n_fake'] + METRIC_KEYS + ['tn', 'fp', 'fn', 'tp'])
        for s, r in rows.items():
            w.writerow([s, r['n_real'], r['n_fake']]
                       + [f'{r[k]*100:.2f}' for k in METRIC_KEYS]
                       + [r['tn'], r['fp'], r['fn'], r['tp']])
        w.writerow(['Mean', '', ''] + [f'{mean[k]*100:.2f}' for k in METRIC_KEYS] + ['', '', '', ''])
    print(f'Saved {csv_path}')

    png_path = os.path.join(out_dir, 'confusion_matrices.png')
    plot_confusions(rows, png_path, label)
    print(f'Saved {png_path}')
    return mean


if __name__ == '__main__':
    main()
