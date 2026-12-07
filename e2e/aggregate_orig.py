"""Original-split results (train 15 / val 4 / test 5, several seeds) next to the paper code's
own outputs in Output/ (scored with the same metric code).

usage: python aggregate_orig.py <runs_orig dir>     (layout: s{seed}/{config}/result.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import REPO, fold_split, metrics, mean_metrics

runs = Path(sys.argv[1])
TEST = fold_split(-1)['test']
CONFIGS = [('seg_full', 'B0  single-stage SegFormer-B1 (full image)'),
           ('seg_gt', 'E0  two-stage, seg on GT-box crops (paper protocol)'),
           ('seg_pred', 'E1  two-stage, seg on predicted+jittered crops'),
           ('j_ctrl', 'C   E0 + same extra budget, GT crops (control)'),
           ('j_predstit', 'J1  E0 + pred ROIs + stitched loss, det frozen'),
           ('j_joint', 'J2  joint: det trained + box gradients'),
           ('j_joint_ng', 'J3  joint: det trained, no box gradients')]
PAPER = [('DT-SegNet', 'paper code: DT-SegNet (Output/DT-SegNet = released weights)'),
         ('B1', 'paper code: single-stage SegFormer-B1 (Output/B1)'),
         ('B0', 'paper code: single-stage SegFormer-B0 (Output/B0)')]


def gt_mask(i):
    return np.array(Image.open(REPO / 'Dataset' / 'segmentation_labels' / f'{i}.png')) >= 1


def score_output(name):
    rows = []
    for i in TEST:
        a = np.array(Image.open(REPO / 'Output' / name / f'{i}.png'))
        a = a[..., 0] if a.ndim == 3 else a
        rows.append({'id': i, **metrics(gt_mask(i), a >= (1 if a.max() <= 1 else 128))})
    return mean_metrics(rows), rows


res = {}
for c, _ in CONFIGS:
    for f in sorted(runs.glob(f's*/{c}/result.json')):
        res.setdefault(c, {})[int(f.parent.parent.name[1:])] = json.loads(f.read_text())

print(f'test images {TEST}\n')
print('| model | seeds | F1 (mean ± sd over seeds) | IoU | area-frac abs err | per-image F1 (seed mean) |')
print('|---|---|---|---|---|---|')
per_img = {}
for name, label in PAPER:
    if (REPO / 'Output' / name).exists():
        m, rows = score_output(name)
        per_img[name] = {r['id']: r['f1'] for r in rows}
        print(f'| {label} | – | {100*m["f1"]:.2f} | {100*m["iou"]:.2f} | {100*m["area_frac_abs_err"]:.2f} pp | '
              + ' '.join(f'{100*r["f1"]:.1f}' for r in rows) + ' |')
for c, label in CONFIGS:
    if c not in res:
        continue
    seeds = sorted(res[c])
    f1 = [res[c][s]['test']['f1'] for s in seeds]
    iou = [res[c][s]['test']['iou'] for s in seeds]
    ae = [res[c][s]['test']['area_frac_abs_err'] for s in seeds]
    pi = {i: np.mean([r['f1'] for s in seeds for r in res[c][s]['test_rows'] if r['id'] == i]) for i in TEST}
    per_img[c] = pi
    sd = lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0
    print(f'| {label} | {len(seeds)} | {100*np.mean(f1):.2f} ± {100*sd(f1):.2f} | {100*np.mean(iou):.2f} ± {100*sd(iou):.2f} '
          f'| {100*np.mean(ae):.2f} pp | ' + ' '.join(f'{100*pi[i]:.1f}' for i in TEST) + ' |')

print('\nper-seed test F1:')
for c, _ in CONFIGS:
    if c in res:
        print(f'{c:11s}', ' '.join(f's{s} {100*res[c][s]["test"]["f1"]:.2f}' for s in sorted(res[c])))


def diff(a, b, label):
    if a in per_img and b in per_img:
        d = np.array([per_img[a][i] - per_img[b][i] for i in TEST])
        print(f'{label:44s} ΔF1 {100*d.mean():+.2f}  better on {int((d > 0).sum())}/{len(TEST)} images')


print('\nper-image comparisons (seed-averaged):')
diff('seg_gt', 'DT-SegNet', 'E0 new training code vs paper DT-SegNet')
diff('j_joint', 'DT-SegNet', 'J2 joint vs paper DT-SegNet')
diff('seg_full', 'B1', 'B0 new single-stage vs paper single-stage B1')
diff('j_joint', 'j_ctrl', 'J2 joint vs C control')
diff('j_joint_ng', 'j_ctrl', 'J3 joint (no box grad) vs C control')
