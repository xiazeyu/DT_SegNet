"""Collect 5-fold results: per-config mean±std over folds, pooled per-image paired tests vs E0."""
import json, sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

runs = Path(sys.argv[1])
CONFIGS = [('seg_full', 'B0  single-stage SegFormer-B1 (full image)'),
           ('seg_gt', 'E0  two-stage, seg on GT-box crops (paper)'),
           ('seg_pred', 'E1  two-stage, seg on predicted+jittered crops'),
           ('j_ctrl', 'C   E0 + same extra budget, GT crops (control)'),
           ('j_predstit', 'J1  E0 + pred ROIs + stitched loss, det frozen'),
           ('j_joint', 'J2  joint: det trained + box gradients'),
           ('j_joint_ng', 'J3  joint: det trained, no box gradients')]
BASE = 'seg_gt'
res = {}
for c, _ in CONFIGS:
    for k in range(5):
        f = runs / f'fold{k}' / c / 'result.json'
        if f.exists():
            res.setdefault(c, {})[k] = json.loads(f.read_text())


def per_image(c):
    return {r['id']: r for k in sorted(res.get(c, {})) for r in res[c][k]['test_rows']}


base = per_image(BASE)
lines = ['| config | folds | F1 (mean±sd over folds) | IoU | area-frac abs err | ΔF1 vs E0 (per image, n) | images better | Wilcoxon p |',
         '|---|---|---|---|---|---|---|---|']
for c, name in CONFIGS:
    if c not in res:
        lines.append(f'| {name} | 0 | – | – | – | – | – | – |'); continue
    fk = sorted(res[c])
    f1 = [res[c][k]['test']['f1'] for k in fk]
    iou = [res[c][k]['test']['iou'] for k in fk]
    ae = [res[c][k]['test']['area_frac_abs_err'] for k in fk]
    pi = per_image(c)
    ids = sorted(set(pi) & set(base))
    d = np.array([pi[i]['f1'] - base[i]['f1'] for i in ids])
    if c != BASE and len(ids) and np.any(d != 0):
        p = wilcoxon(d).pvalue
        cmp_ = f'{100 * d.mean():+.2f} (n={len(ids)})', f'{int((d > 0).sum())}/{len(ids)}', f'{p:.3f}'
    else:
        cmp_ = ('–', '–', '–')
    lines.append(f'| {name} | {len(fk)} | {100*np.mean(f1):.2f} ± {100*np.std(f1, ddof=1) if len(f1) > 1 else 0:.2f} '
                 f'| {100*np.mean(iou):.2f} ± {100*np.std(iou, ddof=1) if len(iou) > 1 else 0:.2f} '
                 f'| {100*np.mean(ae):.2f} pp | {cmp_[0]} | {cmp_[1]} | {cmp_[2]} |')
print('\n'.join(lines))
print('\nper-fold test F1:')
for c, name in CONFIGS:
    if c in res:
        print(f'{c:11s}', ' '.join(f'{100*res[c][k]["test"]["f1"]:6.2f}' if k in res[c] else '   -  ' for k in range(5)),
              '| minutes', ' '.join(f'{res[c][k].get("minutes", 0):5.0f}' for k in sorted(res[c])))


def paired(a, b, label):
    pa, pb = per_image(a), per_image(b)
    ids = sorted(set(pa) & set(pb))
    if not ids:
        return
    d = np.array([pa[i]['f1'] - pb[i]['f1'] for i in ids])
    p = wilcoxon(d).pvalue if np.any(d != 0) else float('nan')
    print(f'{label:34s} ΔF1 {100*d.mean():+.2f}  median {100*np.median(d):+.2f}  better {int((d>0).sum())}/{len(ids)}  p={p:.3f}')


print('\npaired per-image comparisons:')
paired('seg_gt', 'seg_full', 'E0 (two-stage) vs B0 (single)')
paired('seg_pred', 'seg_gt', 'E1 (pred crops) vs E0')
paired('j_predstit', 'j_ctrl', 'J1 (pred+stitch) vs C')
paired('j_joint', 'j_ctrl', 'J2 (joint+box grad) vs C')
paired('j_joint_ng', 'j_ctrl', 'J3 (joint, no box grad) vs C')
paired('j_joint', 'j_joint_ng', 'J2 vs J3 (effect of box gradients)')
