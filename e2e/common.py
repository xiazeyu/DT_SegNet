"""Shared data / metrics for the 5-fold experiments.

Protocol: the repo's Dataset/KFold/{k} (24 images, 5 outer folds). Inside each
fold's training images, 3 are held out as an inner validation set used for ALL
checkpoint selection (detector best.pt, segmenter best). The outer fold is only
touched once, at the end of training.

fold -1 is the paper's original split (Dataset/{train,val,test}: 15/4/5 images),
with val as the selection set and test touched once, so results compare directly
with the released models and Output/DT-SegNet.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(os.environ.get('DTSEG_REPO', Path(__file__).resolve().parent.parent))  # e2e/ lives in the repo root
YOLO_ROOT = REPO / '1_Detection_Model'
N_INNER = 3


ORIG = -1


def fold_split(k):
    if k == ORIG:
        ids = lambda n: sorted(int(p.stem) for p in (REPO / 'Dataset' / n).glob('*.png'))
        return {'train': ids('train'), 'inner': ids('val'), 'test': ids('test')}
    d = REPO / 'Dataset' / 'KFold' / str(k)
    tr = sorted(int(p.stem) for p in (d / 'train').glob('*.png'))
    te = sorted(int(p.stem) for p in (d / 'val').glob('*.png'))
    rng = np.random.RandomState(1000 + k)
    inner = sorted(int(i) for i in rng.choice(tr, N_INNER, replace=False))
    train = [i for i in tr if i not in inner]
    return {'train': train, 'inner': inner, 'test': te}


def img_path(k, i):
    if k == ORIG:
        return next(p for n in ('train', 'val', 'test') if (p := REPO / 'Dataset' / n / f'{i}.png').exists())
    d = REPO / 'Dataset' / 'KFold' / str(k)
    p = d / 'train' / f'{i}.png'
    return p if p.exists() else d / 'val' / f'{i}.png'


def load_sample(k, i):
    p = img_path(k, i)
    img = np.array(Image.open(p).convert('RGB'))
    H, W = img.shape[:2]
    mask = np.array(Image.open(REPO / 'Dataset' / 'segmentation_labels' / f'{i}.png')) >= 1
    assert mask.shape == (H, W), (i, mask.shape, img.shape)
    lab = np.loadtxt(p.with_suffix('.txt'), ndmin=2)
    xc, yc, bw, bh = lab[:, 1] * W, lab[:, 2] * H, lab[:, 3] * W, lab[:, 4] * H
    boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)
    return {'id': i, 'img': img, 'mask': mask, 'boxes': boxes.astype(np.float32)}


def to_tensor_img(img, dev):
    return torch.from_numpy(img).permute(2, 0, 1).contiguous().to(dev)


def metrics(gt, pred):
    gt, pred = gt.astype(bool), pred.astype(bool)
    tp = float((gt & pred).sum()); fp = float((~gt & pred).sum()); fn = float((gt & ~pred).sum())
    tn = gt.size - tp - fp - fn
    return {'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'iou': tp / max(tp + fp + fn, 1),
            'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1),
            'accuracy': (tp + tn) / gt.size,
            'area_frac_gt': float(gt.mean()), 'area_frac_pred': float(pred.mean())}


def mean_metrics(rows):
    keys = [k for k in rows[0] if k != 'id']
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out['area_frac_abs_err'] = float(np.mean([abs(r['area_frac_pred'] - r['area_frac_gt']) for r in rows]))
    return out


@torch.no_grad()
def eval_images(model, samples, dev, rois_cache=None):
    """Full-image DT-SegNet metrics. If rois_cache (id -> rois tensor) is given the detector
    is skipped (it is frozen while the segmenter trains)."""
    was = model.training
    model.eval()
    rows = []
    for s in samples:
        x = to_tensor_img(s['img'], dev).float()
        if rois_cache is not None and s['id'] in rois_cache:
            rois = rois_cache[s['id']]
            mask = model.segment(x, rois)
        else:
            mask = model(x)['mask']
        rows.append({'id': s['id'], **metrics(s['mask'], mask.cpu().numpy())})
    model.train(was)
    return mean_metrics(rows), rows


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
