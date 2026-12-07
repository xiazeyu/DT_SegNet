"""Train DT-SegNet's segmentation stage (SegFormer-B1) for one outer fold (--fold -1: the paper's original split).

--mode gt    paper protocol: crops from 1.5x-dilated ground-truth boxes
--mode pred  crops from the fold detector's own predictions + GT boxes, with box jitter
             (removes the train-on-GT / test-on-predicted mismatch)
--mode full  single-stage baseline: the whole image resized to 512x512 (paper's B1 baseline)
The detector (YOLOv5 best.pt of this fold) is frozen; selection on the inner split.
"""
import argparse, json, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import YOLO_ROOT, fold_split, load_sample, to_tensor_img, metrics, mean_metrics, eval_images, dump
from dtsegnet_model import DTSegNet, roi_grid
from segformer_torch import load_imagenet_backbone

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True)
ap.add_argument('--det', required=True)
ap.add_argument('--mode', choices=['gt', 'pred', 'full'], default='gt')
ap.add_argument('--imagenet', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--iters', type=int, default=10000)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--lr', type=float, default=6e-5)
ap.add_argument('--eval-every', type=int, default=1000)
ap.add_argument('--jitter', type=float, default=0.15)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--device', default='cuda')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
dev = a.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
S = 512
split = fold_split(a.fold)
train = [load_sample(a.fold, i) for i in split['train']]
inner = [load_sample(a.fold, i) for i in split['inner']]
model = DTSegNet.from_yolo(a.det, YOLO_ROOT).to(dev)
load_imagenet_backbone(model.segmenter, a.imagenet)
model.detector.eval().requires_grad_(False)


@torch.no_grad()
def pred_rois(s):
    x = to_tensor_img(s['img'], dev).float()
    b, _ = model.detect(x)
    r = model.dilate(b, *s['mask'].shape)
    return r[(r[:, 2] > r[:, 0]) & (r[:, 3] > r[:, 1])]


rois_cache = {s['id']: pred_rois(s) for s in train + inner}
gray = {s['id']: model.to_gray(to_tensor_img(s['img'], dev).float()) for s in train}
gtm = {s['id']: torch.from_numpy(s['mask']).float().to(dev) for s in train}
pool = []
for s in train:
    H, W = s['mask'].shape
    g = model.dilate(torch.from_numpy(s['boxes']), H, W).to(dev)
    pool += [(s['id'], r, False) for r in g]
    if a.mode == 'pred':
        pool += [(s['id'], r, True) for r in rois_cache[s['id']]]
n_gt = sum(1 for p in pool if not p[2])
print(f'fold {a.fold} mode {a.mode}: train imgs {split["train"]} inner {split["inner"]} '
      f'test {split["test"]} | ROI pool {len(pool)} (gt {n_gt})', flush=True)


def jitter(r):
    w, h = r[2] - r[0], r[3] - r[1]
    sc = math.exp(random.uniform(-a.jitter, a.jitter))
    cx = (r[0] + r[2]) / 2 + random.uniform(-a.jitter, a.jitter) / 2 * w
    cy = (r[1] + r[3]) / 2 + random.uniform(-a.jitter, a.jitter) / 2 * h
    return torch.stack([cx - sc * w / 2, cy - sc * h / 2, cx + sc * w / 2, cy + sc * h / 2])


def batch_rois():
    xs, ys = [], []
    for sid, r, _ in random.sample(pool, a.bs):
        if a.mode == 'pred':
            r = jitter(r)
        H, W = gray[sid].shape
        g = roi_grid(r[None].float(), S, H, W)
        xs.append(F.grid_sample(gray[sid][None, None], g, mode='bilinear', align_corners=False))
        ys.append(F.grid_sample(gtm[sid][None, None], g, mode='nearest', align_corners=False))
    return torch.cat(xs), torch.cat(ys)


def batch_full():
    xs, ys = [], []
    for s in random.sample(train, min(a.bs, len(train))):
        g = gray[s['id']][None, None]
        xs.append(F.interpolate(g, size=(S, S), mode='bilinear', align_corners=False))
        ys.append(F.interpolate(gtm[s['id']][None, None], size=(S, S), mode='nearest'))
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def eval_full(samples):
    model.segmenter.eval(); rows = []
    for s in samples:
        g = model.to_gray(to_tensor_img(s['img'], dev).float())
        x = F.interpolate(g[None, None], size=(S, S), mode='bilinear', align_corners=False)
        lg = model.segmenter(((x / 255 - 0.5) / 0.5).expand(-1, 3, -1, -1))
        m = F.interpolate(lg, size=g.shape, mode='bilinear', align_corners=False)[0].argmax(0)
        rows.append({'id': s['id'], **metrics(s['mask'], m.cpu().numpy())})
    model.segmenter.train()
    return mean_metrics(rows), rows


def evaluate(samples):
    if a.mode == 'full':
        return eval_full(samples)
    return eval_images(model, samples, dev, rois_cache)


seg = model.segmenter.train()
opt = torch.optim.AdamW(seg.parameters(), lr=a.lr, betas=(0.9, 0.999), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1 - it / a.iters)
best, log, t0 = -1, [], time.time()
for it in range(1, a.iters + 1):
    x, y = batch_full() if a.mode == 'full' else batch_rois()
    if random.random() < 0.5: x, y = x.flip(-1), y.flip(-1)
    if random.random() < 0.5: x, y = x.flip(-2), y.flip(-2)
    x = ((x / 255 - 0.5) / 0.5).expand(-1, 3, -1, -1)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.startswith('cuda')):
        logit = seg(x)
    loss = F.cross_entropy(logit.float(), y[:, 0].long())
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if it % 100 == 0:
        print(f'it {it} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s', flush=True)
    if it % a.eval_every == 0 or it == a.iters:
        m, _ = evaluate(inner)
        log.append({'it': it, 'loss': loss.item(), **{f'inner_{k}': v for k, v in m.items()}})
        print(f'  [inner] it {it} F1 {m["f1"]:.4f} IoU {m["iou"]:.4f}', flush=True)
        if m['f1'] > best:
            best = m['f1']; torch.save(seg.state_dict(), out / 'seg_best.pt')
torch.save(seg.state_dict(), out / 'seg_last.pt')
seg.load_state_dict(torch.load(out / 'seg_best.pt', weights_only=True))
if a.mode != 'full':
    model.save(out / 'dtsegnet_best.pt')
# outer fold: touched once, after selection
test = [load_sample(a.fold, i) for i in split['test']]
rois_cache.update({s['id']: pred_rois(s) for s in test})
tm, rows = evaluate(test)
print(f'  [TEST] F1 {tm["f1"]:.4f} IoU {tm["iou"]:.4f} peak_mem {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f} GB', flush=True)
dump(out / 'result.json', {'args': vars(a), 'split': split, 'log': log, 'best_inner_f1': best,
                           'test': tm, 'test_rows': rows, 'minutes': (time.time() - t0) / 60,
                           'peak_mem_gb': torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0})
print('done', best, flush=True)
