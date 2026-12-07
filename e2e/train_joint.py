"""Joint (end-to-end) fine-tuning of DT-SegNet as one module, for one outer fold (--fold -1: original split).

Starts from the fold's two-stage model (YOLOv5 best.pt + SegFormer trained on GT crops)
and optimises

    L = det_w * L_yolo(det)  +  L_crop(seg on ROI crops)  +  stitch_w * L_stitch(full image)

L_stitch is computed on the soft-OR of all sampled ROI predictions pasted back into the
image frame (differentiable paste), i.e. on the quantity the method outputs. With
--boxes pred the ROIs are the detector's own (NMS-selected) predictions; with
--box-grad 1 the paste geometry back-propagates into the detector's box regression.

Variants used in the experiments:
  ctrl      --train-det 0 --boxes gt   --stitch-w 0      (same extra budget, paper-style)
  predstit  --train-det 0 --boxes pred --stitch-w 1      (test-time ROIs + image-level loss)
  joint     --train-det 1 --boxes pred --stitch-w 1 --box-grad 1
  joint_ng  --train-det 1 --boxes pred --stitch-w 1 --box-grad 0
"""
import argparse, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import yaml

from common import YOLO_ROOT, fold_split, load_sample, to_tensor_img, eval_images, dump
from dtsegnet_model import DTSegNet, roi_grid

ap = argparse.ArgumentParser()
ap.add_argument('--fold', type=int, required=True)
ap.add_argument('--init', required=True, help='dtsegnet_best.pt of the fold (two-stage model)')
ap.add_argument('--out', required=True)
ap.add_argument('--iters', type=int, default=3000)
ap.add_argument('--img-bs', type=int, default=2)
ap.add_argument('--rois', type=int, default=12, help='ROIs sampled per image per step')
ap.add_argument('--lr-seg', type=float, default=2e-5)
ap.add_argument('--lr-det', type=float, default=1e-4)
ap.add_argument('--det-w', type=float, default=1.0)
ap.add_argument('--stitch-w', type=float, default=1.0)
ap.add_argument('--boxes', choices=['gt', 'pred'], default='pred')
ap.add_argument('--box-grad', type=int, default=1)
ap.add_argument('--train-det', type=int, default=1)
ap.add_argument('--conf-train', type=float, default=0.475)
ap.add_argument('--eval-every', type=int, default=500)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--device', default='cuda')
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
dev = a.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
amp = dict(device_type='cuda', dtype=torch.bfloat16, enabled=dev.startswith('cuda'))
split = fold_split(a.fold)
train = [load_sample(a.fold, i) for i in split['train']]
inner = [load_sample(a.fold, i) for i in split['inner']]

model = DTSegNet.load(a.init, YOLO_ROOT).to(dev)
det, seg = model.detector, model.segmenter
from utils.loss import ComputeLoss  # vendored YOLOv5 (path set by DTSegNet)

hyp = yaml.safe_load(open(YOLO_ROOT / 'data/hyps/hyp.scratch-low.yaml'))
nl = det.model[-1].nl
hyp['box'] *= 3 / nl; hyp['cls'] *= 1 / 80 * 3 / nl; hyp['obj'] *= (model.cfg['imgsz'] / 640) ** 2 * 3 / nl
hyp['label_smoothing'] = 0.0
det.hyp, det.nc = hyp, 1
compute_loss = ComputeLoss(det)


def set_train_mode():
    model.train()
    if a.train_det:
        for m in det.modules():  # batch of 2 images: keep detector BN statistics frozen
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    else:
        det.eval()


det.requires_grad_(bool(a.train_det))
set_train_mode()
params = [{'params': seg.parameters(), 'lr': a.lr_seg, 'weight_decay': 0.01}]
opt_seg = torch.optim.AdamW(seg.parameters(), lr=a.lr_seg, weight_decay=0.01)
opt_det = torch.optim.SGD(det.parameters(), lr=a.lr_det, momentum=0.937, nesterov=True,
                          weight_decay=5e-4) if a.train_det else None
poly = lambda it: 1 - it / a.iters
sch = [torch.optim.lr_scheduler.LambdaLR(o, poly) for o in (opt_seg, opt_det) if o is not None]


def augment(s):
    img = to_tensor_img(s['img'], dev).float()
    mask = torch.from_numpy(s['mask']).float().to(dev)
    b = torch.from_numpy(s['boxes']).to(dev).clone()
    H, W = mask.shape
    if random.random() < 0.5:
        img, mask = img.flip(-1), mask.flip(-1); b[:, [0, 2]] = W - b[:, [2, 0]]
    if random.random() < 0.5:
        img, mask = img.flip(-2), mask.flip(-2); b[:, [1, 3]] = H - b[:, [3, 1]]
    if random.random() < 0.5:  # rot90 CCW: (x, y) -> (y, W - x)
        img, mask = torch.rot90(img, 1, (1, 2)), torch.rot90(mask, 1, (0, 1))
        b = torch.stack([b[:, 1], W - b[:, 2], b[:, 3], W - b[:, 0]], 1)
    c, o = random.uniform(0.9, 1.1), random.uniform(-10, 10)
    img = ((img - img.mean()) * c + img.mean() + o).clamp(0, 255).round()
    return img, mask, b


def select_rois(dec_b, r, pad, H, W):
    """dec_b (N, no) decoded predictions of one image (letterbox px) -> dilated ROIs in image px."""
    conf = dec_b[:, 4] * dec_b[:, 5]
    keep = (conf > a.conf_train).nonzero()[:, 0]
    if len(keep) == 0:
        return None
    xywh = dec_b[keep, :4]
    xyxy = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
    k2 = torchvision.ops.nms(xyxy.detach().float(), conf[keep].detach().float(), model.cfg['iou'])
    xyxy = xyxy[k2]
    if not a.box_grad:
        xyxy = xyxy.detach()
    bx = (xyxy[:, [0, 2]] - pad[0]) / r
    by = (xyxy[:, [1, 3]] - pad[1]) / r
    bx, by = bx.clamp(0, W), by.clamp(0, H)
    boxes = torch.stack([bx[:, 0], by[:, 0], bx[:, 1], by[:, 1]], 1)
    rois = model.dilate(boxes, H, W, integer=False)
    ok = (rois[:, 2] - rois[:, 0] > 2) & (rois[:, 3] - rois[:, 1] > 2)
    return rois[ok] if ok.any() else None


def dice_bce(P, M, cover):
    P, M = P[cover], M[cover]
    bce = F.binary_cross_entropy(P.clamp(1e-6, 1 - 1e-6), M)
    dice = 1 - (2 * (P * M).sum() + 1) / (P.sum() + M.sum() + 1)
    return bce + dice


S = model.cfg['seg_size']
best, log, t0 = -1.0, [], time.time()
for it in range(1, a.iters + 1):
    batch = [augment(s) for s in random.sample(train, a.img_bs)]
    # ---- detector ----
    l_det = torch.zeros((), device=dev)
    dec = None
    if a.train_det:
        xs, metas, targets = [], [], []
        for bi, (img, mask, b) in enumerate(batch):
            x, r, pad = model.letterbox(img, auto=False)
            xs.append(x); metas.append((r, pad))
            s_ = model.cfg['imgsz']
            lb = b * r + torch.tensor([pad[0], pad[1], pad[0], pad[1]], device=dev)
            xywh = torch.stack([(lb[:, 0] + lb[:, 2]) / 2, (lb[:, 1] + lb[:, 3]) / 2,
                                lb[:, 2] - lb[:, 0], lb[:, 3] - lb[:, 1]], 1) / s_
            targets.append(torch.cat([torch.full((len(b), 1), bi, device=dev),
                                      torch.zeros(len(b), 1, device=dev), xywh], 1))
        with torch.autocast(**amp):
            raw = det(torch.cat(xs))
        l_det, _ = compute_loss([p.float() for p in raw], torch.cat(targets))
        l_det = l_det / a.img_bs
        if a.boxes == 'pred':
            dec = model.decode_raw(raw)
    # ---- ROIs ----
    crops, labels, roi_list = [], [], []
    for bi, (img, mask, b) in enumerate(batch):
        H, W = mask.shape
        rois = None
        if a.boxes == 'pred':
            if dec is not None:
                rois = select_rois(dec[bi], *metas[bi], H, W)
            else:  # frozen detector: inference-mode boxes
                bb, _ = model.detect(img)
                rois = model.dilate(bb, H, W)
                rois = rois[(rois[:, 2] > rois[:, 0]) & (rois[:, 3] > rois[:, 1])]
                rois = rois if len(rois) else None
        if rois is None:
            rois = model.dilate(b, H, W)
        rois = rois[torch.randperm(len(rois), device=dev)[:a.rois]]
        gray = model.to_gray(img)
        g = roi_grid(rois.detach().float(), S, H, W)  # seg input: detached geometry
        crops.append(F.grid_sample(gray[None, None].expand(len(rois), 1, H, W), g,
                                   mode='bilinear', align_corners=False))
        labels.append(F.grid_sample(mask[None, None].expand(len(rois), 1, H, W), g,
                                    mode='nearest', align_corners=False))
        roi_list.append(rois)
    x = ((torch.cat(crops) / 255 - 0.5) / 0.5).expand(-1, 3, -1, -1)
    with torch.autocast(**amp):
        logits = seg(x)
    logits = logits.float()
    l_crop = F.cross_entropy(logits, torch.cat(labels)[:, 0].long())
    # ---- image-level loss on the stitched output ----
    l_stitch = torch.zeros((), device=dev)
    if a.stitch_w > 0:
        probs = logits.softmax(1)[:, 1]
        i0 = 0
        for (img, mask, b), rois in zip(batch, roi_list):
            n = len(rois)
            P, cover, (wx0, wy0) = model.soft_paste(probs[i0:i0 + n], rois, *mask.shape)
            M = mask[wy0:wy0 + P.shape[0], wx0:wx0 + P.shape[1]]
            l_stitch = l_stitch + dice_bce(P, M, cover) / len(batch)
            i0 += n
    loss = a.det_w * l_det + l_crop + a.stitch_w * l_stitch
    opt_seg.zero_grad(set_to_none=True)
    if opt_det: opt_det.zero_grad(set_to_none=True)
    loss.backward()
    gn = 0.0
    if opt_det:
        gn = float(torch.nn.utils.clip_grad_norm_(det.parameters(), 10.0))
        opt_det.step()
    opt_seg.step()
    for s_ in sch: s_.step()
    if it % 50 == 0 or it == 1:
        print(f'it {it} loss {loss.item():.4f} det {float(l_det):.4f} crop {l_crop.item():.4f} '
              f'stitch {float(l_stitch):.4f} det_gn {gn:.3g} {time.time()-t0:.0f}s', flush=True)
    if it % a.eval_every == 0 or it == a.iters:
        m, _ = eval_images(model, inner, dev)
        set_train_mode()
        log.append({'it': it, 'loss': loss.item(), **{f'inner_{k}': v for k, v in m.items()}})
        print(f'  [inner] it {it} F1 {m["f1"]:.4f} IoU {m["iou"]:.4f}', flush=True)
        if m['f1'] > best:
            best = m['f1']; model.save(out / 'dtsegnet_best.pt')
# also evaluate the starting point on inner for reference was done by train_seg; final test:
model = DTSegNet.load(out / 'dtsegnet_best.pt', YOLO_ROOT).to(dev).eval()
test = [load_sample(a.fold, i) for i in split['test']]
tm, rows = eval_images(model, test, dev)
print(f'  [TEST] F1 {tm["f1"]:.4f} IoU {tm["iou"]:.4f} peak_mem {torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0:.1f} GB', flush=True)
dump(out / 'result.json', {'args': vars(a), 'split': split, 'log': log, 'best_inner_f1': best,
                           'test': tm, 'test_rows': rows, 'minutes': (time.time() - t0) / 60,
                           'peak_mem_gb': torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0})
