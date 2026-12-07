"""DT-SegNet in one PyTorch process: image -> YOLOv5 boxes -> dilated ROI crops
-> SegFormer-B1 -> stitched full-size mask + precipitate statistics.

No notebooks, no PaddlePaddle, no intermediate files. `--faithful` reproduces the
published notebook pipeline bit-for-bit (incl. its '%g' label rounding and the
edge-clamping paste); the default mode fixes those two quirks.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # e2e/
from segformer_torch import build_from_pdparams

DILATION = 1.5
SEG_SIZE = 512


def load_detector(repo, weights, device):
    sys.path.insert(0, str(Path(repo) / '1_Detection_Model'))
    _orig = torch.load
    torch.load = lambda *a, **k: _orig(*a, **{**k, 'weights_only': False})
    from models.common import DetectMultiBackend
    model = DetectMultiBackend(weights, device=torch.device(device), fp16=False)
    torch.load = _orig
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_coords
    return model, letterbox, non_max_suppression, scale_coords


@torch.no_grad()
def detect(det, img_path, imgsz=1280, conf=0.475, iou=0.45, faithful=True):
    model, letterbox, nms, scale_coords = det
    im0 = cv2.imread(str(img_path))  # BGR, like YOLOv5 LoadImages
    im = letterbox(im0, imgsz, stride=model.stride, auto=model.pt)[0]
    im = np.ascontiguousarray(im.transpose((2, 0, 1))[::-1])
    im = torch.from_numpy(im).to(model.device).float()[None] / 255
    pred = nms(model(im), conf, iou, None, False, max_det=1000)[0]
    pred[:, :4] = scale_coords(im.shape[2:], pred[:, :4], im0.shape).round()
    H, W = im0.shape[:2]
    xyxy = pred[:, :4].cpu().numpy().astype(np.float64)
    xc, yc = (xyxy[:, 0] + xyxy[:, 2]) / 2 / W, (xyxy[:, 1] + xyxy[:, 3]) / 2 / H
    bw, bh = (xyxy[:, 2] - xyxy[:, 0]) / W, (xyxy[:, 3] - xyxy[:, 1]) / H
    if faithful:  # detect.py writes labels with '%g' (6 significant digits)
        g = np.vectorize(lambda v: float('%g' % v))
        xc, yc, bw, bh = g(xc), g(yc), g(bw), g(bh)
    # notebook read_labels(): 1.5x dilation, int() truncation toward zero
    x0 = ((xc - DILATION * bw / 2) * W).astype(int)
    x1 = ((xc + DILATION * bw / 2) * W).astype(int)
    y0 = ((yc - DILATION * bh / 2) * H).astype(int)
    y1 = ((yc + DILATION * bh / 2) * H).astype(int)
    return np.stack([x0, y0, x1, y1], 1), pred[:, 4].cpu().numpy()


@torch.no_grad()
def segment_rois(seg, gray_pil, boxes, device, bs=8):
    """Crop (zero-padded like PIL), resize to 512, SegFormer, resize logits back, argmax."""
    crops = [np.asarray(gray_pil.crop(tuple(int(v) for v in b))) for b in boxes]
    masks = [None] * len(crops)
    for s in range(0, len(crops), bs):
        chunk = crops[s:s + bs]
        x = np.stack([cv2.resize(np.repeat(c[..., None], 3, 2).astype(np.float32),
                                 (SEG_SIZE, SEG_SIZE), interpolation=cv2.INTER_LINEAR)
                      for c in chunk])
        x = torch.from_numpy((x / 255.0 - 0.5) / 0.5).permute(0, 3, 1, 2).float().to(device)
        logits = seg(x)
        for j, c in enumerate(chunk):
            lg = F.interpolate(logits[j:j + 1], size=c.shape, mode='bilinear', align_corners=False)
            masks[s + j] = lg.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return masks


def stitch(shape, boxes, masks, faithful=True):
    H, W = shape
    if faithful:  # notebook: uint8 '+=' with coordinates clamped onto the border
        out = np.zeros((H, W), np.uint8)
        for (x0, y0, x1, y1), m in zip(boxes, masks):
            ys, xs = np.mgrid[0:y1 - y0, 0:x1 - x0]
            np.add.at(out, (np.clip(ys + y0, 0, H - 1), np.clip(xs + x0, 0, W - 1)), m)
        return (out >= 1).astype(np.uint8)
    out = np.zeros((H, W), bool)
    for (x0, y0, x1, y1), m in zip(boxes, masks):
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 > cx0 and cy1 > cy0:
            out[cy0:cy1, cx0:cx1] |= m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(bool)
    return out.astype(np.uint8)


def stats(mask):
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    return dict(area_fraction=float(mask.mean()), n_particles=int(n - 1),
                mean_area_px=float(areas.mean()) if len(areas) else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+')
    ap.add_argument('--repo', required=True)
    ap.add_argument('--det', required=True)
    ap.add_argument('--seg', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--faithful', action='store_true')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    det = load_detector(a.repo, a.det, a.device)
    seg = build_from_pdparams(a.seg).to(a.device)
    for p in map(Path, a.images):
        t = time.time()
        boxes, conf = detect(det, p, faithful=a.faithful)
        gray = Image.open(p).convert('L')
        masks = segment_rois(seg, gray, boxes, a.device)
        mask = stitch(gray.size[::-1], boxes, masks, faithful=a.faithful)
        Image.fromarray(mask * 255).save(out / p.name)
        np.save(out / f'{p.stem}_boxes.npy', boxes)
        print(f'{p.name}: {len(boxes)} ROIs, {stats(mask)}, {time.time() - t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
