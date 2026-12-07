"""Inference-only test: fuse overlapping ROI predictions as soft probabilities
(what a differentiable stitch layer would do) instead of OR-ing hard masks."""
import sys, numpy as np, torch, torch.nn.functional as F, cv2
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # e2e/
from segformer_torch import build_from_pdparams
from dtsegnet_infer import load_detector, detect, SEG_SIZE

R = Path(sys.argv[1]); dev = sys.argv[2]
det = load_detector(R, sys.argv[3], dev); seg = build_from_pdparams(sys.argv[4]).to(dev)

@torch.no_grad()
def probs(gray, boxes, bs=32):
    crops = [np.asarray(gray.crop(tuple(int(v) for v in b))) for b in boxes]; out = []
    for s in range(0, len(crops), bs):
        ch = crops[s:s+bs]
        x = np.stack([cv2.resize(np.repeat(c[..., None], 3, 2).astype(np.float32), (SEG_SIZE, SEG_SIZE)) for c in ch])
        lg = seg(torch.from_numpy((x/255-0.5)/0.5).permute(0, 3, 1, 2).float().to(dev))
        for j, c in enumerate(ch):
            out.append(F.interpolate(lg[j:j+1], size=c.shape, mode='bilinear').softmax(1)[0, 1].cpu().numpy())
    return out

def fuse(shape, boxes, ps, how):
    H, W = shape; acc = np.zeros(shape); cnt = np.zeros(shape); orm = np.zeros(shape, bool)
    for (x0, y0, x1, y1), p in zip(boxes, ps):
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if cx1 <= cx0 or cy1 <= cy0: continue
        q = p[cy0-y0:cy1-y0, cx0-x0:cx1-x0]
        orm[cy0:cy1, cx0:cx1] |= q > 0.5
        if how == 'center':  # weight each crop's pixels by distance to its centre (crop border = less context)
            yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
            w = (1 - np.abs((xx - (x0+x1)/2) / max((x1-x0)/2, 1))) * (1 - np.abs((yy - (y0+y1)/2) / max((y1-y0)/2, 1))) + 1e-3
        else: w = 1.0
        acc[cy0:cy1, cx0:cx1] += w * q; cnt[cy0:cy1, cx0:cx1] += w
    if how == 'or': return orm
    return np.where(cnt > 0, acc / np.maximum(cnt, 1e-9), 0) > 0.5

def f1(g, p): tp = (g & p).sum(); return 2*tp/(2*tp + (p & ~g).sum() + (g & ~p).sum()), tp/((g | p).sum())
ids = {'val': [2, 7, 18, 22], 'test': [1, 5, 9, 14, 20]}
res = {}
for split, lst in ids.items():
    for i in lst:
        img = R / 'Dataset' / split / f'{i}.png'
        gt = np.array(Image.open(R / 'Dataset/segmentation_labels' / f'{i}.png')) >= 1
        boxes, _ = detect(det, img, faithful=False)
        gray = Image.open(img).convert('L'); ps = probs(gray, boxes)
        for how in ['or', 'mean', 'center']:
            res.setdefault((split, how), []).append(f1(gt, fuse(gt.shape, boxes, ps, how)))
for (split, how), v in res.items():
    v = np.array(v); print(f'{split:4s} {how:6s} F1={100*v[:,0].mean():.2f} IoU={100*v[:,1].mean():.2f}  per-img F1={np.round(100*v[:,0],2).tolist()}')
