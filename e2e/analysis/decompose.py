"""Error decomposition: how much of DT-SegNet's error is the detector vs the segmenter."""
import sys, numpy as np, torch, pandas as pd
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # e2e/
from segformer_torch import build_from_pdparams
from dtsegnet_infer import segment_rois, stitch, DILATION

R = Path(sys.argv[1]); pred_dir = Path(sys.argv[2]); seg_w = sys.argv[3]; dev = sys.argv[4]
seg = build_from_pdparams(seg_w).to(dev)
def load(p):
    a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a
    return (a >= 1).astype(np.uint8)
def gt_boxes(txt, W, H):
    d = pd.read_csv(txt, sep=' ', header=None, names=['c', 'x', 'y', 'w', 'h'])
    x0 = ((d.x - DILATION * d.w / 2) * W).astype(int); x1 = ((d.x + DILATION * d.w / 2) * W).astype(int)
    y0 = ((d.y - DILATION * d.h / 2) * H).astype(int); y1 = ((d.y + DILATION * d.h / 2) * H).astype(int)
    return np.stack([x0, y0, x1, y1], 1)
def cover(shape, boxes):
    c = np.zeros(shape, bool); H, W = shape
    for x0, y0, x1, y1 in boxes: c[max(y0,0):min(y1,H), max(x0,0):min(x1,W)] = True
    return c
def f1(g, p):
    tp = (g & p).sum(); return 2 * tp / (2 * tp + (p & ~g).sum() + (g & ~p).sum())
rows = []
for img in sorted((R / 'Dataset/test').glob('*.png')):
    gt = load(R / 'Output/groundtruth' / img.name).astype(bool)
    pred = load(pred_dir / img.name).astype(bool)
    pb = np.load(pred_dir / f'{img.stem}_boxes.npy')
    gray = Image.open(img).convert('L'); W, H = gray.size
    cov = cover(gt.shape, pb)
    gb = gt_boxes(img.with_suffix('.txt'), W, H)
    oracle_det = stitch((H, W), gb, segment_rois(seg, gray, gb, dev), faithful=False).astype(bool)
    oracle_seg = gt & cov  # perfect segmentation inside predicted boxes
    fn = gt & ~pred; fp = pred & ~gt
    rows.append(dict(img=img.name, n_pred=len(pb), n_gt=len(gb),
        F1=f1(gt, pred), F1_gt_boxes=f1(gt, oracle_det), F1_perfect_seg_in_pred_boxes=f1(gt, oracle_seg),
        FN_outside_boxes=(fn & ~cov).sum() / max(fn.sum() + fp.sum(), 1),
        FN_inside_boxes=(fn & cov).sum() / max(fn.sum() + fp.sum(), 1),
        FP=fp.sum() / max(fn.sum() + fp.sum(), 1)))
df = pd.DataFrame(rows); pd.set_option('display.width', 200)
print((df.set_index('img') * 1).round(4)); print(df.mean(numeric_only=True).round(4).to_string())
