"""Detector quality on the outer fold for each saved DTSegNet: precision/recall@IoU0.5 vs GT boxes,
mean IoU of matched boxes, and mean |area| change of predicted boxes."""
import sys, json
from pathlib import Path
import numpy as np, torch, torchvision
from common import YOLO_ROOT, fold_split, load_sample, to_tensor_img
from dtsegnet_model import DTSegNet
runs, dev = Path(sys.argv[1]), sys.argv[2]
out = {}
for c in ['seg_gt', 'j_ctrl', 'j_predstit', 'j_joint', 'j_joint_ng']:
    tp = fp = fn = 0; ious = []
    for k in range(5):
        f = runs / f'fold{k}' / c / 'dtsegnet_best.pt'
        if not f.exists(): continue
        m = DTSegNet.load(f, YOLO_ROOT).to(dev).eval()
        for i in fold_split(k)['test']:
            s = load_sample(k, i)
            with torch.no_grad():
                b, _ = m.detect(to_tensor_img(s['img'], dev).float())
            g = torch.from_numpy(s['boxes']).to(b)
            if len(b) == 0: fn += len(g); continue
            iou = torchvision.ops.box_iou(b, g)
            # greedy one-to-one matching
            used_p, used_g = set(), set()
            for idx in torch.argsort(iou.flatten(), descending=True).tolist():
                pi, gi = divmod(idx, iou.shape[1])
                if iou[pi, gi] < 0.5: break
                if pi in used_p or gi in used_g: continue
                used_p.add(pi); used_g.add(gi); ious.append(float(iou[pi, gi]))
            tp += len(used_p); fp += len(b) - len(used_p); fn += len(g) - len(used_g)
    if tp + fp:
        out[c] = dict(precision=tp / (tp + fp), recall=tp / (tp + fn), matched_iou=float(np.mean(ious)), tp=tp, fp=fp, fn=fn)
        print(f'{c:11s} P {out[c]["precision"]:.4f} R {out[c]["recall"]:.4f} matchedIoU {out[c]["matched_iou"]:.4f} (tp {tp} fp {fp} fn {fn})', flush=True)
json.dump(out, open(runs / 'det_eval.json', 'w'), indent=1)
