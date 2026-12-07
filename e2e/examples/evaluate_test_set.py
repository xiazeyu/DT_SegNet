"""Score a checkpoint on the paper's 5 test images against the manual labels.

    cd e2e
    uv run python examples/evaluate_test_set.py                          # released checkpoint
    uv run python examples/evaluate_test_set.py --ckpt work/orig/j_joint/dtsegnet_best.pt

The released checkpoint gives F1 89.91 / IoU 81.84; the paper code's own outputs
(Output/DT-SegNet) give 90.00 / 81.94 (boundary-pixel differences, see docs/inference.md).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # set before importing torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # e2e/

import torch

from common import ORIG, eval_images, fold_split, load_sample
from dtsegnet_model import DTSegNet
from infer import auto_device

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ckpt', help='local checkpoint (default: the released one)')
ap.add_argument('--device', default=auto_device())
a = ap.parse_args()

model = DTSegNet.load(a.ckpt) if a.ckpt else DTSegNet.from_pretrained()
model = model.fuse_for_inference().to(a.device).eval()
samples = [load_sample(ORIG, i) for i in fold_split(ORIG)['test']]
mean, rows = eval_images(model, samples, a.device)
for r in rows:
    print(f"{r['id']:>2}.png  F1 {100 * r['f1']:.2f}  IoU {100 * r['iou']:.2f}  "
          f"area fraction {100 * r['area_frac_pred']:.2f}% (label {100 * r['area_frac_gt']:.2f}%)")
print(f"mean   F1 {100 * mean['f1']:.2f}  IoU {100 * mean['iou']:.2f}  "
      f"area-fraction abs. error {100 * mean['area_frac_abs_err']:.2f} pp")
