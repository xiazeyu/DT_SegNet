"""DT-SegNet inference with the single-file PyTorch checkpoint.

    uv run python infer.py ../Dataset/test --out work/out                    # released checkpoint
    uv run python infer.py img1.png img2.png --ckpt work/dtsegnet_e2e.pt --device cpu

For every image writes <name>.png (precipitate mask, 0/255) and <name>_boxes.npy (the dilated
ROIs, int x0,y0,x1,y1), and prints the ROI count and precipitate area fraction.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # a few ops have no MPS kernel; must be set before importing torch

import numpy as np
import torch
from PIL import Image

from dtsegnet_model import DTSegNet

EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def auto_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def list_images(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS) if p.is_dir() else [p]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('images', nargs='+', help='image files and/or folders')
    ap.add_argument('--ckpt', help='local checkpoint (default: download the released one)')
    ap.add_argument('--out', default='out')
    ap.add_argument('--device', default=auto_device())
    ap.add_argument('--conf', type=float, help='detector confidence threshold (default 0.475)')
    a = ap.parse_args()

    over = {} if a.conf is None else {'conf': a.conf}
    model = DTSegNet.load(a.ckpt, **over) if a.ckpt else DTSegNet.from_pretrained(**over)
    model = model.fuse_for_inference().to(a.device).eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in list_images(a.images):
        img = torch.from_numpy(np.array(Image.open(p).convert('RGB'))).permute(2, 0, 1).to(a.device)
        t = time.time()
        with torch.no_grad():
            r = model(img)
        mask = r['mask'].cpu().numpy().astype(np.uint8)
        Image.fromarray(mask * 255).save(out / f'{p.stem}.png')
        np.save(out / f'{p.stem}_boxes.npy', r['rois'].cpu().numpy().astype(int))
        print(f'{p.name}: {len(r["rois"])} ROIs, area_frac={mask.mean():.4f}, {time.time() - t:.2f}s', flush=True)


if __name__ == '__main__':
    main()
