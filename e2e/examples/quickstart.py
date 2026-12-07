"""Smallest end-to-end use of DT-SegNet: download the released checkpoint, segment one image,
print the precipitate statistics and save an overlay.

    cd e2e
    uv run python examples/quickstart.py ../Dataset/test/1.png
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # set before importing torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # e2e/

import cv2
import numpy as np
import torch
from PIL import Image

from dtsegnet_model import DTSegNet

image = Path(sys.argv[1] if len(sys.argv) > 1 else '../Dataset/test/1.png')
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

model = DTSegNet.from_pretrained().fuse_for_inference().to(device).eval()  # ~210 MB, cached after the first run
img = np.array(Image.open(image).convert('RGB'))                          # (H, W, 3) uint8
with torch.no_grad():
    out = model(torch.from_numpy(img).permute(2, 0, 1).to(device))        # (3, H, W) RGB 0..255

mask = out['mask'].cpu().numpy()                                          # (H, W) bool
print(f'{image.name}: {len(out["boxes"])} precipitates detected, area fraction {mask.mean():.2%}')

overlay = img.copy()
overlay[mask] = (0.5 * overlay[mask] + np.array([127, 0, 0])).astype(np.uint8)  # precipitates tinted red
for x0, y0, x1, y1 in out['boxes'].round().int().tolist():                  # detector boxes in green
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
Image.fromarray(overlay).save(f'{image.stem}_overlay.png')
print(f'saved {image.stem}_overlay.png')
