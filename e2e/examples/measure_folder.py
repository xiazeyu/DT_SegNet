"""Measure precipitates in every image of a folder and write CSV tables.

    cd e2e
    uv run python examples/measure_folder.py ../Dataset/test --out measurements
    uv run python examples/measure_folder.py my_images --out results --px-size 2.5   # nm per pixel

Writes:
  <out>/images.csv     one row per image: precipitate area fraction, particle count, size statistics
  <out>/particles.csv  one row per particle: area, equivalent diameter, centroid, bounding box
  <out>/masks/*.png    binary masks (0/255)
Particles are 8-connected components of the predicted mask. With --px-size the areas and
diameters are also given in physical units (unit of px-size, squared for areas).
"""
import argparse
import csv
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
from infer import auto_device, list_images

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('images', nargs='+', help='image files and/or folders')
ap.add_argument('--out', default='measurements')
ap.add_argument('--ckpt', help='local checkpoint (default: the released one)')
ap.add_argument('--px-size', type=float, help='physical size of one pixel, e.g. nm/px')
ap.add_argument('--min-area', type=int, default=1, help='ignore particles smaller than this (px)')
ap.add_argument('--device', default=auto_device())
a = ap.parse_args()

model = DTSegNet.load(a.ckpt) if a.ckpt else DTSegNet.from_pretrained()
model = model.fuse_for_inference().to(a.device).eval()
out = Path(a.out)
(out / 'masks').mkdir(parents=True, exist_ok=True)
s = a.px_size

img_rows, part_rows = [], []
for p in list_images(a.images):
    img = np.array(Image.open(p).convert('RGB'))
    with torch.no_grad():
        mask = model(torch.from_numpy(img).permute(2, 0, 1).to(a.device))['mask'].cpu().numpy()
    Image.fromarray(mask.astype(np.uint8) * 255).save(out / 'masks' / f'{p.stem}.png')
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = []
    for k in range(1, n):  # 0 is the background
        x, y, w, h, area = stats[k]
        if area < a.min_area:
            continue
        d = 2 * np.sqrt(area / np.pi)
        areas.append(area)
        row = {'image': p.name, 'particle': len(areas), 'area_px': int(area), 'eq_diameter_px': round(d, 2),
               'centroid_x': round(cent[k][0], 1), 'centroid_y': round(cent[k][1], 1),
               'bbox_x': int(x), 'bbox_y': int(y), 'bbox_w': int(w), 'bbox_h': int(h)}
        if s:
            row.update(area_phys=round(area * s * s, 3), eq_diameter_phys=round(d * s, 3))
        part_rows.append(row)
    areas = np.array(areas, dtype=float)
    row = {'image': p.name, 'height': mask.shape[0], 'width': mask.shape[1],
           'area_fraction': round(float(mask.mean()), 5), 'n_particles': len(areas),
           'mean_area_px': round(areas.mean(), 1) if len(areas) else 0,
           'median_area_px': round(float(np.median(areas)), 1) if len(areas) else 0,
           'mean_eq_diameter_px': round(float(np.mean(2 * np.sqrt(areas / np.pi))), 2) if len(areas) else 0}
    if s:
        row.update(mean_area_phys=round(row['mean_area_px'] * s * s, 3),
                   mean_eq_diameter_phys=round(row['mean_eq_diameter_px'] * s, 3))
    img_rows.append(row)
    print(f"{p.name}: area fraction {row['area_fraction']:.2%}, {row['n_particles']} particles, "
          f"mean equivalent diameter {row['mean_eq_diameter_px']} px", flush=True)

for name, rows in (('images.csv', img_rows), ('particles.csv', part_rows)):
    if rows:
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
print(f'wrote {out}/images.csv, {out}/particles.csv and {out}/masks/')
