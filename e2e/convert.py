"""Build the single-file DTSegNet checkpoint from the two v1 release assets.

    uv run python convert.py work/detection.pt work/segmentation.pdparams work/dtsegnet_e2e.pt

(v1 assets: https://github.com/xiazeyu/DT_SegNet/releases/tag/v.1.1.2). The detector is stored in
fp16 like the YOLOv5 checkpoint it comes from, so the conversion is lossless.
"""
import argparse

import torch

from dtsegnet_model import DTSegNet, import_yolo
from segformer_torch import load_paddle_state

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('detection_pt')
ap.add_argument('segmentation_pdparams')
ap.add_argument('out')
ap.add_argument('--yolo-root', help='vendored YOLOv5 code (default: ../1_Detection_Model)')
a = ap.parse_args()

import_yolo(a.yolo_root)
ck = torch.load(a.detection_pt, map_location='cpu', weights_only=False)  # one-time unpickle of the YOLOv5 object
src = ck.get('ema') or ck['model']
m = DTSegNet(src.float().yaml, a.yolo_root)
m.detector.load_state_dict(src.state_dict())
missing, unexpected = m.segmenter.load_state_dict(load_paddle_state(a.segmentation_pdparams), strict=False)
assert not unexpected and all(k.endswith('num_batches_tracked') for k in missing)
m.save(a.out, det_half=True)
print('saved', a.out, f'{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M params')
