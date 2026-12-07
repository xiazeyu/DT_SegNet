# Inference

## Install

```bash
cd e2e
uv sync
```

`pyproject.toml` pins Python 3.11, `numpy<2` and `Pillow<10`, because the vendored YOLOv5 code (2022) calls `np.trapz` and `FreeTypeFont.getsize`. PyTorch is unpinned. The released checkpoint was tested with torch 2.15 on CUDA 13.2, on Apple MPS and on CPU.

The vendored YOLOv5 code has to stay at `../1_Detection_Model`, because the detector class is built from it. Keep `e2e/` inside the repository, or pass `yolo_root=` to the loaders.

## Command line

```bash
uv run python infer.py ../Dataset/test --out out                 # a folder; released checkpoint
uv run python infer.py a.png b.tif --ckpt my_model.pt --device cpu --conf 0.4
```

For each image it writes:

- `out/<name>.png`: the precipitate mask (0 = matrix, 255 = precipitate)
- `out/<name>_boxes.npy`: the dilated ROIs that were segmented, as int `x0, y0, x1, y1`

It also prints the ROI count and the area fraction. The default device is CUDA if available, then MPS, then CPU. On first use the released checkpoint (about 210 MB) is downloaded into `torch.hub.get_dir()/checkpoints/dtsegnet/` and checked against its SHA-256.

## Python

```python
import numpy as np, torch
from PIL import Image
from dtsegnet_model import DTSegNet

model = DTSegNet.from_pretrained().fuse_for_inference().to('cuda').eval()
img = torch.from_numpy(np.array(Image.open('sem.png').convert('RGB'))).permute(2, 0, 1).cuda()
out = model(img)
out['mask']     # (H, W) bool
out['boxes']    # (N, 4) detector boxes, image px
out['rois']     # (N, 4) dilated ROIs actually segmented
out['scores']   # (N,) detector confidences
```

- `forward` takes one image as a `(3, H, W)` RGB tensor with values 0..255, uint8 or float. Grayscale micrographs can be passed as RGB. The model converts to grayscale with PIL's weights anyway.
- `model.segment(img, rois)` runs stage 2 on ROIs of your choice, for example hand-corrected boxes.
- `seg_bs` sets how many ROI crops go through SegFormer at once. The default is 8 on CPU, where larger batches are limited by memory bandwidth, and 32 on GPU.

See [`examples/`](../examples) for complete scripts: a single image with an overlay, a folder to particle statistics as CSV, and a test-set evaluation.

## From the v1 release assets

`dtsegnet_e2e.pt` is built from the two v1 files with:

```bash
mkdir -p work && cd work
curl -LO https://github.com/xiazeyu/DT_SegNet/releases/download/v.1.1.2/detection.pt
curl -LO https://github.com/xiazeyu/DT_SegNet/releases/download/v.1.1.2/segmentation.pdparams
cd .. && uv run python convert.py work/detection.pt work/segmentation.pdparams work/dtsegnet_e2e.pt
```

## Agreement with the paper's outputs

This compares the released weights in this module with the paper code's masks in `Output/DT-SegNet` (`examples/evaluate_test_set.py`, `analysis/compare.py`):

| image | F1, this module | F1, paper code | pixels that differ |
|---|---|---|---|
| 1 | 87.67 | 87.92 | 0.08 % |
| 5 | 92.53 | 92.60 | 0.06 % |
| 9 | 87.48 | 87.55 | 0.17 % |
| 14 | 86.87 | 87.43 | 0.16 % |
| 20 | 95.03 | 94.48 | 0.15 % |
| **mean** | **89.91** (IoU 81.84) | **90.00** (IoU 81.94) | |

The differences are boundary pixels and a few particles whose detection confidence is right at the threshold. They come from resampling details such as GPU bilinear interpolation versus OpenCV, and from the edge-clamping fix described in [model.md](model.md).

## Speed

On an M2 Pro: about 2 s per image on MPS and about 6 s per image on the CPU, for 500×600 images with 50–80 particles. The detector costs the same for every image. The segmenter's cost grows with the number of particles, at one 512×512 crop per particle.

On CPU it matters that the SegFormer depthwise convolution receives a contiguous tensor. Without that, macOS/arm64 PyTorch takes a per-channel slow path that made the same 5 images take 6 minutes (see [model.md](model.md#segformer-port-segformer_torchpy)).

## Error analysis

`analysis/decompose.py` splits the released model's test error into detection and segmentation parts:

| replacement | F1 |
|---|---|
| none (released model) | 89.91 |
| ground-truth boxes instead of detections | 90.42 |
| perfect segmentation inside the predicted ROIs | 99.78 |

Nearly all of the remaining error is pixel classification inside the ROIs: about 56 % false positives and 42 % false negatives inside boxes. Only 2 % of the error is precipitate pixels that no ROI covers.
