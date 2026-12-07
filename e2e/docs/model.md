# The `DTSegNet` module

`dtsegnet_model.py` defines `DTSegNet(nn.Module)`, which holds both stages of DT-SegNet and the geometry between them. All of it is tensor operations on one device. A checkpoint is a single file.

```
image (3,H,W) RGB 0..255
  └─ letterbox to 1280 (pad 114) ─ YOLOv5l6 detector ─ NMS (conf 0.475, IoU 0.45) ─ boxes in image px
       └─ dilate 1.5x around the box centre (int truncation) ─ ROIs
            └─ grayscale ─ grid_sample crop to 512x512 ─ normalise ─ SegFormer-B1 ─ 2-class logits
                 └─ resize logits to each ROI ─ argmax ─ logical OR into the full-size mask
```

| attribute or method | what it is |
|---|---|
| `detector` | the vendored YOLOv5 `Model` class (`../1_Detection_Model/models/yolo.py`), built from the YAML stored in the checkpoint |
| `segmenter` | `segformer_torch.SegFormer` (MiT-B1 encoder + all-MLP head, 2 classes) |
| `cfg` | `conf`, `iou`, `imgsz`, `dilation`, `seg_size`, `max_det`; any of them can be overridden in `load(..., conf=0.4)` |
| `forward(img)` | full inference for one image: `{'mask', 'boxes', 'rois', 'scores'}` |
| `detect(img)` | stage 1 only: boxes in image pixels (rounded) and scores |
| `dilate(boxes, H, W)` | the paper's 1.5× ROI dilation |
| `segment(img, rois)` | stage 2 only, for any ROIs, including hand-drawn ones |
| `letterbox`, `crop_rois`, `paste` | the geometry pieces used by the above |
| `decode_raw`, `soft_paste`, `roi_grid` | differentiable versions used by joint training |
| `save`, `load`, `from_pretrained`, `from_yolo` | checkpoints (see below) |
| `fuse_for_inference()` | folds the detector's BatchNorm into its convolutions (call it after loading, for inference only) |

## Fidelity to the notebook pipeline

The notebook pipeline used YOLOv5's `detect.py`, then cropped ROIs with PIL, resized them with OpenCV, ran PaddleSeg and stitched the masks back with NumPy. This module reproduces that pipeline as follows:

- **Letterbox.** A GPU port of YOLOv5's `letterbox`. The resize result is rounded to uint8 levels the way `cv2.resize` returns them, and the padding value is 114.
- **Box dilation.** Computed in float64 on normalised centre and size, then truncated with `int()`, exactly like the notebook's NumPy code.
- **ROI crop.** `roi_grid` builds a `grid_sample` grid that reproduces `PIL.Image.crop(box)` followed by `cv2.resize(..., INTER_LINEAR)`. Outside the image the crop is zero-padded, as PIL does. The resize uses OpenCV's half-pixel sample positions and edge replication. The crop is taken from the grayscale image, computed with PIL `'L'` weights (0.299, 0.587, 0.114), replicated to 3 channels and normalised to `(x/255 - 0.5)/0.5`.
- **Stitching.** Logits are resized back to each ROI (bilinear), argmax'ed and OR-ed into the mask. The notebook clamped ROI pixels that fell outside the image onto the image border, which created small spurious particles along the edges. This module drops those pixels instead. That gives 1–2 fewer particles per image, and F1 is unchanged to two decimals.

With the released weights the masks differ from `Output/DT-SegNet` in 0.06–0.17 % of the pixels, nearly all of them on particle boundaries (`analysis/compare.py`). Test-set F1 is 89.91 here, against 90.00 for the paper code.

## Checkpoints

```python
from dtsegnet_model import DTSegNet
m = DTSegNet.from_pretrained()                    # GitHub release v2.0.0, cached under torch.hub.get_dir()
m = DTSegNet.load('work/dtsegnet_e2e.pt')         # a local file, e.g. from training
m = DTSegNet.from_yolo('runs/fold0/det/weights/best.pt')   # detector from a YOLOv5 run, segmenter untrained
m.save('my_model.pt')
```

- A checkpoint is a plain `dict` with `det_yaml`, `cfg`, `detector` (state_dict) and `segmenter` (state_dict). It loads with `torch.load(..., weights_only=True)` and contains no pickled classes.
- The detector architecture is rebuilt from `det_yaml` with the vendored YOLOv5 code. That code lives in `../1_Detection_Model` (`DEFAULT_YOLO_ROOT`); pass `yolo_root=` if you moved `e2e/` elsewhere.
- `from_pretrained()` checks the SHA-256 prefix of the download (`RELEASE_SHA256`).
- The released file stores the detector in fp16 (`save(..., det_half=True)`). That is lossless, because the v1 YOLOv5 checkpoint was itself fp16. `load()` casts the weights back to fp32. Checkpoints written by the training scripts keep fp32.
- `convert.py` builds the release file from the two v1 assets (`detection.pt` from YOLOv5, `segmentation.pdparams` from PaddleSeg). That is the only step that unpickles YOLOv5 objects.

## SegFormer port (`segformer_torch.py`)

MiT-B1 and the SegFormer head are written layer-for-layer after the PaddleSeg 2.7 code vendored in `../3_Segmentation_Model`, so PaddleSeg weights load directly with `load_paddle_state()`, without PaddlePaddle installed. A `.pdparams` file is a pickle of NumPy arrays. Four details have to match exactly:

- Paddle `Linear` stores weights as `[in, out]`, so they are transposed.
- Batch-norm statistics are renamed from `_mean`/`_variance` to `running_mean`/`running_var`.
- LayerNorm uses eps 1e-6 in the transformer blocks and stage norms, but 1e-5 in the patch embeddings and the attention's spatial-reduction norm.
- The decoder's `ConvBNReLU` has no convolution bias.

`load_imagenet_backbone()` initialises the encoder from PaddleSeg's ImageNet MiT-B1 weights for training.

One performance detail: the depthwise convolution in each MLP receives a tensor that is `transpose().reshape()`d from the token layout, a channels-last strided view. PyTorch builds without oneDNN, such as macOS arm64, run such a view through a per-channel slow path. The port calls `.contiguous()` first, which makes CPU inference about 13× faster (6 min 17 s → 29 s for the 5 test images on an M2 Pro).

## Differentiable parts (for joint training)

- **`roi_grid(boxes, size, H, W)`** returns sampling grids that are differentiable with respect to the box coordinates. A gradient on a crop pixel therefore moves the box.
- **`decode_raw(raw)`** decodes the detector's training-mode outputs into boxes with the inference-time formula, without breaking the autograd graph.
- **`soft_paste(probs, rois, H, W)`** is the inverse of the crop. It pastes per-ROI foreground probabilities onto the image with `grid_sample` and combines overlapping ROIs with a soft OR, `1 - Π(1 - p)`. A loss on the stitched mask then reaches both the segmenter and, through the ROI geometry, the detector's box regression.

`forward()` is inference only (`torch.no_grad()` and a hard argmax and OR). Training uses the pieces above; see [training.md](training.md).
