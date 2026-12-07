# DT-SegNet in PyTorch (`e2e/`)

This folder runs DT-SegNet, the YOLOv5 detector followed by SegFormer segmentation on the detected regions, as **one `torch.nn.Module`** loaded from **one checkpoint file**. It needs no PaddlePaddle, no notebooks and no intermediate files. It also contains the training code and results of a study that trains the two stages end to end.

This is the maintained version of DT-SegNet (v2). The original implementation (notebooks, PaddleSeg in `3_Segmentation_Model/`) is kept outside this folder as the legacy v1 and is no longer maintained. This folder reuses the vendored YOLOv5 code in `1_Detection_Model/` and the `Dataset/`.

- **Same results as the paper code.** With the released weights, test F1 is 89.91 / IoU 81.84, against 90.00 / 81.94 for `Output/DT-SegNet`. 0.06–0.17 % of pixels differ, almost all on particle boundaries.
- **One file:** `dtsegnet_e2e.pt` (about 210 MB, [release v2.0.0](https://github.com/xiazeyu/DT_SegNet/releases/tag/v2.0.0)), downloaded automatically.
- **Runs on CUDA, Apple MPS or CPU.** On an M2 Pro it takes about 2 s per image on MPS and about 6 s per image on the CPU.
- **Differentiable ROI crop and paste,** so detector and segmenter can be trained jointly.

## Quick start

```bash
cd e2e
uv sync                                               # Python 3.11 environment
uv run python infer.py ../Dataset/test --out out      # masks + ROIs per image
uv run python examples/quickstart.py ../Dataset/test/1.png
uv run python examples/measure_folder.py ../Dataset/test --out measurements --px-size 2.5
```

```python
from dtsegnet_model import DTSegNet
model = DTSegNet.from_pretrained().fuse_for_inference().to('cuda').eval()
out = model(img)          # img: (3, H, W) RGB tensor 0..255 -> {'mask', 'boxes', 'rois', 'scores'}
```

## Documentation

| | |
|---|---|
| [docs/inference.md](docs/inference.md) | installation, command line, Python API, agreement with the paper outputs, speed, error analysis |
| [docs/model.md](docs/model.md) | how the module works: pipeline geometry, checkpoint format, the Paddle→PyTorch SegFormer port, differentiable parts |
| [docs/training.md](docs/training.md) | data and splits, training the detector, segmenter and joint model, Slurm scripts, compute |
| [docs/experiments.md](docs/experiments.md) | the end-to-end training study: protocols, results, findings |

## Examples

| | |
|---|---|
| [examples/quickstart.py](examples/quickstart.py) | download the checkpoint, segment one image, print statistics, save an overlay |
| [examples/measure_folder.py](examples/measure_folder.py) | a folder of micrographs to CSV tables (area fraction, particle count, sizes, optionally in nm) and masks |
| [examples/evaluate_test_set.py](examples/evaluate_test_set.py) | score a checkpoint on the paper's 5 test images |
| [examples/train_original_split.sh](examples/train_original_split.sh) | train the segmenter and the joint model on one GPU, without Slurm |

## Does end-to-end training help?

Not measurably. Joint training, with gradients reaching the detector's boxes through the stitched mask, matches a control model given the same extra training. That held both in 5-fold cross-validation and on the paper's split with 3 seeds. Almost all of DT-SegNet's remaining error is inside the ROIs, which bounds what better boxes can do. Test F1 on the paper's split:

| model | test F1 |
|---|---|
| paper code, released DT-SegNet | 90.00 |
| paper code, single-stage SegFormer-B1 | 86.96 |
| this code, single-stage | 86.91 ± 0.34 |
| this code, two-stage (paper protocol) | 89.20 ± 0.43 |
| this code, control with the same extra budget | 88.99 ± 0.48 |
| this code, joint training with box gradients | 89.29 ± 0.56 |

Full tables, the 5-fold results and the detector analysis are in [docs/experiments.md](docs/experiments.md).

## Files

| file | purpose |
|---|---|
| `dtsegnet_model.py` | the `DTSegNet` module and its checkpoint I/O |
| `segformer_torch.py` | SegFormer MiT-B1 in PyTorch, plus a reader for PaddleSeg `.pdparams` |
| `infer.py`, `convert.py` | inference command line; v1 release assets → single checkpoint |
| `common.py` | splits (5-fold and the paper's), metrics, evaluation |
| `train_seg.py`, `train_joint.py`, `make_det_data.py` | training (see docs/training.md) |
| `aggregate.py`, `aggregate_orig.py`, `det_eval.py` | result tables and tests |
| `slurm/` | Slurm array jobs used for the experiments |
| `analysis/` | the first notebook-faithful port, pixel comparison, error decomposition, overlap-fusion test |
| `results/` | `result.json` of every experiment run, plus summary tables |
| `examples/`, `docs/` | see above |
