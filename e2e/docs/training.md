# Training

Training runs in three stages, each a separate script. Every stage writes a `DTSegNet` checkpoint (`dtsegnet_best.pt`) that `infer.py --ckpt` and `DTSegNet.load()` accept.

1. **Detector:** the vendored YOLOv5 `train.py`, unchanged, with `slurm/det.sbatch`.
2. **Segmenter:** `train_seg.py`, on ROI crops (or whole images for the single-stage baseline). The detector stays frozen.
3. **Joint fine-tuning (optional):** `train_joint.py`, which trains detector and segmenter together through the differentiable crop and paste.

For a one-GPU run without Slurm on the paper's split, see [`examples/train_original_split.sh`](../examples/train_original_split.sh).

## Data and splits

The scripts read the repository's `Dataset/` as it is:

- Images and YOLO box labels (`<id>.png`, `<id>.txt`) are in `Dataset/{train,val,test}` and `Dataset/KFold/<k>/{train,val}`.
- Masks are in `Dataset/segmentation_labels/<id>.png`.

`common.py` defines the splits:

| `--fold` | training images | selection set | test set |
|---|---|---|---|
| `-1` | `Dataset/train` (15) | `Dataset/val` (4) | `Dataset/test` (5), the paper's split |
| `0`–`4` | `KFold/<k>/train` minus 3 held out | 3 held-out images (seed `1000+k`) | `KFold/<k>/val` (4–5) |

All checkpoint selection uses the selection set. The test set is evaluated once, at the end of each script, and written to `result.json`.

To train on your own data, use the same layout: an image, a YOLO `.txt` with one class, and a binary mask per image. Then add a split function to `common.py`.

## 1. Detector

```bash
uv run python make_det_data.py <k> runs/fold<k>     # data YAML + image lists for fold k (needs common.py's split)
cd ../1_Detection_Model
uv run --project ../e2e python train.py --img 1280 --batch-size 8 --epochs 1000 --patience 300 \
  --data ../e2e/runs/fold<k>/det_data.yaml --weights yolov5l6.pt --cache ram --workers 4 --seed 0 \
  --project ../e2e/runs/fold<k> --name det --exist-ok
```

- The starting weights are the COCO `yolov5l6.pt` from YOLOv5 v6.2 (`https://github.com/ultralytics/yolov5/releases/download/v6.2/yolov5l6.pt`). Training uses the vendored hyperparameters (`hyp.scratch-low`).
- Set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. The 2022 YOLOv5 code unpickles whole models, which newer PyTorch blocks by default. Also set `YOLOv5_AUTOINSTALL=false`, so that YOLOv5 does not try to pip-install `opencv-python` next to the headless build.
- YOLOv5 checks mixed precision on `1_Detection_Model/data/images/bus.jpg` before training. If that check fails, it silently trains in FP32, and batch 8 at 1280 px no longer fits in 24 GB. The image is in the repository; `det.sbatch` refuses to start without it.
- On one MIG 1g.24gb slice this takes about 19 GB and about 2 s per epoch with 16 training images. Up to 1000 epochs take about 30 min. In the 5-fold runs, three folds stopped early, at 897–961 epochs.

## 2. Segmenter (`train_seg.py`)

```bash
uv run python train_seg.py --fold -1 --det work/pretrained/detection.pt --mode gt \
  --imagenet work/pretrained/mit_b1.pdparams --out work/orig/seg_gt
```

| `--mode` | training inputs |
|---|---|
| `gt` | crops of 1.5×-dilated ground-truth boxes, the paper's protocol |
| `pred` | the frozen detector's own predicted ROIs plus GT ROIs, each with random box jitter (`--jitter 0.15`), so the segmenter sees the boxes it gets at test time |
| `full` | whole images resized to 512×512, the paper's single-stage baseline |

- `--det` is a YOLOv5 checkpoint, used both for the `pred` ROIs and for the full-pipeline evaluation.
- `--imagenet` is PaddleSeg's ImageNet MiT-B1, from `https://bj.bcebos.com/paddleseg/dygraph/backbone/mix_vision_transformer_b1.tar.gz` (the `model.pdparams` inside).
- The defaults reproduce the paper's sample budget: 10 000 iterations × batch 8 = 80k crops. They use AdamW with learning rate 6e-5, weight decay 0.01 and linear decay, CE loss, h/v flips, and bf16 autocast on CUDA.
- Every `--eval-every` iterations (default 1000) the **full pipeline** (detector, ROIs, segmentation, stitching) is scored on the selection images by F1. The best step is kept.
- Outputs: `seg_best.pt` (segmenter state_dict), `dtsegnet_best.pt` (detector + best segmenter, not written in `full` mode) and `result.json` (arguments, log, test metrics per image).
- On one MIG 1g.24gb slice it uses about 8 GB and takes about 22 min.

## 3. Joint fine-tuning (`train_joint.py`)

```bash
uv run python train_joint.py --fold -1 --init work/orig/seg_gt/dtsegnet_best.pt --out work/orig/j_joint \
  --train-det 1 --boxes pred --stitch-w 1 --box-grad 1
```

It starts from a two-stage model and minimises

```
L = det_w · L_yolo  +  L_crop  +  stitch_w · L_stitch
```

- **L_yolo** is YOLOv5's own loss (`utils/loss.py: ComputeLoss`), with the `hyp.scratch-low` gains scaled as `train.py` scales them for 1 class, 4 output layers and 1280 px.
- **L_crop** is cross-entropy on the ROI crops.
- **L_stitch** is BCE + Dice on the **stitched** image-level probability map, the soft-OR `soft_paste` of the sampled ROIs, over the pixels those ROIs cover. It is a loss on what the method actually outputs.

Each step, for a batch of `--img-bs 2` images:

1. Augment with h/v flips, rot90, ±10 % contrast and ±10 grey-level brightness. Flips and rotation are applied to image, mask and boxes together.
2. The detector runs in training mode and gives L_yolo. With `--boxes pred`, its raw outputs are decoded with `decode_raw` (autograd intact). Boxes above `--conf-train 0.475` go through NMS (indices only), get un-letterboxed and are dilated 1.5× in float.
3. Sample `--rois 12` ROIs per image. They are cropped with `roi_grid` on **detached** geometry, so the segmenter's input does not depend on the boxes.
4. The segmenter's crop probabilities are pasted back with `soft_paste` on the **non-detached** ROIs. With `--box-grad 1`, L_stitch's gradient flows into the box coordinates and so into the detector's box regression. With `--box-grad 0`, the boxes are detached and the detector only learns from L_yolo.

Optimisation:

- Detector: SGD with Nesterov momentum 0.937, learning rate `--lr-det 1e-4` and gradient clip 10. Its BatchNorm layers are kept in eval mode, because batches of 2 images make the statistics meaningless.
- Segmenter: AdamW with learning rate `--lr-seg 2e-5`.
- Both decay linearly over `--iters 3000`. Selection runs on full-image F1 every `--eval-every 500`.
- On one MIG 1g.24gb slice it uses about 16 GB and takes about 25 min.

| variant (experiments) | flags |
|---|---|
| C, control | `--train-det 0 --boxes gt --stitch-w 0` (same extra budget, paper-style crops) |
| J1 | `--train-det 0 --boxes pred --stitch-w 1` (test-time ROIs plus stitched loss, detector frozen) |
| J2 | `--train-det 1 --boxes pred --stitch-w 1 --box-grad 1` (fully joint) |
| J3 | `--train-det 1 --boxes pred --stitch-w 1 --box-grad 0` |

## Slurm (as used for the experiments)

`slurm/` has array jobs for UVA Rivanna. Change the partition and GRES lines for another cluster; one 24 GB GPU per task is enough.

```bash
export DTSEG_REPO=/path/to/DT_SegNet ROOT=/path/to/workdir
mkdir -p $ROOT/logs $ROOT/pretrained      # yolov5l6.pt, mit_b1.pdparams, (orig split) detection.pt
cd $ROOT
d=$(sbatch --parsable -A <allocation> $DTSEG_REPO/e2e/slurm/det.sbatch)                       # 5 folds
s=$(sbatch --parsable -A <allocation> --dependency=afterok:$d $DTSEG_REPO/e2e/slurm/seg.sbatch)  # 5 folds x {gt,pred,full}
sbatch -A <allocation> --dependency=afterok:$s $DTSEG_REPO/e2e/slurm/joint.sbatch               # 5 folds x 4 variants
# original split, 3 seeds, released detector:
s=$(sbatch --parsable -A <allocation> $DTSEG_REPO/e2e/slurm/orig_seg.sbatch)
sbatch -A <allocation> --dependency=afterok:$s $DTSEG_REPO/e2e/slurm/orig_joint.sbatch
```

- `sbatch` passes your environment to the job; `slurm/env.sh` reads `DTSEG_REPO` and `ROOT` from it.
- `ITERS`, `EVAL` and `EPOCHS` override the iteration and epoch counts for quick tests, for example `EPOCHS=3 ITERS=40 EVAL=20`.
- On RHEL-based clusters, uv's standalone Python does not find the system CA bundle. `env.sh` points `SSL_CERT_FILE` at `/etc/pki/tls/certs/ca-bundle.crt` when that file exists.

Then build the tables:

```bash
uv run python aggregate.py $ROOT/runs            # 5-fold table + paired Wilcoxon tests
uv run python det_eval.py $ROOT/runs cuda        # detector precision/recall of each saved model
uv run python aggregate_orig.py $ROOT/runs_orig  # original split vs the paper code's Output/
```

## Devices

On CUDA the training scripts use bf16 autocast. On MPS and CPU they run in fp32. That works for short smoke runs, such as `--iters 4 --eval-every 2`, but a full run needs a GPU.
