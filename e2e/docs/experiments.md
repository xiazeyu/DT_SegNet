# End-to-end training study

Can DT-SegNet's two stages be trained together, end to end, and does that help? This page holds the protocols, configurations and results. The code is in [training.md](training.md). The per-run `result.json` files and the summary tables are in [`../results/`](../results).


## Configurations

| id | what is trained |
|---|---|
| B0 | single-stage SegFormer-B1 on the whole image resized to 512×512 (the paper's B1 baseline) |
| E0 | the paper's two stages: YOLOv5l6, then SegFormer-B1 on 1.5×-dilated **ground-truth** box crops |
| E1 | E0, but the segmenter is trained on the detector's own **predicted** crops plus jittered GT crops |
| C | E0 fine-tuned 3000 more iterations on GT crops: a control with the same extra budget as J1–J3 |
| J1 | E0 fine-tuned on predicted ROIs with an extra loss on the stitched full-image mask; detector frozen |
| J2 | **joint**: detector and segmenter trained together. L = L_yolo + L_crop + L_stitch, and the stitched-mask loss back-propagates into the box regression through the differentiable paste |
| J3 | J2 without box gradients: the detector only gets L_yolo |

Segmenter training uses the paper's sample budget: 80k crops (10k iterations × batch 8), AdamW with learning rate 6e-5 and polynomial decay, h/v flips, initialised from the ImageNet MiT-B1 weights. Detector training runs YOLOv5l6 at 1280 px with batch 8 for up to 1000 epochs, starting from COCO `yolov5l6.pt` v6.2. Joint fine-tuning runs 3000 iterations of 2 images × 12 ROIs, with BatchNorm frozen in the detector, SGD at 1e-4 for the detector and AdamW at 2e-5 for the segmenter.

## Protocol 1: 5-fold CV over all 24 images (`Dataset/KFold`)

Each fold holds out 3 of its training images as an inner selection set, and every checkpoint choice is made on that set. The detector's `best.pt`, the segmenter checkpoint and the joint checkpoint are all chosen there. The outer fold is evaluated once. Each configuration was run with one seed, and each run took about 20–30 min on one MIG 1g.24gb slice.

| config | test F1 (mean ± sd over folds) | IoU | area-fraction abs. error |
|---|---|---|---|
| B0 single-stage | 78.70 ± 7.70 | 67.05 ± 9.00 | 2.33 pp |
| E0 paper two-stage | 83.54 ± 2.98 | 72.44 ± 4.18 | 1.62 pp |
| E1 predicted crops | 84.37 ± 2.59 | 73.45 ± 3.75 | 1.53 pp |
| C control | 84.68 ± 1.55 | 73.85 ± 2.35 | 1.60 pp |
| J1 pred ROIs + stitch loss | 84.00 ± 2.05 | 72.98 ± 3.06 | 1.70 pp |
| J2 joint + box gradients | 84.93 ± 1.80 | 74.26 ± 2.67 | 1.72 pp |
| J3 joint, no box gradients | 84.17 ± 1.56 | 73.21 ± 2.25 | 1.75 pp |

The paired per-image comparisons below use the Wilcoxon test over 24 images:

| comparison | ΔF1 | p |
|---|---|---|
| E0 vs B0 | +4.92 (median +0.82) | 0.26 |
| J2 vs C | +0.24 | 0.47 |
| J3 vs C | −0.48 | 0.29 |
| J2 vs J3 | +0.72 | 0.20 |

Detector quality on the test folds (`results/kfold/det_eval.json`):

| config | precision | recall | matched-box IoU |
|---|---|---|---|
| E0 / C / J1 (frozen detector) | 0.933 | 0.927 | 0.784 |
| J2 (box gradients) | 0.719 | 0.868 | 0.732 |
| J3 (no box gradients) | 0.935 | 0.940 | 0.785 |

## Protocol 2: the paper's original split (train 15 / val 4 / test 5)

`--fold -1` trains on `Dataset/train`, selects on `Dataset/val` and tests once on `Dataset/test`, which are the same images as the paper. The detector is the released `detection.pt`, which the paper code trained on this split. Each configuration was run with 3 seeds. The paper-code rows score the PNGs in `../Output/` with the same metric code (`aggregate_orig.py`).

| model | test F1 (mean ± sd over seeds) | IoU | area-fraction abs. error |
|---|---|---|---|
| paper code, DT-SegNet (released weights, `Output/DT-SegNet`) | 90.00 | 81.94 | 0.94 pp |
| paper code, single-stage SegFormer-B1 (`Output/B1`) | 86.96 | 77.05 | 1.82 pp |
| this code, B0 single-stage | 86.91 ± 0.34 | 76.95 ± 0.52 | 1.16 pp |
| this code, E0 paper two-stage | 89.20 ± 0.43 | 80.60 ± 0.69 | 1.19 pp |
| this code, E1 predicted crops | 88.93 ± 0.45 | 80.15 ± 0.77 | 1.30 pp |
| this code, C control | 88.99 ± 0.48 | 80.24 ± 0.79 | 1.29 pp |
| this code, J1 pred ROIs + stitch loss | 89.33 ± 0.16 | 80.84 ± 0.23 | 1.19 pp |
| this code, J2 joint + box gradients | 89.29 ± 0.56 | 80.71 ± 0.92 | 1.21 pp |
| this code, J3 joint, no box gradients | 89.47 ± 0.24 | 81.02 ± 0.40 | 1.09 pp |

- The single-stage baseline matches the paper code exactly.
- The two-stage model (E0) lands 0.8 F1 below the released model, and all three seeds (88.75–89.61) are below it. One candidate cause is that the paper code trained with batch 1 for 80k steps, while this code uses batch 8 for 10k steps: the same number of crops, but 8× fewer optimizer updates. Another is that PaddleSeg selected a checkpoint every 200 iterations, on validation crops. A third is that the release is the best of several runs. None of these has been tested.
- The joint variants are 0.3–0.5 F1 above the control, which is about one seed standard deviation.


## Findings

- Under both protocols, none of the end-to-end variants beats the control with the same budget by more than the noise: 5-fold J2 − C = +0.24 F1 (p = 0.47), original split +0.3 to +0.5 F1 with a seed sd of about 0.4. On the 5-fold split, most of the gap between C and E0 comes from training longer.
- The box gradients change the detector's role. It becomes a loose proposer with about 5× more false positives, and the segmenter cleans up the result. The final mask quality stays the same.
- The release model shows the same picture. With ground-truth boxes, F1 improves by only +0.5. With a perfect segmentation inside the predicted boxes it reaches 99.8 (`analysis/decompose.py`). The segmenter therefore dominates the error, so improving the boxes cannot do much.

## Reproducing the tables

```bash
uv run python aggregate.py results/kfold          # 5-fold table, paired tests (needs only the result.json files)
uv run python aggregate_orig.py results/orig      # original split + the paper code's Output/ scored the same way
uv run python analysis/decompose.py .. out work/segmentation.pdparams cpu   # error decomposition of the release model (after infer.py --out out)
```

Re-running the training itself is described in [training.md](training.md#slurm-as-used-for-the-experiments). Each 5-fold run used one MIG 1g.24gb slice. Per fold, that was about 30 min for the detector, 22 min for each segmenter mode and 20–29 min for each joint variant. All 40 5-fold jobs finished in about 2 h of wall time.
