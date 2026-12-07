| config | folds | F1 (mean±sd over folds) | IoU | area-frac abs err | ΔF1 vs E0 (per image, n) | images better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| B0  single-stage SegFormer-B1 (full image) | 5 | 78.70 ± 7.70 | 67.05 ± 9.00 | 2.33 pp | -4.92 (n=24) | 11/24 | 0.264 |
| E0  two-stage, seg on GT-box crops (paper) | 5 | 83.54 ± 2.98 | 72.44 ± 4.18 | 1.62 pp | – | – | – |
| E1  two-stage, seg on predicted+jittered crops | 5 | 84.37 ± 2.59 | 73.45 ± 3.75 | 1.53 pp | +0.90 (n=24) | 11/24 | 0.989 |
| C   E0 + same extra budget, GT crops (control) | 5 | 84.68 ± 1.55 | 73.85 ± 2.35 | 1.60 pp | +1.24 (n=24) | 13/24 | 0.317 |
| J1  E0 + pred ROIs + stitched loss, det frozen | 5 | 84.00 ± 2.05 | 72.98 ± 3.06 | 1.70 pp | +0.52 (n=24) | 16/24 | 0.317 |
| J2  joint: det trained + box gradients | 5 | 84.93 ± 1.80 | 74.26 ± 2.67 | 1.72 pp | +1.47 (n=24) | 16/24 | 0.252 |
| J3  joint: det trained, no box gradients | 5 | 84.17 ± 1.56 | 73.21 ± 2.25 | 1.75 pp | +0.75 (n=24) | 13/24 | 0.406 |

per-fold test F1:
seg_full     68.94  75.67  87.80  75.87  85.19 | minutes    22    22    22    22    22
seg_gt       81.69  84.56  80.84  82.35  88.27 | minutes    22    22    23    22    23
seg_pred     83.65  85.47  85.06  80.35  87.29 | minutes    22    22    23    22    23
j_ctrl       84.28  84.54  84.70  82.79  87.10 | minutes    20    20    20    20    20
j_predstit   84.02  83.72  82.98  81.93  87.38 | minutes    24    24    24    24    24
j_joint      84.50  84.32  85.26  82.84  87.76 | minutes    29    28    26    23    29
j_joint_ng   84.42  83.19  85.23  82.07  85.96 | minutes    29    29    29    29    29

paired per-image comparisons:
E0 (two-stage) vs B0 (single)      ΔF1 +4.92  median +0.82  better 13/24  p=0.264
E1 (pred crops) vs E0              ΔF1 +0.90  median -0.09  better 11/24  p=0.989
J1 (pred+stitch) vs C              ΔF1 -0.72  median +0.08  better 15/24  p=0.747
J2 (joint+box grad) vs C           ΔF1 +0.24  median +0.56  better 13/24  p=0.473
J3 (joint, no box grad) vs C       ΔF1 -0.48  median -0.19  better 11/24  p=0.290
J2 vs J3 (effect of box gradients) ΔF1 +0.72  median +0.49  better 15/24  p=0.197
