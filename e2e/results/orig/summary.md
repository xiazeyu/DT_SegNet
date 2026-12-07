test images [1, 5, 9, 14, 20]

| model | seeds | F1 (mean ± sd over seeds) | IoU | area-frac abs err | per-image F1 (seed mean) |
|---|---|---|---|---|---|
| paper code: DT-SegNet (Output/DT-SegNet = released weights) | – | 90.00 | 81.94 | 0.94 pp | 87.9 92.6 87.5 87.4 94.5 |
| paper code: single-stage SegFormer-B1 (Output/B1) | – | 86.96 | 77.05 | 1.82 pp | 82.7 88.7 85.2 86.7 91.5 |
| paper code: single-stage SegFormer-B0 (Output/B0) | – | 87.67 | 78.25 | 0.99 pp | 83.0 91.8 87.3 83.9 92.2 |
| B0  single-stage SegFormer-B1 (full image) | 3 | 86.91 ± 0.34 | 76.95 ± 0.52 | 1.16 pp | 83.1 85.7 89.9 85.6 90.3 |
| E0  two-stage, seg on GT-box crops (paper protocol) | 3 | 89.20 ± 0.43 | 80.60 ± 0.69 | 1.19 pp | 87.0 89.0 89.3 87.2 93.6 |
| E1  two-stage, seg on predicted+jittered crops | 3 | 88.93 ± 0.45 | 80.15 ± 0.77 | 1.30 pp | 87.3 89.2 88.7 86.8 92.7 |
| C   E0 + same extra budget, GT crops (control) | 3 | 88.99 ± 0.48 | 80.24 ± 0.79 | 1.29 pp | 86.6 88.8 89.3 87.4 92.9 |
| J1  E0 + pred ROIs + stitched loss, det frozen | 3 | 89.33 ± 0.16 | 80.84 ± 0.23 | 1.19 pp | 85.7 89.7 90.1 87.4 93.7 |
| J2  joint: det trained + box gradients | 3 | 89.29 ± 0.56 | 80.71 ± 0.92 | 1.21 pp | 86.8 88.7 90.6 87.9 92.5 |
| J3  joint: det trained, no box gradients | 3 | 89.47 ± 0.24 | 81.02 ± 0.40 | 1.09 pp | 86.8 89.4 90.4 87.7 93.0 |

per-seed test F1:
seg_full    s0 87.26 s1 86.59 s2 86.87
seg_gt      s0 89.25 s1 89.61 s2 88.75
seg_pred    s0 88.59 s1 89.43 s2 88.76
j_ctrl      s0 89.54 s1 88.72 s2 88.72
j_predstit  s0 89.48 s1 89.16 s2 89.35
j_joint     s0 89.35 s1 89.81 s2 88.69
j_joint_ng  s0 89.74 s1 89.28 s2 89.39

per-image comparisons (seed-averaged):
E0 new training code vs paper DT-SegNet      ΔF1 -0.79  better on 1/5 images
J2 joint vs paper DT-SegNet                  ΔF1 -0.71  better on 2/5 images
B0 new single-stage vs paper single-stage B1 ΔF1 -0.05  better on 2/5 images
J2 joint vs C control                        ΔF1 +0.29  better on 3/5 images
J3 joint (no box grad) vs C control          ΔF1 +0.48  better on 5/5 images
