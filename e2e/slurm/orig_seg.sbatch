#!/bin/bash
#SBATCH -J dts-oseg
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=0-8
#SBATCH -o logs/oseg_%a_%A.out
# Partition/GRES are for UVA Rivanna (one free MIG 1g.24gb slice is enough for every stage); adjust for your cluster.
# Usage: cd $ROOT && sbatch -A <allocation> $DTSEG_REPO/e2e/slurm/orig_seg.sbatch
# Paper's original split (train 15 / val 4 / test 5), released YOLOv5 detector, 3 seeds.
# task = seed*3 + mode index (gt, pred, full).
source $DTSEG_REPO/e2e/slurm/env.sh
t=${T:-$SLURM_ARRAY_TASK_ID}; s=$((t / 3)); modes=(gt pred full); mode=${modes[$((t % 3))]}
R=$ROOT/runs_orig/s$s
cd $E2E
$PY train_seg.py --fold -1 --det $ROOT/pretrained/detection.pt --mode $mode --imagenet $IMAGENET \
  --out $R/seg_$mode --iters ${ITERS:-10000} --bs 8 --eval-every ${EVAL:-1000} --seed $s
