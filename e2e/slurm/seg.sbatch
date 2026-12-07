#!/bin/bash
#SBATCH -J dts-seg
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=0-14
#SBATCH -o logs/seg_%a_%A.out
# Partition/GRES are for UVA Rivanna (one free MIG 1g.24gb slice is enough for every stage); adjust for your cluster.
# Usage: cd $ROOT && sbatch -A <allocation> $DTSEG_REPO/e2e/slurm/seg.sbatch
# task = fold*3 + mode index (gt, pred, full)
source $DTSEG_REPO/e2e/slurm/env.sh
t=${T:-$SLURM_ARRAY_TASK_ID}; k=$((t / 3)); modes=(gt pred full); mode=${modes[$((t % 3))]}
R=$ROOT/runs/fold$k
cd $E2E
$PY train_seg.py --fold $k --det $R/det/weights/best.pt --mode $mode --imagenet $IMAGENET \
  --out $R/seg_$mode --iters ${ITERS:-10000} --bs 8 --eval-every ${EVAL:-1000}
