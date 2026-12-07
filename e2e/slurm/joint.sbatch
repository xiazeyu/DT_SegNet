#!/bin/bash
#SBATCH -J dts-joint
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --array=0-19
#SBATCH -o logs/joint_%a_%A.out
# Partition/GRES are for UVA Rivanna (one free MIG 1g.24gb slice is enough for every stage); adjust for your cluster.
# Usage: cd $ROOT && sbatch -A <allocation> $DTSEG_REPO/e2e/slurm/joint.sbatch
# task = fold*4 + variant index
source $DTSEG_REPO/e2e/slurm/env.sh
t=${T:-$SLURM_ARRAY_TASK_ID}; k=$((t / 4)); v=$((t % 4))
names=(ctrl predstit joint joint_ng)
flags=("--train-det 0 --boxes gt --stitch-w 0"
       "--train-det 0 --boxes pred --stitch-w 1"
       "--train-det 1 --boxes pred --stitch-w 1 --box-grad 1"
       "--train-det 1 --boxes pred --stitch-w 1 --box-grad 0")
R=$ROOT/runs/fold$k
cd $E2E
$PY train_joint.py --fold $k --init $R/seg_gt/dtsegnet_best.pt --out $R/j_${names[$v]} \
  --iters ${ITERS:-3000} --eval-every ${EVAL:-500} ${flags[$v]}
