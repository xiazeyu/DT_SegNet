#!/bin/bash
#SBATCH -J dts-ojoint
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --array=0-11
#SBATCH -o logs/ojoint_%a_%A.out
# Partition/GRES are for UVA Rivanna (one free MIG 1g.24gb slice is enough for every stage); adjust for your cluster.
# Usage: cd $ROOT && sbatch -A <allocation> $DTSEG_REPO/e2e/slurm/orig_joint.sbatch
# Paper's original split, 3 seeds; task = seed*4 + variant index. Run after orig_seg.sbatch (--dependency=afterok:<jobid>).
source $DTSEG_REPO/e2e/slurm/env.sh
t=${T:-$SLURM_ARRAY_TASK_ID}; s=$((t / 4)); v=$((t % 4))
names=(ctrl predstit joint joint_ng)
flags=("--train-det 0 --boxes gt --stitch-w 0"
       "--train-det 0 --boxes pred --stitch-w 1"
       "--train-det 1 --boxes pred --stitch-w 1 --box-grad 1"
       "--train-det 1 --boxes pred --stitch-w 1 --box-grad 0")
R=$ROOT/runs_orig/s$s
cd $E2E
$PY train_joint.py --fold -1 --init $R/seg_gt/dtsegnet_best.pt --out $R/j_${names[$v]} \
  --iters ${ITERS:-3000} --eval-every ${EVAL:-500} ${flags[$v]} --seed $s
