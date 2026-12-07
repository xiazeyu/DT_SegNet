#!/bin/bash
#SBATCH -J dts-det
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH --array=0-4
#SBATCH -o logs/det_%a_%A.out
# Partition/GRES are for UVA Rivanna (one free MIG 1g.24gb slice is enough for every stage); adjust for your cluster.
# Usage: cd $ROOT && sbatch -A <allocation> $DTSEG_REPO/e2e/slurm/det.sbatch
source $DTSEG_REPO/e2e/slurm/env.sh
k=${K:-$SLURM_ARRAY_TASK_ID}
EPOCHS=${EPOCHS:-1000}
R=$ROOT/runs/fold$k
cd $E2E && $PY make_det_data.py $k $R
cd $DTSEG_REPO/1_Detection_Model
# YOLOv5's AMP self-test runs on data/images/bus.jpg. If the test fails, YOLOv5 silently trains in
# FP32 and batch 8 at 1280 px no longer fits in 24 GB, so refuse to start without the image.
test -f data/images/bus.jpg
$PY train.py --img 1280 --batch-size 8 --epochs $EPOCHS --patience 300 --data $R/det_data.yaml \
  --weights $ROOT/pretrained/yolov5l6.pt --cache ram --workers 4 --seed 0 \
  --project $R --name det --exist-ok
test -f $R/det/weights/best.pt   # YOLOv5 can exit 0 after a crash; fail the task so dependent jobs do not start
