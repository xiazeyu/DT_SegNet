#!/usr/bin/env bash
# Train DT-SegNet's segmenter, then fine-tune the whole module end-to-end, on the paper's original
# split (train 15 / val 4 / test 5) on one GPU, without Slurm. Run from e2e/:
#
#     bash examples/train_original_split.sh            # WORK=work DEVICE=cuda by default
#
# About 25 min for each stage on one 24 GB GPU (a MIG 1g.24gb slice is enough). The detector is the
# released v1 YOLOv5 model, which the paper code trained on this split; to train detectors as well,
# see docs/training.md and slurm/det.sbatch.
set -euo pipefail
WORK=${WORK:-work}
DEVICE=${DEVICE:-cuda}
P=$WORK/pretrained
mkdir -p "$P"

# released v1 detector + ImageNet MiT-B1 backbone (PaddleSeg format, read by segformer_torch.py)
[ -f "$P/detection.pt" ] || curl -fL -o "$P/detection.pt" \
  https://github.com/xiazeyu/DT_SegNet/releases/download/v.1.1.2/detection.pt
if [ ! -f "$P/mit_b1.pdparams" ]; then
  curl -fL https://bj.bcebos.com/paddleseg/dygraph/backbone/mix_vision_transformer_b1.tar.gz | tar xz -C "$P"
  mv "$P/mix_vision_transformer_b1/model.pdparams" "$P/mit_b1.pdparams"
  rmdir "$P/mix_vision_transformer_b1" 2>/dev/null || true
fi

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1  # the YOLOv5 checkpoint contains pickled modules

# 1) segmenter on 1.5x-dilated ground-truth box crops (the paper's protocol); selection on the 4 val images
uv run python train_seg.py --fold -1 --det "$P/detection.pt" --mode gt --imagenet "$P/mit_b1.pdparams" \
  --out "$WORK/orig/seg_gt" --device "$DEVICE"

# 2) joint fine-tuning: detector + segmenter, with box gradients through the differentiable paste
uv run python train_joint.py --fold -1 --init "$WORK/orig/seg_gt/dtsegnet_best.pt" --out "$WORK/orig/j_joint" \
  --train-det 1 --boxes pred --stitch-w 1 --box-grad 1 --device "$DEVICE"

# 3) test once, then use it like the released checkpoint
uv run python examples/evaluate_test_set.py --ckpt "$WORK/orig/j_joint/dtsegnet_best.pt" --device "$DEVICE"
