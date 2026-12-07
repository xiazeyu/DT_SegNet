# Examples

Run them from `e2e/` after `uv sync`. The Python examples download the released checkpoint on first use (about 210 MB, cached by `torch.hub`). Each one also takes `--ckpt` for a checkpoint of your own.

| script | what it does |
|---|---|
| `quickstart.py [image]` | segments one image, prints the particle count and area fraction, saves `<name>_overlay.png` |
| `measure_folder.py <images or folders> --out DIR [--px-size nm/px]` | writes `images.csv` (area fraction, count and size statistics per image), `particles.csv` (one row per particle) and the masks |
| `evaluate_test_set.py [--ckpt FILE]` | F1/IoU on the paper's 5 test images; the released checkpoint gives 89.91 / 81.84 |
| `train_original_split.sh` | downloads the starting weights, trains the segmenter and then the joint model on the paper's split on one GPU, and evaluates the result |
