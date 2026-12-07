"""Write YOLOv5 data yaml + image lists for outer fold k (train minus inner split / inner split)."""
import sys
from pathlib import Path
from common import REPO, fold_split, img_path
k, out = int(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
sp = fold_split(k)
for name in ('train', 'inner'):
    (out / f'{name}.txt').write_text(''.join(f'{img_path(k, i).resolve()}\n' for i in sp[name]))
(out / 'det_data.yaml').write_text(
    f"train: {(out / 'train.txt').resolve()}\nval: {(out / 'inner.txt').resolve()}\n"
    "nc: 1\nnames: ['precipitate']\n")
print(k, sp)
