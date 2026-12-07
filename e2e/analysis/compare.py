import sys, numpy as np
from pathlib import Path
from PIL import Image
ref, new, gt = map(Path, sys.argv[1:4])
def load(p):
    a = np.array(Image.open(p)); a = a[..., 0] if a.ndim == 3 else a
    return (a >= 1).astype(np.uint8)
def f1iou(g, p):
    tp=(g&p).sum(); fp=((1-g)&p).sum(); fn=(g&(1-p)).sum()
    return 2*tp/(2*tp+fp+fn), tp/(tp+fp+fn)
F=[];I=[];FR=[];IR=[]
for f in sorted(new.glob('*.png')):
    a, b, g = load(ref/f.name), load(f), load(gt/f.name)
    d = (a != b).sum()
    f1, iou = f1iou(g, b); f1r, iour = f1iou(g, a)
    F.append(f1); I.append(iou); FR.append(f1r); IR.append(iour)
    print(f'{f.name}: diff vs published = {d} px ({100*d/a.size:.4f}%)  F1 new={100*f1:.2f} pub={100*f1r:.2f}')
print(f'mean F1 new={100*np.mean(F):.2f} pub={100*np.mean(FR):.2f} | IoU new={100*np.mean(I):.2f} pub={100*np.mean(IR):.2f}')
