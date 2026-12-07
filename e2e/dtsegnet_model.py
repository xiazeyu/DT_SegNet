"""DT-SegNet as ONE torch.nn.Module: detector + segmenter + differentiable ROI
crop/paste, all tensor ops on one device, one checkpoint.

    model = DTSegNet.from_pretrained().to('cuda').eval()   # released checkpoint, cached
    model = DTSegNet.load('dtsegnet_e2e.pt').to('cuda').eval() # or a local file
    out = model(img)  # img: uint8/float (3,H,W) RGB 0..255 -> {'mask','boxes','rois','scores'}

The detector is the vendored YOLOv5 `Model` class (built from the yaml stored in
the checkpoint, loaded from a state_dict: no pickled classes). The ROI path uses
grid_sample so it is differentiable w.r.t. the image and the box coordinates,
which is what joint training needs.
"""
import logging
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from segformer_torch import segformer_b1

# vendored YOLOv5 code of this repository (the detector class is built from it)
DEFAULT_YOLO_ROOT = Path(__file__).resolve().parent.parent / '1_Detection_Model'
# released single-file checkpoint (GitHub release v2.0.0); the hash prefix guards the download
RELEASE_URL = 'https://github.com/xiazeyu/DT_SegNet/releases/download/v2.0.0/dtsegnet_e2e.pt'
RELEASE_SHA256 = 'ecfa6aedef317a21f65054c38ef7b9fdeda231ac9f60f5ef5f84bd95596e295d'


def import_yolo(yolo_root=None):
    p = str(Path(yolo_root or DEFAULT_YOLO_ROOT))
    if p not in sys.path:
        sys.path.insert(0, p)
    from models.yolo import Model
    from utils.general import non_max_suppression
    return Model, non_max_suppression


def roi_grid(boxes, size, H, W, clamp=True):
    """Sampling grid (N,size,size,2) for grid_sample(align_corners=False) that reproduces
    PIL.crop(box) (zero padded) + cv2.resize(INTER_LINEAR) of the original pipeline.
    boxes: (N,4) float x0,y0,x1,y1 in pixel-edge coordinates (may be fractional -> differentiable)."""
    x0, y0, x1, y1 = boxes.unbind(1)
    t = (torch.arange(size, device=boxes.device, dtype=boxes.dtype) + 0.5) / size  # (S,)
    # pixel-index coordinates of sample points inside the crop (cv2 half-pixel rule)
    xs = (x1 - x0)[:, None] * t[None] - 0.5
    ys = (y1 - y0)[:, None] * t[None] - 0.5
    if clamp:  # cv2 replicates the crop border
        xs = torch.minimum(xs.clamp(min=0), (x1 - x0)[:, None] - 1)
        ys = torch.minimum(ys.clamp(min=0), (y1 - y0)[:, None] - 1)
    gx = (x0[:, None] + xs + 0.5) / W * 2 - 1  # -> normalized, align_corners=False
    gy = (y0[:, None] + ys + 0.5) / H * 2 - 1
    N = boxes.shape[0]
    return torch.stack(torch.broadcast_tensors(gx[:, None, :].expand(N, size, size),
                                               gy[:, :, None].expand(N, size, size)), -1)


class DTSegNet(nn.Module):
    def __init__(self, det_yaml, yolo_root=None, conf=0.475, iou=0.45, imgsz=1280,
                 dilation=1.5, seg_size=512, max_det=1000):
        super().__init__()
        Model, self._nms = import_yolo(yolo_root)
        log = logging.getLogger('yolov5')  # YOLOv5 prints its layer table on every build
        level = log.level
        log.setLevel(logging.WARNING)
        try:
            self.detector = Model(det_yaml, ch=3, nc=det_yaml['nc'])
        finally:
            log.setLevel(level)
        self.segmenter = segformer_b1(num_classes=2)
        self.cfg = dict(conf=conf, iou=iou, imgsz=imgsz, dilation=dilation,
                        seg_size=seg_size, max_det=max_det)
        self.det_yaml = det_yaml

    # ---------- checkpoint ----------
    def save(self, path, det_half=False):
        """Plain dict of tensors + config (loads with weights_only=True). det_half stores the
        detector in fp16, which is lossless for weights that came from a YOLOv5 checkpoint
        (YOLOv5 itself saves fp16); load() casts back to the module's dtype."""
        det = self.detector.state_dict()
        if det_half:
            det = {k: v.half() if v.is_floating_point() else v for k, v in det.items()}
        torch.save({'det_yaml': self.det_yaml, 'cfg': self.cfg, 'detector': det,
                    'segmenter': self.segmenter.state_dict()}, path)

    @classmethod
    def load(cls, path, yolo_root=None, **over):
        """over: config overrides, e.g. conf=0.4."""
        ck = torch.load(path, map_location='cpu', weights_only=True)
        m = cls(ck['det_yaml'], yolo_root, **{**ck['cfg'], **over})
        m.detector.load_state_dict(ck['detector'])
        m.segmenter.load_state_dict(ck['segmenter'])
        return m

    @classmethod
    def from_pretrained(cls, url=RELEASE_URL, yolo_root=None, **over):
        """Download the released checkpoint once (into torch.hub's cache dir) and load it."""
        path = Path(torch.hub.get_dir()) / 'checkpoints' / 'dtsegnet' / url.split('/')[-2] / url.split('/')[-1]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            hp = RELEASE_SHA256[:12] if url == RELEASE_URL and RELEASE_SHA256 else None
            torch.hub.download_url_to_file(url, str(path), hash_prefix=hp)
        return cls.load(path, yolo_root, **over)

    @classmethod
    def from_yolo(cls, det_ckpt, yolo_root=None, **cfg):
        """Build from a YOLOv5 train.py checkpoint (segmenter left at random init)."""
        import_yolo(yolo_root)
        ck = torch.load(det_ckpt, map_location='cpu', weights_only=False)
        src = (ck.get('ema') or ck['model']).float()
        m = cls(src.yaml, yolo_root, **cfg)
        m.detector.load_state_dict(src.state_dict())
        return m

    def load_yolo_ckpt(self, path):
        """Detector weights from a YOLOv5 train.py checkpoint (best.pt/last.pt)."""
        ck = torch.load(path, map_location='cpu', weights_only=False)
        src = (ck.get('ema') or ck['model']).float()
        self.detector.load_state_dict(src.state_dict())
        return self

    def fuse_for_inference(self):
        log = logging.getLogger('yolov5')
        level = log.level
        log.setLevel(logging.WARNING)
        try:
            with torch.no_grad():  # keeps the fused weights leaf tensors
                self.detector.fuse()
        finally:
            log.setLevel(level)
        return self

    @property
    def stride(self):
        return max(int(self.detector.stride.max()), 32)

    # ---------- stage 1 ----------
    def letterbox(self, img, auto=True):
        """GPU port of YOLOv5 letterbox; img float (3,H,W) 0..255 RGB.
        auto=True: minimal stride-multiple padding (inference); False: square (batched training)."""
        _, h, w = img.shape
        s = self.cfg['imgsz']
        r = min(s / h, s / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = s - nw, s - nh
        if auto:
            dw, dh = dw % self.stride, dh % self.stride
        dw, dh = dw / 2, dh / 2
        x = img[None]
        if (nw, nh) != (w, h):
            x = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
            x = x.round().clamp(0, 255)  # cv2 returns uint8
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        x = F.pad(x, (left, right, top, bottom), value=114.0)
        return x / 255.0, r, (left, top)

    def detect(self, img):
        x, r, (pl, pt) = self.letterbox(img)
        was = self.detector.training
        self.detector.eval()  # Detect() only decodes boxes in eval mode
        with torch.no_grad():
            pred = self.detector(x)[0]
        self.detector.train(was)
        det = self._nms(pred, self.cfg['conf'], self.cfg['iou'], None, False,
                        max_det=self.cfg['max_det'])[0]
        b = det[:, :4].clone()
        b[:, [0, 2]] = ((b[:, [0, 2]] - pl) / r).clamp(0, img.shape[2])
        b[:, [1, 3]] = ((b[:, [1, 3]] - pt) / r).clamp(0, img.shape[1])
        return b.round(), det[:, 4]

    def dilate(self, b, H, W, integer=True):
        """1.5x box dilation as in the notebooks (normalised centre/size, int() truncation)."""
        d = self.cfg['dilation']
        dev, b = b.device, b.detach().cpu().double() if integer else b  # float64 like the numpy original
        xc, yc = (b[:, 0] + b[:, 2]) / 2 / W, (b[:, 1] + b[:, 3]) / 2 / H
        bw, bh = (b[:, 2] - b[:, 0]) / W, (b[:, 3] - b[:, 1]) / H
        out = torch.stack([(xc - d * bw / 2) * W, (yc - d * bh / 2) * H,
                           (xc + d * bw / 2) * W, (yc + d * bh / 2) * H], 1)
        return out.trunc().float().to(dev) if integer else out

    # ---------- stage 2 ----------
    @staticmethod
    def to_gray(img):
        return (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]).round()  # PIL 'L'

    def crop_rois(self, gray, rois):
        """gray (H,W) 0..255 -> normalised (N,3,S,S) SegFormer input."""
        H, W = gray.shape
        S = self.cfg['seg_size']
        g = roi_grid(rois.to(gray.dtype), S, H, W)
        crops = F.grid_sample(gray[None, None].expand(len(rois), 1, H, W), g,
                              mode='bilinear', padding_mode='zeros', align_corners=False)
        return ((crops / 255.0 - 0.5) / 0.5).expand(-1, 3, -1, -1)

    def paste(self, logits, rois, H, W):
        """Resize each ROI's logits back to its box, argmax, OR into the full-size mask."""
        mask = torch.zeros(H, W, dtype=torch.bool, device=logits.device)
        for lg, (x0, y0, x1, y1) in zip(logits, rois.long().tolist()):
            m = F.interpolate(lg[None], size=(y1 - y0, x1 - x0), mode='bilinear',
                              align_corners=False)[0].argmax(0).bool()
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx1 > cx0 and cy1 > cy0:
                mask[cy0:cy1, cx0:cx1] |= m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        return mask

    @torch.no_grad()
    def segment(self, img, rois, seg_bs=None):
        """Stage 2 only: given ROIs (N,4) on img (3,H,W) -> bool mask (H,W)."""
        _, H, W = img.shape
        if seg_bs is None:  # CPU is memory-bound above ~8 crops of 512^2
            seg_bs = 8 if img.device.type == 'cpu' else 32
        rois = rois[(rois[:, 2] > rois[:, 0]) & (rois[:, 3] > rois[:, 1])]  # drop degenerate boxes
        if not len(rois):
            return torch.zeros(H, W, dtype=torch.bool, device=img.device)
        gray = self.to_gray(img.float())
        logits = torch.cat([self.segmenter(self.crop_rois(gray, rois[i:i + seg_bs])).float()
                            for i in range(0, len(rois), seg_bs)])
        return self.paste(logits, rois, H, W)

    @torch.no_grad()
    def forward(self, img, seg_bs=None):
        img = img.float()
        _, H, W = img.shape
        boxes, scores = self.detect(img)
        rois = self.dilate(boxes, H, W)
        return {'mask': self.segment(img, rois, seg_bs), 'boxes': boxes, 'rois': rois,
                'scores': scores}

    # ---------- training helpers (differentiable) ----------
    def decode_raw(self, raw):
        """Train-mode Detect outputs [(B,na,ny,nx,no)] -> (B, N, no) with xywh in letterbox px,
        exactly the inference-time decoding but keeping the autograd graph."""
        det = self.detector.model[-1]
        out = []
        for i, p in enumerate(raw):
            B, na, ny, nx, no = p.shape
            grid, agrid = det._make_grid(nx, ny, i)
            y = p.float().sigmoid()
            xy = (y[..., 0:2] * 2 + grid) * det.stride[i]
            wh = (y[..., 2:4] * 2) ** 2 * agrid
            out.append(torch.cat([xy, wh, y[..., 4:]], -1).view(B, -1, no))
        return torch.cat(out, 1)

    @staticmethod
    def soft_paste(probs, rois, H, W):
        """Differentiable inverse of crop_rois: fg probabilities (N,S,S) of each ROI pasted on
        the bounding window of all ROIs, combined with a soft OR (1 - prod(1-p)).
        Returns (P, cover, (wx0, wy0)) on the window; gradients reach probs and rois."""
        r = rois.detach()
        wx0 = int(max(math.floor(r[:, 0].min().item()), 0))
        wy0 = int(max(math.floor(r[:, 1].min().item()), 0))
        wx1 = int(min(math.ceil(r[:, 2].max().item()), W))
        wy1 = int(min(math.ceil(r[:, 3].max().item()), H))
        ys = torch.arange(wy0, wy1, device=probs.device, dtype=probs.dtype) + 0.5
        xs = torch.arange(wx0, wx1, device=probs.device, dtype=probs.dtype) + 0.5
        x0, y0, x1, y1 = [v[:, None] for v in rois.unbind(1)]
        gx = (xs[None] - x0) / (x1 - x0) * 2 - 1  # (N, w)
        gy = (ys[None] - y0) / (y1 - y0) * 2 - 1  # (N, h)
        N = len(rois)
        grid = torch.stack(torch.broadcast_tensors(gx[:, None, :].expand(N, len(ys), len(xs)),
                                                   gy[:, :, None].expand(N, len(ys), len(xs))), -1)
        p = F.grid_sample(probs[:, None], grid, mode='bilinear', padding_mode='zeros',
                          align_corners=False)[:, 0]
        inside = ((grid.detach().abs() <= 1).all(-1)).float()
        P = 1 - torch.prod(1 - p * inside, 0)
        return P, inside.amax(0) > 0, (wx0, wy0)
