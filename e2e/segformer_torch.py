"""Minimal PyTorch SegFormer (MiT-B0/B1 + all-MLP head), layer-for-layer
compatible with the PaddleSeg 2.7 implementation vendored in DT_SegNet so the
released segmentation.pdparams loads without retraining."""
import math
import pickle
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        # .contiguous(): transpose+reshape yields a channels-last-strided view, which sends
        # depthwise conv to PyTorch's per-group slow path on CPU builds without oneDNN (macOS arm64)
        x = x.transpose(1, 2).reshape(B, C, H, W).contiguous()
        return self.dwconv(x).flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, H, W):
        return self.fc2(self.act(self.dwconv(self.fc1(x), H, W)))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, sr_ratio)
            self.norm = nn.LayerNorm(dim)  # PaddleSeg: default eps 1e-5 here

    def forward(self, x, H, W):
        B, N, C = x.shape
        h = self.num_heads
        q = self.q(x).reshape(B, N, h, C // h).permute(0, 2, 1, 3)
        if self.sr_ratio > 1:
            x_ = x.transpose(1, 2).reshape(B, C, H, W).contiguous()
            x_ = self.sr(x_).reshape(B, C, -1).transpose(1, 2)
            x_ = self.norm(x_)
        else:
            x_ = x
        kv = self.kv(x_).reshape(B, -1, 2, h, C // h).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        x = (attn.softmax(-1) @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, sr_ratio, norm_layer):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, sr_ratio)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, dim * mlp_ratio)

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        return x + self.mlp(self.norm2(x), H, W)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch, stride, cin, dim):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, patch, stride, patch // 2)
        self.norm = nn.LayerNorm(dim)  # default eps 1e-5

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class MiT(nn.Module):
    def __init__(self, dims=(64, 128, 320, 512), heads=(1, 2, 5, 8),
                 depths=(2, 2, 2, 2), srs=(8, 4, 2, 1), mlp_ratio=4, in_chans=3):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        cins = (in_chans,) + tuple(dims[:-1])
        for i in range(4):
            p, s = (7, 4) if i == 0 else (3, 2)
            setattr(self, f'patch_embed{i+1}', OverlapPatchEmbed(p, s, cins[i], dims[i]))
            setattr(self, f'block{i+1}', nn.ModuleList(
                Block(dims[i], heads[i], mlp_ratio, srs[i], norm_layer) for _ in range(depths[i])))
            setattr(self, f'norm{i+1}', norm_layer(dims[i]))

    def forward(self, x):
        outs = []
        for i in range(1, 5):
            x, H, W = getattr(self, f'patch_embed{i}')(x)
            for blk in getattr(self, f'block{i}'):
                x = blk(x, H, W)
            x = getattr(self, f'norm{i}')(x)
            x = x.reshape(x.shape[0], H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class LinearEmbed(nn.Module):
    def __init__(self, cin, dim):
        super().__init__()
        self.proj = nn.Linear(cin, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        return self.proj(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, -1, H, W)


class ConvBNReLU(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self._conv = nn.Conv2d(cin, cout, 1, bias=False)
        self._batch_norm = nn.BatchNorm2d(cout, eps=1e-5)

    def forward(self, x):
        return F.relu(self._batch_norm(self._conv(x)))


class SegFormer(nn.Module):
    def __init__(self, num_classes=2, embed_dim=256, **mit_kw):
        super().__init__()
        self.backbone = MiT(**mit_kw)
        dims = mit_kw.get('dims', (64, 128, 320, 512))
        for i, d in enumerate(dims, 1):
            setattr(self, f'linear_c{i}', LinearEmbed(d, embed_dim))
        self.linear_fuse = ConvBNReLU(embed_dim * 4, embed_dim)
        self.dropout = nn.Dropout2d(0.1)
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, 1)

    def decode(self, feats):
        c1 = feats[0]
        size = c1.shape[2:]
        ups = []
        for i in (4, 3, 2, 1):
            y = getattr(self, f'linear_c{i}')(feats[i - 1])
            if i != 1:
                y = F.interpolate(y, size=size, mode='bilinear', align_corners=False)
            ups.append(y)
        return self.linear_pred(self.dropout(self.linear_fuse(torch.cat(ups, 1))))

    def forward(self, x):
        logit = self.decode(self.backbone(x))
        return F.interpolate(logit, size=x.shape[2:], mode='bilinear', align_corners=False)


def segformer_b1(num_classes=2):
    return SegFormer(num_classes, 256, dims=(64, 128, 320, 512), heads=(1, 2, 5, 8),
                     depths=(2, 2, 2, 2), srs=(8, 4, 2, 1))


def load_paddle_state(path):
    """Read a PaddleSeg .pdparams (pickle of numpy arrays) into a torch state_dict."""
    with open(path, 'rb') as f:
        raw = pickle.load(f)
    sd = {}
    for k, v in raw.items():
        if not isinstance(v, np.ndarray):
            continue
        t = torch.from_numpy(np.ascontiguousarray(v)).float()
        k = k.replace('._mean', '.running_mean').replace('._variance', '.running_var')
        if t.ndim == 2:  # paddle Linear stores [in, out]
            t = t.t().contiguous()
        sd[k] = t
    return sd


def build_from_pdparams(path):
    m = segformer_b1()
    missing, unexpected = m.load_state_dict(load_paddle_state(path), strict=False)
    missing = [k for k in missing if not k.endswith('num_batches_tracked')]
    assert not missing and not unexpected, (missing, unexpected)
    return m.eval()


def load_imagenet_backbone(model, pdparams):
    """ImageNet MiT weights (PaddleSeg backbone .pdparams, same file the paper used)."""
    sd = {('backbone.' + k): v for k, v in load_paddle_state(pdparams).items() if not k.startswith('head.')}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all(not k.startswith('backbone.') for k in missing), missing
    return model
