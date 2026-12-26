"""Copernicus-FM hybrid: multi-layer FM features + full-resolution CNN branch.

FM features from blocks 2,5,8,11 (1-based layers 3,6,9,12) at patch 4 are fused
with a light stride-1 CNN branch through a U-Net decoder with full-resolution
skips. The FM is frozen for the first phase, then the last two blocks can be
unfrozen at a 10x lower learning rate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .fm import CopernicusFeatureExtractor


def gn(ch):
    return nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, 1, 1, bias=False), gn(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, 1, 1, bias=False), gn(o), nn.ReLU(inplace=True))


class FMHybridUNet(nn.Module):
    def __init__(self, in_ch=6, out_ch=1, fm_kernel=4, decoder_ch=128,
                 fm_layers=(2, 5, 8, 11), cnn=(32, 64, 128), freeze=True):
        super().__init__()
        self.fm_kernel = fm_kernel
        self.encoder = CopernicusFeatureExtractor(
            kernel_size=fm_kernel, intermediate_indices=fm_layers, freeze=freeze)
        self.n_fm = len(fm_layers)
        self.fm_reduce = nn.Sequential(
            nn.Conv2d(768 * self.n_fm, decoder_ch, 1, bias=False),
            gn(decoder_ch), nn.ReLU(inplace=True))
        c0, c1, c2 = cnn
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c0, 3, 1, 1, bias=False), gn(c0), nn.ReLU(inplace=True))
        self.down1 = nn.Sequential(
            nn.Conv2d(c0, c1, 3, 2, 1, bias=False), gn(c1), nn.ReLU(inplace=True))
        self.down2 = nn.Sequential(
            nn.Conv2d(c1, c2, 3, 2, 1, bias=False), gn(c2), nn.ReLU(inplace=True))
        self.fuse = conv_block(decoder_ch + c2, decoder_ch)
        self.up1 = nn.ConvTranspose2d(decoder_ch, c1, 2, 2)
        self.dec1 = conv_block(c1 + c1, c1)
        self.up2 = nn.ConvTranspose2d(c1, c0, 2, 2)
        self.dec2 = conv_block(c0 + c0, c0)
        self.head = nn.Conv2d(c0, out_ch, 1)

    def fm_params(self):
        return [p for p in self.encoder.model.parameters() if p.requires_grad]

    def unfreeze_last_blocks(self, n=2):
        for blk in list(self.encoder.model.blocks)[-n:]:
            for p in blk.parameters():
                p.requires_grad_(True)

    def forward(self, x):
        s0 = self.stem(x)                 # full resolution
        s1 = self.down1(s0)               # 1/2
        s2 = self.down2(s1)               # 1/4
        grads = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.encoder.model.parameters())
        if grads and self.training:
            feats = checkpoint(self.encoder, x, use_reentrant=False)
        else:
            feats = self.encoder(x)
        fm = self.fm_reduce(torch.cat(feats, dim=1))
        if fm.shape[-2:] != s2.shape[-2:]:
            fm = F.interpolate(fm, size=s2.shape[-2:], mode="bilinear",
                               align_corners=False)
        d = self.fuse(torch.cat([fm, s2], dim=1))
        d = self.dec1(torch.cat([self.up1(d), s1], dim=1))
        d = self.dec2(torch.cat([self.up2(d), s0], dim=1))
        return self.head(d)
