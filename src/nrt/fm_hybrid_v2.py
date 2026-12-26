"""Copernicus-FM fused into a full UNet++ (Phase 4).

The baseline encoder/decoder is nrt.models.UNetPlusPlus unchanged. FM features
from blocks 2,5,8,11 (1-based layers 3,6,9,12) at patch 4 (or 2) are reduced,
upsampled to each encoder level and fused by concatenation + 1x1 conv before
the nested UNet++ decoder. `use_fm=False` feeds zeros instead (control).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .fm import CopernicusFeatureExtractor
from .models import UNetPlusPlus


class FMHybridV2(nn.Module):
    def __init__(self, in_ch=6, out_ch=1, fm_kernel=4, fm_layers=(2, 5, 8, 11),
                 use_fm=True, freeze=True, input_upsample=2):
        super().__init__()
        self.fm_kernel = fm_kernel
        self.use_fm = use_fm
        self.base = UNetPlusPlus(in_ch, out_ch, input_upsample=input_upsample,
                                 deep_supervision=False, norm="bn")
        self.encoder = CopernicusFeatureExtractor(
            kernel_size=fm_kernel, intermediate_indices=fm_layers, freeze=freeze)
        chs = [64, 128, 256, 512]
        self.fm_reduce = nn.Sequential(
            nn.Conv2d(768 * len(fm_layers), 128, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.fuse = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch + 128, ch, 1, bias=False),
                          nn.BatchNorm2d(ch), nn.ReLU(inplace=True)) for ch in chs])

    def unfreeze_last_blocks(self, n=2):
        for blk in list(self.encoder.model.blocks)[-n:]:
            for p in blk.parameters():
                p.requires_grad_(True)

    def fm_parameters(self):
        return [p for p in self.encoder.model.parameters() if p.requires_grad]

    def forward(self, x):
        if self.base.input_upsample > 1:
            x = F.interpolate(x, scale_factor=self.base.input_upsample,
                              mode="bilinear", align_corners=False)
        feats = self.base.encoder(x)  # stem + 4 stages
        B, _, H, W = feats[2].shape
        if self.use_fm:
            grads = torch.is_grad_enabled() and any(
                p.requires_grad for p in self.encoder.model.parameters())
            if grads and self.training:
                fm_feats = checkpoint(self.encoder, x, use_reentrant=False)
            else:
                fm_feats = self.encoder(x)
            fm = self.fm_reduce(torch.cat(fm_feats, dim=1))
        else:
            h = H // max(1, self.fm_kernel // 2)
            fm = torch.zeros(B, 128, h, W, device=x.device, dtype=x.dtype)
        fused = []
        for i, feat in enumerate(feats[1:]):
            fmi = F.interpolate(fm, size=feat.shape[-2:], mode="bilinear",
                                align_corners=False)
            fused.append(self.fuse[i](torch.cat([feat, fmi], dim=1)))
        X = {(i, 0): fused[i] for i in range(4)}
        L = 4
        for j in range(1, L):
            for i in range(L - j):
                key = f"{i}_{j}"
                ups = self.base.up[key](X[(i + 1, j - 1)])
                skips = [X[(i, k)] for k in range(j)]
                if ups.shape[-2:] != skips[0].shape[-2:]:
                    ups = F.interpolate(ups, size=skips[0].shape[-2:],
                                        mode="bilinear", align_corners=False)
                X[(i, j)] = self.base.node[key](torch.cat(skips + [ups], dim=1))
        out = self.base.heads[L - 2](X[(0, L - 1)])
        if self.base.input_upsample > 1:
            out = F.interpolate(out, scale_factor=1 / self.base.input_upsample,
                                mode="bilinear", align_corners=False)
        return out
