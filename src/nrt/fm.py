"""Copernicus-FM backbone (frozen encoder for road segmentation).

The model code is vendored under third_party/Copernicus-FM (Apache-2.0,
from github.com/zhu-xlab/Copernicus-FM) and the ViT-base weights live in
third_party/weights/. Sentinel-2 bands are passed as spectral input with
their wavelengths/bandwidths, plus lon/lat/time/patch-area metadata.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
FM_CODE = ROOT / "third_party" / "Copernicus-FM"
FM_WEIGHTS = ROOT / "third_party" / "weights" / "CopernicusFM_ViT_base_varlang_e100.pth"

if str(FM_CODE) not in sys.path:
    sys.path.insert(0, str(FM_CODE))
if str(FM_CODE / "src") not in sys.path:  # their code does `from util...`
    sys.path.insert(0, str(FM_CODE / "src"))

# Sentinel-2 band centres (nm) and widths for B2,B3,B4,B8,B11,B12
S2_WAVES = [490.0, 560.0, 665.0, 842.0, 1610.0, 2190.0]
S2_BANDWIDTHS = [65.0, 35.0, 30.0, 115.0, 90.0, 180.0]


class CopernicusFeatureExtractor(nn.Module):
    """Frozen Copernicus-FM ViT-base returning token-grid feature maps."""

    def __init__(self, kernel_size=4, weights=FM_WEIGHTS,
                 waves=S2_WAVES, bandwidths=S2_BANDWIDTHS,
                 intermediate_indices=(6, 9, 11), meta=None,
                 freeze=True):
        super().__init__()
        from src.model_vit import vit_base_patch16  # vendored code

        self.kernel_size = kernel_size
        self.waves = waves
        self.bandwidths = bandwidths
        # meta: [lon, lat, days_since_1970, patch_area_km2]; NaN = unknown
        self.register_buffer("meta", torch.tensor(
            meta if meta is not None else [float("nan")] * 4, dtype=torch.float32))

        model = vit_base_patch16(num_classes=10, global_pool=False,
                                return_intermediate=True,
                                intermediate_indices=list(intermediate_indices))
        sd = torch.load(weights, map_location="cpu")
        sd = sd.get("model", sd)
        msg = model.load_state_dict(sd, strict=False)
        if msg.missing_keys:
            print("FM missing keys:", len(msg.missing_keys))
        self.model = model
        self.embed_dim = 768
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.model.eval()

    def train(self, mode=True):
        # keep the frozen encoder in eval mode even when the outer model trains
        super().train(mode)
        self.model.eval()
        return self

    def forward(self, x):
        """x: (B, C, H, W) reflectance -> list of (B, 768, h, w) feature maps."""
        B = x.shape[0]
        meta = self.meta[None].expand(B, -1).to(x.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and any(
                p.requires_grad for p in self.model.parameters())):
            _, feats = self.model(x, meta, self.waves, self.bandwidths, None,
                                  "spectral", self.kernel_size)
        return feats
