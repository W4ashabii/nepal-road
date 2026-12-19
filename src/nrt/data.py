"""Torch datasets: synthetic smoke-test tiles and real Sentinel-2 tiles."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .synthetic import make_tile

MEAN = (0.3, 0.3, 0.3, 0.35, 0.3, 0.3)
STD = (0.2, 0.2, 0.2, 0.2, 0.2, 0.2)


class SyntheticRoadTiles(Dataset):
    def __init__(self, n, size=256, seed=0):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img, mask = make_tile(i, self.size, self.seed)
        return torch.from_numpy(img), torch.from_numpy(mask)


class SentinelRoadTiles(Dataset):
    """Tiles prepared by scripts/prepare_tiles.py.

    Each tile directory holds:
      image.npy  (6, 256, 256) float32, dry-season S2 composite
      mask.npy   (1, 256, 256) float32, OSM roads rasterized at 10 m
      meta.json  bounds, district, category
    """

    def __init__(self, root, normalize=True):
        self.dirs = sorted(p for p in Path(root).rglob("mask.npy"))
        self.normalize = normalize

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        d = self.dirs[i].parent
        mask = np.load(d / "mask.npy").astype(np.float32)
        img_path = d / "image.npy"
        if not img_path.exists():
            raise FileNotFoundError(
                f"{img_path} missing: Sentinel-2 imagery must be exported "
                f"first (see scripts/prepare_tiles.py and README)")
        img = np.load(img_path).astype(np.float32)
        if self.normalize:
            m = np.array(MEAN, dtype=np.float32)[:, None, None]
            s = np.array(STD, dtype=np.float32)[:, None, None]
            img = (img - m) / s
        return torch.from_numpy(img), torch.from_numpy(mask)

    def meta(self, i):
        return json.loads((self.dirs[i].parent / "meta.json").read_text())
