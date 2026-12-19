"""Synthetic thin-road tiles for pipeline smoke tests.

Generates terrain-like 6-band images with 1-2 px roads drawn on top, so
the full train/eval loop can be exercised (and thin-road detection can be
probed in a controlled setting) without waiting for Sentinel-2 downloads.
The real-data path uses the same tensor layout.
"""
import numpy as np
from PIL import Image, ImageDraw

N_BANDS = 6


def _smooth_noise(rng, size, cells):
    low = rng.random((cells, cells)).astype(np.float32)
    img = Image.fromarray((low * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def _random_polyline(rng, size, n_pts=6, margin=8):
    """Random walk with directional persistence, like a winding road."""
    x, y = rng.uniform(margin, size - margin, 2)
    ang = rng.uniform(0, 2 * np.pi)
    pts = [(x, y)]
    step = size / (n_pts * 1.5)
    for _ in range(n_pts):
        ang += rng.normal(0, 0.9)
        x += np.cos(ang) * step * rng.uniform(0.5, 1.2)
        y += np.sin(ang) * step * rng.uniform(0.5, 1.2)
        x = np.clip(x, margin, size - margin)
        y = np.clip(y, margin, size - margin)
        pts.append((x, y))
    return pts


def make_tile(idx, size=256, seed=0):
    rng = np.random.default_rng(seed + idx)
    # terrain base: vegetation-ish green/brown mix
    base = _smooth_noise(rng, size, 6)
    detail = _smooth_noise(rng, size, 32)
    shade = 0.4 + 0.5 * base + 0.15 * detail
    img = np.stack([
        shade * rng.uniform(0.5, 0.8),          # B
        shade * rng.uniform(0.6, 0.9),          # G
        shade * rng.uniform(0.4, 0.7),          # R
        0.3 + 0.6 * base,                        # NIR (vegetation bright)
        0.2 + 0.5 * detail,                      # SWIR1
        0.2 + 0.4 * base,                        # SWIR2
    ]).astype(np.float32)
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)

    # roads: 1-2 px wide, slightly brighter than surroundings
    mask_img = Image.new("L", (size, size), 0)
    road_img = Image.new("L", (size, size), 0)
    draw_m = ImageDraw.Draw(mask_img)
    draw_r = ImageDraw.Draw(road_img)
    n_roads = rng.integers(2, 7)
    for _ in range(n_roads):
        pts = _random_polyline(rng, size)
        w = int(rng.integers(1, 3))          # 1 or 2 px
        draw_m.line(pts, fill=1, width=w, joint="curve")
        draw_r.line(pts, fill=int(rng.uniform(140, 220)), width=w, joint="curve")
    mask = np.asarray(mask_img, dtype=np.float32)
    road = np.asarray(road_img, dtype=np.float32) / 255.0

    # blend road brightness into the image, all bands a bit
    for c in range(N_BANDS):
        img[c] = img[c] * (1 - road) + (road * np.clip(img[c] + 0.15, 0, 1))

    # occasional cloud blob (occlusion), like a bad composite
    if rng.random() < 0.2:
        cloud = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(cloud)
        cx, cy = rng.uniform(0, size, 2)
        d.ellipse([cx - 60, cy - 40, cx + 60, cy + 40], fill=140)
        cl = np.asarray(cloud, dtype=np.float32)[None] / 255.0
        img = img * (1 - cl) + cl * 0.9

    img = np.clip(img, 0, 1)
    return img.astype(np.float32), (mask[None] > 0.5).astype(np.float32)
