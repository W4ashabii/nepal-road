"""Compare an existing Bajhang chip with a fresh chips512 export of the same extent.

The existing chip grid is offset from the 10 m UTM grid by a few metres, so the
new raster is sampled bilinearly at the chip's pixel centres.

Usage:
    python scripts/compare_chip_consistency.py \
        --chip outputs/compare/raw/chips/bajhang/tile_r000_c005.tif \
        --new outputs/export_check/consistency/openEO.tif \
        --out outputs/export_check
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

BAND_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12"]


def read_geo(path):
    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        tags = {t.name: t.value for t in pg.tags.values()}
        a = pg.asarray().astype(np.float32)
    sx, sy = tags["ModelPixelScaleTag"][:2]
    x0, ytop = tags["ModelTiepointTag"][3], tags["ModelTiepointTag"][4]
    if a.ndim == 3 and a.shape[-1] <= 9 and a.shape[0] > 9:
        a = np.moveaxis(a, -1, 0)
    return a, x0, ytop, sx, sy


def bilinear(a, rows, cols):
    r0 = np.floor(rows).astype(int); c0 = np.floor(cols).astype(int)
    fr = rows - r0; fc = cols - c0
    H, W = a.shape
    r0 = np.clip(r0, 0, H - 1); r1 = np.clip(r0 + 1, 0, H - 1)
    c0 = np.clip(c0, 0, W - 1); c1 = np.clip(c0 + 1, 0, W - 1)
    return (a[r0, c0] * (1 - fr) * (1 - fc) + a[r0, c1] * (1 - fr) * fc +
            a[r1, c0] * fr * (1 - fc) + a[r1, c1] * fr * fc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default="outputs/export_check")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    old, ox0, oytop, _, _ = read_geo(args.chip)      # (9, 512, 512)
    new, nx0, nytop, _, _ = read_geo(args.new)       # (7, H, W) raw DN + count
    new[:6] = new[:6] / 10000.0                     # to chip scaling; count stays
    H, W = old.shape[1:]
    rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    E = ox0 + (cols + 0.5) * 10.0
    N = oytop - (rows + 0.5) * 10.0
    nr = (nytop - N) / 10.0 - 0.5
    nc = (E - nx0) / 10.0 - 0.5

    valid = np.isfinite(old[8]) & (old[8] == 255)
    if new.shape[0] > 6:
        cnt = bilinear(new[6], nr, nc)
        valid &= cnt >= 3
    valid &= (nr >= 0) & (nr < new.shape[1] - 1) & (nc >= 0) & (nc < new.shape[2] - 1)
    print(f"common valid pixels: {valid.mean()*100:.1f}% of the chip")

    print(f"{'band':5s} {'old mean':>9s} {'new mean':>9s} {'old std':>8s} {'new std':>8s} "
          f"{'slope':>7s} {'offset':>8s} {'r':>6s}")
    fits = []
    for b in range(6):
        o = old[b][valid]
        n = bilinear(new[b], nr, nc)[valid]
        a, c = np.polyfit(o, n, 1)
        r = np.corrcoef(o, n)[0, 1]
        fits.append((a, c, r))
        print(f"{BAND_NAMES[b]:5s} {o.mean():9.3f} {n.mean():9.3f} {o.std():8.3f} {n.std():8.3f} "
              f"{a:7.3f} {c:8.3f} {r:6.3f}")

    # diagnosis hints
    offs = np.array([f[1] for f in fits]); slopes = np.array([f[0] for f in fits])
    if np.allclose(slopes, 1.0, atol=0.1) and abs(offs.mean()) > 0.03:
        print(f"\n=> constant offset of about {offs.mean():+.3f} (per band "
              f"{np.round(offs, 3).tolist()}) with slope ~1: an additive "
              f"convention difference (e.g. the +1000 DN BOA baseline offset).")
    elif abs(slopes.mean() - 1) > 0.1:
        print(f"\n=> scale difference: slope ~{slopes.mean():.2f} (per band "
              f"{np.round(slopes, 2).tolist()}): a multiplicative convention difference.")
    else:
        print("\n=> slope ~1 and offset ~0: the difference is scene/season content, "
              "not a convention.")

    # side-by-side RGB, same percentile stretch, both sampled at chip centres
    def rgb_sampled(bands):
        return np.stack([bilinear(new[bands[0]], nr, nc),
                         bilinear(new[bands[1]], nr, nc),
                         bilinear(new[bands[2]], nr, nc)], -1)
    ro = np.stack([old[2], old[1], old[0]], -1)
    rn = rgb_sampled([2, 1, 0])
    lo, hi = np.percentile(ro[valid], (2, 98), axis=0)
    po = np.clip((ro - lo) / (hi - lo), 0, 1)
    pn = np.clip((rn - lo) / (hi - lo), 0, 1)
    gap = np.ones((H, 8, 3)); gap[..., 1:] = 0.2
    Image.fromarray((np.concatenate([po, gap, pn], 1) * 255).astype(np.uint8)).save(
        out / "consistency_rgb.png")
    print(f"RGB: {out / 'consistency_rgb.png'} (left old chip, right new export, same stretch)")


if __name__ == "__main__":
    main()
