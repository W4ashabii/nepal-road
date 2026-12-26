"""Check a chips512 export: bands, valid counts, stats vs existing chips.

Usage:
    python scripts/analyze_chips512.py --tif outputs/export_check/chips512_test/openEO_*.tif \
        --out outputs/export_check
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

BAND_NAMES = ["B2", "B3", "B4", "B8", "B11", "B12", "valid_count"]


def chip_reference(chip_dir):
    """Mean/std per band over the existing 9-band chips (first 6 = reflectance)."""
    acc, n = np.zeros(6), 0
    sq = np.zeros(6)
    for f in sorted(Path(chip_dir).glob("*.tif")):
        a = tifffile.imread(f)[..., :6].reshape(-1, 6)
        a = a[np.isfinite(a).all(1)]
        acc += a.sum(0)
        sq += (a ** 2).sum(0)
        n += len(a)
    mean = acc / n
    std = np.sqrt(sq / n - mean ** 2)
    return mean, std, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True)
    ap.add_argument("--out", default="outputs/export_check")
    ap.add_argument("--chips", nargs="*", default=[
        "outputs/compare/raw/chips/bajhang",
    ])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    path = sorted(glob.glob(args.tif))[0]
    a = tifffile.imread(path).astype(np.float32)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[0] > 8:  # (H, W, C)
        a = np.moveaxis(a, -1, 0)
    print(f"file: {path}")
    print(f"shape {a.shape} dtype {a.dtype}")

    names = BAND_NAMES[:a.shape[0]]
    n_nan = int(np.isnan(a).sum())
    print(f"NaN pixels: {n_nan}")
    print(f"{'band':12s} {'min':>8s} {'mean':>8s} {'max':>8s} {'std':>8s}  all-zero?")
    for i, name in enumerate(names):
        b = a[i]
        print(f"{name:12s} {np.nanmin(b):8.3f} {np.nanmean(b):8.3f} {np.nanmax(b):8.3f} "
              f"{np.nanstd(b):8.3f}  {bool(np.nanmax(np.abs(b)) == 0)}")

    # valid observation count (last band in the chips512 export)
    if a.shape[0] > 6:
        cnt = a[6]
        print(f"\nvalid observations: median {np.median(cnt):.0f}, "
              f"p10 {np.percentile(cnt, 10):.0f}, p90 {np.percentile(cnt, 90):.0f}, "
              f"frac < 3 obs: {(cnt < 3).mean() * 100:.1f}%")
        print(f"validity mask (>=3 obs): {(cnt >= 3).mean() * 100:.1f}% valid pixels")

    # compare with existing chips
    for chip_dir in args.chips:
        try:
            mean, std, n = chip_reference(chip_dir)
        except Exception as e:
            print(f"\nreference {chip_dir}: skipped ({e})")
            continue
        print(f"\nvs existing chips {chip_dir} (n={n} px):")
        for i, name in enumerate(names[:6]):
            print(f"  {name:4s} chips {mean[i]:.3f}±{std[i]:.3f}  export "
                  f"{np.nanmean(a[i]):.3f}±{np.nanstd(a[i]):.3f}  "
                  f"ratio {np.nanmean(a[i]) / mean[i]:.2f}")

    # RGB preview, percentile stretch
    rgb = np.stack([a[2], a[1], a[0]], -1)
    ok = np.isfinite(rgb).all(-1)
    lo, hi = np.percentile(rgb[ok], (2, 98), axis=0)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(out / "chips512_preview.png")
    print(f"\npreview: {out / 'chips512_preview.png'}")


if __name__ == "__main__":
    main()
