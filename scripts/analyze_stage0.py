"""Summarize Stage 0 exports: snow/cloud shares, valid observations, RGB previews.

Usage:
    .venv/bin/python scripts/analyze_stage0.py --root outputs/v2/stage0
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
EXPECTED = BANDS + ["valid_count", "snow_count", "cloud_shadow_count"]


def read_tif(path):
    with tifffile.TiffFile(path) as tf:
        a = tf.pages[0].asarray()
        tags = {t.name: t.value for t in tf.pages[0].tags.values()}
    a = np.asarray(a)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[-1] <= len(EXPECTED) and a.shape[0] > len(EXPECTED):
        a = np.moveaxis(a, -1, 0)
    x0 = tags.get("ModelTiepointTag", [0, 0, 0, 0])[3]
    ytop = tags.get("ModelTiepointTag", [0, 0, 0, 0])[4]
    return a.astype(np.float64), x0, ytop


def rgb_preview(a, out_png, valid):
    rgb = np.stack([a[2], a[1], a[0]], -1)
    ok = valid & np.isfinite(rgb).all(-1)
    if ok.sum() < 10:
        return False
    lo, hi = np.percentile(rgb[ok], (2, 98), axis=0)
    img = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    img[~ok] = 0
    Image.fromarray((img * 255).astype(np.uint8)).save(out_png)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/v2/stage0")
    args = ap.parse_args()
    root = Path(args.root)

    rows = []
    for meta_path in sorted(root.glob("*/*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        d = meta_path.parent
        tifs = sorted(d.glob("*.tif"))
        if not tifs:
            print(f"missing tif in {d}")
            continue
        a, x0, ytop = read_tif(tifs[0])
        if a.shape[0] != len(EXPECTED):
            print(f"WARNING {d}: {a.shape[0]} bands, expected {len(EXPECTED)}")
        refl = a[:6]
        # openEO count returns no-data (int32 min) when nothing was counted,
        # i.e. zero snow/cloud observations: treat as 0
        nodata = np.iinfo(np.int32).min
        def count_band(i):
            b = a[i] if a.shape[0] > i else np.zeros_like(a[6])
            return np.where(b == nodata, 0.0, b)
        valid = count_band(6)
        snow = count_band(7)
        cloud = count_band(8)
        nodata_frac = {k: float((a[i] == nodata).mean()) for k, i in
                       (("valid", 6), ("snow", 7), ("cloud", 8))}

        vsum = float(valid.sum())
        ssum = float(snow.sum())
        csum = float(cloud.sum())
        total = valid + cloud
        cloud_frac_px = np.divide(cloud, total, out=np.zeros_like(total),
                                 where=total > 0)
        excl_snow = snow > 0.30 * valid
        excl_low = valid < 5
        row = dict(district=meta["district"], window=meta["window"],
                   season="..".join(meta["season"]),
                   job_id=meta.get("job_id", ""),
                   px=int(valid.size),
                   valid_median=float(np.median(valid)),
                   valid_p10=float(np.percentile(valid, 10)),
                   valid_p90=float(np.percentile(valid, 90)),
                   no_valid_px_frac=float((valid == 0).mean()),
                   snow_obs_share=(ssum / vsum if vsum else float("nan")),
                   snow_px_frac=float((snow > 0).mean()),
                   cloud_obs_share=(csum / (vsum + csum) if vsum + csum else float("nan")),
                   cloud_px_frac=float((cloud > 0).mean()),
                   cloud_gt30_px_frac=float((cloud_frac_px > 0.30).mean()),
                   nodata_valid_px_frac=nodata_frac["valid"],
                   nodata_snow_px_frac=nodata_frac["snow"],
                   nodata_cloud_px_frac=nodata_frac["cloud"],
                   excl_snow_gt30_px_frac=float(excl_snow.mean()),
                   excl_valid_lt5_px_frac=float(excl_low.mean()),
                   excl_either_px_frac=float((excl_snow | excl_low).mean()),
                   refl_mean=float(np.nanmean(refl[:, valid > 0])) if (valid > 0).any() else float("nan"),
                   x0=float(x0), ytop=float(ytop))
        rows.append(row)
        png = d / "preview_rgb.png"
        made = rgb_preview(a, png, valid > 0)
        print(f"{row['district']:8s} {row['window']} {row['season']}  "
              f"median valid {row['valid_median']:5.1f}  "
              f"snow {row['snow_obs_share']*100:5.2f}%  "
              f"cloud+shadow {row['cloud_obs_share']*100:5.2f}%  "
              f"px cloud>30% {row['cloud_gt30_px_frac']*100:5.2f}%  "
              f"nodata v/s/c {nodata_frac['valid']*100:.1f}/{nodata_frac['snow']*100:.1f}/{nodata_frac['cloud']*100:.1f}%  "
              f"excl {row['excl_either_px_frac']*100:5.2f}%  "
              f"preview {'ok' if made else 'skipped'}")

    if not rows:
        raise SystemExit(f"no metadata.json under {root}")

    csv_path = root / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = ["# Stage 0 recipe test", "",
          "Observation shares: snow over valid (snow is kept in the composite), "
          "cloud+shadow over valid+cloud. Count bands are no-data where the "
          "count is zero (openEO `count`); that is treated as 0 and the no-data "
          "share is shown separately.", "",
          "| district | window | season | median valid obs | snow obs | cloud+shadow obs |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['district']} | {r['window']} | {r['season']} | "
                  f"{r['valid_median']:.0f} | {r['snow_obs_share']*100:.2f}% | "
                  f"{r['cloud_obs_share']*100:.2f}% |")
    md += ["", "Pixel-level diagnostics (share of the 501x501 chip):", "",
           "| district | window | px with >=1 cloud | px cloud+shadow >30% | no-data px valid/snow/cloud | excl snow>30% | excl valid<5 | excl either |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['district']} | {r['window']} | "
                  f"{r['cloud_px_frac']*100:.2f}% | {r['cloud_gt30_px_frac']*100:.2f}% | "
                  f"{r['nodata_valid_px_frac']*100:.2f}/{r['nodata_snow_px_frac']*100:.2f}/{r['nodata_cloud_px_frac']*100:.2f}% | "
                  f"{r['excl_snow_gt30_px_frac']*100:.2f}% | {r['excl_valid_lt5_px_frac']*100:.2f}% | "
                  f"{r['excl_either_px_frac']*100:.2f}% |")
    (root / "summary.md").write_text("\n".join(md) + "\n")
    print(f"\nwrote {csv_path} and {root/'summary.md'}")


if __name__ == "__main__":
    main()
