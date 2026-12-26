"""QGIS review layers for a model's predictions on the held-out districts.

From a run's saved test-tile predictions (outputs/nepal/runs/runs/<run>/pred),
per held-out district part (district + UTM zone), into
outputs/nepal/review_<run>/<district>/:
  <tag>_rgb.tif        true-colour Sentinel-2 (B04,B03,B02), uint8, 2-98 % stretch, nodata 0
  <tag>_prob.tif       road probability x 254, uint8, 255 = no prediction
  <tag>_pred.tif       1 = road at the run's chosen threshold, 0 = not, 255 = no prediction
  <tag>_pred_roads.shp predicted roads as lines (WGS84): length_m, mean_prob,
                       osm_frac (share of the line within 20 m of an OSM road),
                       status = matches_osm | new, check = (empty: fill real / false / unsure)
  <district>_osm_roads.shp  OSM roads (copied from the district cut)
  <district>_new_roads.csv  'new' lines, longest first, with lon/lat to jump to
Pixels are copied on the district's own 10 m grid (no resampling). Areas with no
test tile (valid share < 50 %, mostly snow) have no prediction.

    .venv/bin/python scripts/export_review_layers.py --run unetpp_pre_nall_s0
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from nrt.shp_write import write_road_shapefile  # noqa: E402
from nrt.vectorize import _dp, thin, trace  # noqa: E402
import make_tiles_nepal as MT  # noqa: E402  (same road rasterisation as the tiles)

NEP = ROOT / "outputs/nepal"
HOLD = ("kaski", "chitwan", "bajhang")


def geotags(x0, ytop, nodata, geokeys):
    tags = [(33550, "d", 3, (10.0, 10.0, 0.0), False),
            (33922, "d", 6, (0.0, 0.0, 0.0, float(x0), float(ytop), 0.0), False),
            (42113, "s", 0, str(nodata), False)]
    if geokeys:
        tags.append((34735, "H", len(geokeys), geokeys, False))
    return tags


def dilate(m, r):
    out = m.copy()
    for _ in range(r):
        p = np.pad(out, 1)
        out = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] |
               p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="unetpp_pre_nall_s0")
    args = ap.parse_args()
    run = NEP / "runs/runs" / args.run
    thr = json.loads((run / "metrics.json").read_text())["chosen_threshold"]
    tiles = [r for r in csv.DictReader(open(NEP / "tiles/tiles.csv")) if r["role"] == "test"]
    out_root = NEP / f"review_{args.run}"
    summary = []
    for md in sorted(NEP.glob("districts/*/*/metadata.json")):
        m = json.loads(md.read_text()); d = m["district"]
        if d not in HOLD:
            continue
        od = out_root / d; od.mkdir(parents=True, exist_ok=True)
        for ext in ("shp", "shx", "dbf", "prj", "cpg"):
            src = md.parent / f"{d}_roads.{ext}"
            if src.exists():
                shutil.copy2(src, od / f"{d}_osm_roads.{ext}")
        new_rows = []
        for p in m["parts"]:
            epsg = p["epsg"]; tag = f"{d}_{epsg}"
            x0, ytop = p["transform"]["x0"], p["transform"]["ytop"]; H, W = p["transform"]["shape"]
            refl = tifffile.imread(md.parent / f"{tag}_refl_int16.tif").reshape(6, H, W)
            with tifffile.TiffFile(md.parent / f"{tag}_refl_int16.tif") as tf:
                gk = tf.pages[0].tags.get(34735); gk = tuple(gk.value) if gk else None
            inside = tifffile.imread(md.parent / f"{tag}_mask_uint8.tif").reshape(H, W) > 0
            # RGB
            ok = inside & (refl[0] != -32768)
            rgb = np.zeros((H, W, 3), np.uint8)
            for k, b in enumerate((2, 1, 0)):
                band = refl[b].astype(np.float32)
                lo, hi = np.percentile(band[ok], (2, 98))
                rgb[..., k] = np.clip((band - lo) / max(1, hi - lo) * 254 + 1, 1, 255).astype(np.uint8)
            rgb[~ok] = 0
            tifffile.imwrite(od / f"{tag}_rgb.tif", rgb, photometric="rgb", compression="deflate",
                             extratags=geotags(x0, ytop, 0, gk))
            # probability canvas from test-tile predictions
            prob = np.full((H, W), -1.0, np.float32)
            for t in tiles:
                if t["block"] != tag:
                    continue
                r0 = int(round((ytop - float(t["ytop"])) / 10)); c0 = int(round((float(t["x0"]) - x0) / 10))
                pr = np.load(run / "pred" / f"{t['tile']}.npy")[0]
                prob[r0:r0 + 128, c0:c0 + 128] = np.where(pr >= 0, pr, prob[r0:r0 + 128, c0:c0 + 128])
            has = prob >= 0
            p8 = np.where(has, np.round(prob * 254), 255).astype(np.uint8)
            tifffile.imwrite(od / f"{tag}_prob.tif", p8, compression="deflate", extratags=geotags(x0, ytop, 255, gk))
            pred = has & (prob > thr)
            pb = np.where(has, pred.astype(np.uint8), 255).astype(np.uint8)
            tifffile.imwrite(od / f"{tag}_pred.tif", pb, compression="deflate", extratags=geotags(x0, ytop, 255, gk))
            # vectorise predicted roads and compare with OSM
            osm, _, _, _ = MT.road_canvases(epsg, x0, ytop, W, H)
            near_osm = dilate(osm & inside, 2)  # within 20 m
            lines_px = trace(thin(pred), min_len=3)
            to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
            lines, recs = [], []
            for i, ln in enumerate(lines_px):
                rr = np.array([q[0] for q in ln]); cc = np.array([q[1] for q in ln])
                frac = float(near_osm[rr, cc].mean()); mp = float(prob[rr, cc].mean())
                simp = _dp([(float(c), float(r)) for r, c in ln], 1.0)
                xs = np.array([x0 + (c + 0.5) * 10 for c, _ in simp]); ys = np.array([ytop - (r + 0.5) * 10 for _, r in simp])
                length = float(np.hypot(np.diff(xs), np.diff(ys)).sum())
                lon, lat = to_ll.transform(xs, ys)
                status = "matches_osm" if frac >= 0.5 else "new"
                lines.append(list(zip(lon.tolist(), lat.tolist())))
                recs.append(dict(id=f"{tag}_{i:05d}", length_m=round(length, 1), mean_prob=round(mp, 3),
                                 osm_frac=round(frac, 2), status=status, check=""))
                if status == "new":
                    new_rows.append(dict(id=f"{tag}_{i:05d}", length_m=round(length, 1), mean_prob=round(mp, 3),
                                         osm_frac=round(frac, 2), lon=round(float(np.mean(lon)), 6),
                                         lat=round(float(np.mean(lat)), 6), check=""))
            fields = [("id", "C", 24, 0), ("length_m", "N", 10, 1), ("mean_prob", "N", 6, 3),
                      ("osm_frac", "N", 5, 2), ("status", "C", 12, 0), ("check", "C", 10, 0)]
            write_road_shapefile(str(od / f"{tag}_pred_roads.shp"), lines, recs, fields=fields)
            km = lambda s: sum(r["length_m"] for r in recs if r["status"] == s) / 1000
            summary.append(dict(part=tag, lines=len(recs), km_matches_osm=round(km("matches_osm"), 1),
                                km_new=round(km("new"), 1), px_with_prediction=int(has.sum()),
                                px_in_district=int(inside.sum())))
            print(f"{tag}: {len(recs)} lines, {km('matches_osm'):.0f} km match OSM, {km('new'):.0f} km new; "
                  f"prediction covers {100 * has.sum() / inside.sum():.0f}% of the district", flush=True)
        new_rows.sort(key=lambda r: -r["length_m"])
        if new_rows:
            with open(od / f"{d}_new_roads.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(new_rows[0])); w.writeheader(); w.writerows(new_rows)
    (out_root / "summary.json").write_text(json.dumps(dict(run=args.run, threshold=thr, parts=summary), indent=1))
    print("wrote", out_root)


if __name__ == "__main__":
    main()
