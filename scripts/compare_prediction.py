"""Compare a trained UNet probability map against OSM roads on the same UTM grid.

Inputs (fixed for this run):
  chips   outputs/compare/raw/chips/bajhang/*.tif   512x512x9, EPSG:32644, 10 m
  pred    outputs/compare/raw/out/unet/blocks_kaski-bajhang/fold3/bajhang_prob.tif
          uint8 probability map (0-255)
  osm     /home/sid/Downloads/bajhang_roads/bajhang_roads.shp   (WGS84 lon/lat)

Outputs under outputs/compare/: metrics.txt, error_map.tif/.png, pred_roads.shp
(+geojson), model_only.geojson, osm_only.geojson, osm_roads.geojson,
side_by_side.png, error_overlay.png, compare.html, review/*.png

No training code or checkpoints are touched.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nrt.metrics import exact_iou, length_km, relaxed_scores  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402
from nrt.vectorize import mask_to_lonlat_lines, thin, trace, write_shapefile  # noqa: E402

CHIP_DIR = ROOT / "outputs/compare/raw/chips/bajhang"
PROB_TIF = ROOT / "outputs/compare/raw/out/unet/district_kaski-bajhang/fold0/bajhang_prob.tif"
OSM_SHP = Path("/home/sid/Downloads/bajhang_roads/bajhang_roads.shp")
OUT = ROOT / "outputs/compare"
RES = 10.0
BUFFER_PX = 1  # training label stroke: prepare_tiles.py --buffer-px 1
CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "tertiary_link", "secondary_link", "primary_link", "motorway_link",
           "residential", "living_street", "unclassified", "service", "track", "road"]
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link",
         "primary_link", "secondary_link"}
MINOR = {"tertiary", "tertiary_link", "residential", "living_street",
         "unclassified", "service", "road"}
TRACK = {"track"}
THRESHOLDS = {"0.5": 127, "0.3": 76, "0.7": 178}


# ---------------------------------------------------------------- UTM 44N
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9996
_LON0 = math.radians(81.0)  # central meridian of zone 44


def lonlat_to_utm(lon, lat):
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    phi = np.radians(lat)
    lam = np.radians(lon)
    sinp, cosp, tanp = np.sin(phi), np.cos(phi), np.tan(phi)
    N = _A / np.sqrt(1 - _E2 * sinp ** 2)
    T = tanp ** 2
    C = _EP2 * cosp ** 2
    A = (lam - _LON0) * cosp
    e4, e6 = _E2 ** 2, _E2 ** 3
    M = _A * ((1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
              - (3 * _E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
              + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
              - (35 * e6 / 3072) * np.sin(6 * phi))
    E = _K0 * N * (A + (1 - T + C) * A ** 3 / 6
                   + (5 - 18 * T + T ** 2 + 72 * C - 58 * _EP2) * A ** 5 / 120) + 500000.0
    Nn = _K0 * (M + N * tanp * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                               + (61 - 58 * T + T ** 2 + 600 * C - 330 * _EP2) * A ** 6 / 720))
    return E, Nn


def utm_to_lonlat(E, N):
    E = np.asarray(E, float)
    N = np.asarray(N, float)
    x = (E - 500000.0) / _K0
    y = N / _K0
    e4, e6 = _E2 ** 2, _E2 ** 3
    M = y
    mu = M / (_A * (1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256))
    e1 = (1 - np.sqrt(1 - _E2)) / (1 + np.sqrt(1 - _E2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    C1 = _EP2 * np.cos(phi1) ** 2
    T1 = np.tan(phi1) ** 2
    N1 = _A / np.sqrt(1 - _E2 * np.sin(phi1) ** 2)
    R1 = _A * (1 - _E2) / (1 - _E2 * np.sin(phi1) ** 2) ** 1.5
    D = x / N1
    phi = phi1 - (N1 * np.tan(phi1) / R1) * (
        D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * _EP2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * _EP2 - 3 * C1 ** 2) * D ** 6 / 720)
    lam = (_LON0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6
                    + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * _EP2 + 24 * T1 ** 2)
                    * D ** 5 / 120) / np.cos(phi1))
    return np.degrees(lam), np.degrees(phi)


# ---------------------------------------------------------------- tif IO
def tif_info(path):
    with tifffile.TiffFile(path) as tf:
        pg = tf.pages[0]
        tags = {t.name: t.value for t in pg.tags.values()}
        a = pg.asarray()
    sx, sy = tags["ModelPixelScaleTag"][:2]
    x0, ytop = tags["ModelTiepointTag"][3], tags["ModelTiepointTag"][4]
    return dict(arr=a, x0=x0, ytop=ytop, res=sx, crs=32644, shape=a.shape,
                dtype=str(a.dtype), nodata=tags.get("GDAL_NODATA"))


def window_on_ref(x0, ytop, ref):
    col = int(round((x0 - ref["x0"]) / RES))
    row = int(round((ref["ytop"] - ytop) / RES))
    return row, col


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", default=str(PROB_TIF))
    ap.add_argument("--chips", default=str(CHIP_DIR))
    ap.add_argument("--osm", default=str(OSM_SHP))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--metrics-csv", default=str(
        ROOT / "outputs/compare/raw/out/unet/district_kaski-bajhang/metrics.csv"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-nodata-in-chips", type=float, default=0.01,
                    help="fail if more than this fraction of chip-area pixels are nodata")
    ap.add_argument("--max-f1-delta", type=float, default=0.03,
                    help="fail if recomputed F1 differs from metrics.csv by more")
    ap.add_argument("--skip-f1-check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review").mkdir(exist_ok=True)

    # ---- 1. inspect
    chips = sorted(Path(args.chips).glob("*.tif"))
    c0 = tif_info(chips[0])
    pred = tif_info(args.pred)
    assert c0["crs"] == pred["crs"] == 32644
    assert c0["res"] == pred["res"] == RES
    print(f"chips: {len(chips)} files, {c0['shape']} {c0['dtype']}, "
          f"EPSG:32644, {RES} m, bands 1-6 reflectance, 7 elev, 8 slope, 9 mask")
    print(f"pred : {pred['shape']} {pred['dtype']} uint8 prob 0-255, "
          f"origin ({pred['x0']:.0f},{pred['ytop']:.0f})")
    xs = [tif_info(p) for p in chips]
    ok = all(abs((t["x0"] - pred["x0"]) % RES) < 1e-6 and
             abs((pred["ytop"] - t["ytop"]) % RES) < 1e-6 for t in xs)
    print(f"grid alignment: {'OK (integer 10 m offsets)' if ok else 'MISALIGNED - stopping'}")
    if not ok:
        return

    H, W = pred["shape"]
    raw = pred["arr"]
    if np.issubdtype(raw.dtype, np.floating):
        nodata_val = -1.0 if pred["nodata"] is None else float(pred["nodata"])
        prob = raw.astype(np.float32).copy()
    else:
        nodata_val = 255 if pred["nodata"] is None else int(pred["nodata"])
        prob = raw.astype(np.float32) / 255.0
    nodata = raw == nodata_val
    prob[nodata] = 0.0
    print(f"pred: {raw.dtype} nodata={nodata_val} ({nodata.mean()*100:.1f}% of raster)")

    # ---- mosaic the chips onto the prediction grid
    rgb = np.zeros((H, W, 3), np.uint8)
    valid = np.zeros((H, W), bool)
    for p in chips:
        t = tif_info(p)
        r, c = window_on_ref(t["x0"], t["ytop"], pred)
        h, w = t["shape"][:2]
        sl = (slice(max(0, r), min(H, r + h)), slice(max(0, c), min(W, c + w)))
        src = (slice(sl[0].start - r, sl[0].stop - r), slice(sl[1].start - c, sl[1].stop - c))
        rgb[sl] = np.clip(t["arr"][src][..., [2, 1, 0]] / 0.25 * 255, 0, 255).astype(np.uint8)
    chips_area = np.zeros((H, W), bool)
    for p in chips:
        t = tif_info(p)
        r, c = window_on_ref(t["x0"], t["ytop"], pred)
        h, w = t["shape"][:2]
        chips_area[max(0, r):min(H, r + h), max(0, c):min(W, c + w)] = True
    frac_nodata = float(nodata[chips_area].mean())
    print(f"nodata inside chip area: {frac_nodata*100:.2f}%")
    if frac_nodata > args.max_nodata_in_chips:
        raise SystemExit(
            f"FAIL: {frac_nodata*100:.1f}% of the chip area is nodata "
            f"(limit {args.max_nodata_in_chips*100:.0f}%). The prediction is "
            f"probably not a usable probability map - re-export it.")
    valid = chips_area & ~nodata
    print(f"valid area (chips and prediction): {int(valid.sum())} px ({valid.mean()*100:.1f}% of raster)")

    # ---- 3. rasterize OSM roads (same class list + 3 px stroke as training)
    osm_path = Path(args.osm)
    _, shapes = read_shp(str(osm_path))
    _, recs = read_dbf(str(osm_path.with_suffix(".dbf")))
    keep = set(CLASSES)
    osm_lines = {}
    all_lines = []
    for s, r in zip(shapes, recs):
        if not s or not r or r.get("highway") not in keep:
            continue
        for ring in s:
            all_lines.append(ring)
            osm_lines.setdefault(r["highway"], []).append(ring)
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    for ring in all_lines:
        lon = np.array([p[0] for p in ring]); lat = np.array([p[1] for p in ring])
        E, N = lonlat_to_utm(lon, lat)
        pts = [((e - pred["x0"]) / RES, (pred["ytop"] - n) / RES) for e, n in zip(E, N)]
        draw.line(pts, fill=255, width=2 * BUFFER_PX + 1, joint="curve")
    osm = np.asarray(canvas, bool)
    print(f"OSM roads: {len(all_lines)} lines from {len(keep)} classes, {int(osm.sum())} px")

    # class-group masks for per-class recall
    group_masks = {}
    for gname, gset in (("major", MAJOR), ("minor", MINOR), ("track", TRACK)):
        gcan = Image.new("L", (W, H), 0)
        gd = ImageDraw.Draw(gcan)
        for hw, lines in osm_lines.items():
            if hw not in gset:
                continue
            for ring in lines:
                lon = np.array([p[0] for p in ring]); lat = np.array([p[1] for p in ring])
                E, N = lonlat_to_utm(lon, lat)
                pts = [((e - pred["x0"]) / RES, (pred["ytop"] - n) / RES) for e, n in zip(E, N)]
                gd.line(pts, fill=255, width=2 * BUFFER_PX + 1, joint="curve")
        group_masks[gname] = torch.from_numpy(np.asarray(gcan, bool))[None, None]

    # ---- 2/4. metrics
    v = torch.from_numpy(valid)[None, None]
    osm_t = torch.from_numpy(osm)[None, None] & v
    lines = []
    for name, thr in THRESHOLDS.items():
        pr = torch.from_numpy(prob > thr / 255)[None, None] & v
        p1, r1, f1 = relaxed_scores(pr, osm_t, tol=1)
        p2, r2, f2 = relaxed_scores(pr, osm_t, tol=2)
        iou = exact_iou(pr, osm_t)
        per_class = {}
        for g, gm in group_masks.items():
            gm = gm & v
            tp = (gm * _dilate(pr, 1)).sum().item()
            per_class[g] = tp / max(1.0, gm.sum().item())
        pk = length_km(pr.float(), RES); ok_km = length_km(osm_t.float(), RES)
        if name == "0.5":
            f1_at_05 = f1
        lines.append(f"thr {name}: P {p1:.3f} R {r1:.3f} F1 {f1:.3f} | "
                     f"tol2 P {p2:.3f} R {r2:.3f} F1 {f2:.3f} | IoU {iou:.3f} | "
                     f"pred {pk:.0f} km OSM {ok_km:.0f} km | recall "
                     + " ".join(f"{g} {x:.3f}" for g, x in per_class.items()))
        print(lines[-1])
    (OUT / "metrics.txt").write_text("\n".join(lines) + "\n")
    if args.metrics_csv and not args.skip_f1_check:
        import csv as _csv
        rows = list(_csv.DictReader(open(args.metrics_csv)))
        row = next((r for r in rows if int(r["fold"]) == args.fold), None)
        if row is None:
            raise SystemExit(f"fold {args.fold} not in {args.metrics_csv}")
        expected = float(row["f1"])
        if abs(f1_at_05 - expected) > args.max_f1_delta:
            raise SystemExit(
                f"FAIL: recomputed F1 {f1_at_05:.3f} vs metrics.csv {expected:.3f} "
                f"(fold {args.fold}, delta {abs(f1_at_05-expected):.3f} > "
                f"{args.max_f1_delta}). Note: our F1 is over the chip area only; "
                f"if their eval used the whole district the areas differ. "
                f"Use --skip-f1-check to bypass.")
        print(f"F1 agreement with metrics.csv: {f1_at_05:.3f} vs {expected:.3f} OK")

    pred_bin = (prob > 127 / 255) & valid

    # ---- 5. error map
    pb = torch.from_numpy(pred_bin)[None, None].float()
    ob = osm_t.float()
    near_osm = _dilate(ob, 1).bool()
    near_pred = _dilate(pb, 1).bool()
    err = np.zeros((H, W), np.uint8)
    err[pred_bin & near_osm[0, 0].numpy()] = 1                      # TP
    err[pred_bin & ~near_osm[0, 0].numpy()] = 2                     # model-only
    err[osm & ~near_pred[0, 0].numpy()] = 3                          # OSM-only
    err[~valid] = 0
    tifffile.imwrite(OUT / "error_map.tif", err, photometric="minisblack",
                     extratags=[(33550, "d", 3, (RES, RES, 0.0), False),
                                (33922, "d", 6, (0.0, 0.0, 0.0, pred["x0"],
                                                pred["ytop"], 0.0), False)])
    colors = {0: (40, 40, 40), 1: (40, 200, 40), 2: (220, 40, 40), 3: (40, 80, 240)}
    err_rgb = np.zeros((H, W, 3), np.uint8)
    for k, col in colors.items():
        err_rgb[err == k] = col
    Image.fromarray(err_rgb).save(OUT / "error_map.png")
    print(f"error map: TP {int((err==1).sum())} model-only {int((err==2).sum())} "
          f"OSM-only {int((err==3).sum())}")

    # ---- 6. vectorize prediction (per chip window; the UTM grid is aligned)
    pred_lines = []
    for p in chips:
        t = tif_info(p)
        r, c = window_on_ref(t["x0"], t["ytop"], pred)
        win = pred_bin[r:r + t["shape"][0], c:c + t["shape"][1]]
        if win.size == 0:
            continue
        lines_px = trace(thin(win), min_len=8)
        for ln in lines_px:
            rows = np.array([q[0] for q in ln]) + r
            cols = np.array([q[1] for q in ln]) + c
            E = pred["x0"] + (cols + 0.5) * RES
            N = pred["ytop"] - (rows + 0.5) * RES
            lon, lat = utm_to_lonlat(E, N)
            pred_lines.append(list(zip(lon.tolist(), lat.tolist())))
    write_shapefile(str(OUT / "pred_roads.shp"), pred_lines)
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": i},
         "geometry": {"type": "LineString", "coordinates": ln}}
        for i, ln in enumerate(pred_lines)]}
    (OUT / "pred_roads.geojson").write_text(json.dumps(gj))
    print(f"vectorized prediction: {len(pred_lines)} polylines -> pred_roads.shp")

    # model-only / osm-only lines for the web map
    for name, cls in (("model_only", 2), ("osm_only", 3)):
        ls = []
        for p in chips:
            t = tif_info(p)
            r, c = window_on_ref(t["x0"], t["ytop"], pred)
            win = (err[r:r + t["shape"][0], c:c + t["shape"][1]] == cls)
            for ln in trace(thin(win), min_len=6):
                rows = np.array([q[0] for q in ln]) + r
                cols = np.array([q[1] for q in ln]) + c
                E = pred["x0"] + (cols + 0.5) * RES
                N = pred["ytop"] - (rows + 0.5) * RES
                lon, lat = utm_to_lonlat(E, N)
                ls.append(list(zip(lon.tolist(), lat.tolist())))
        gj = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"id": i},
             "geometry": {"type": "LineString", "coordinates": ln}}
            for i, ln in enumerate(ls)]}
        (OUT / f"{name}.geojson").write_text(json.dumps(gj))
        print(f"{name}: {len(ls)} lines")

    # OSM roads (filtered classes, within chips bbox) for the web map
    xmin = min(t["x0"] for t in xs)
    xmax = max(t["x0"] + t["shape"][1] * RES for t in xs)
    ymax = max(t["ytop"] for t in xs)
    ymin = min(t["ytop"] - t["shape"][0] * RES for t in xs)
    osm_gj = {"type": "FeatureCollection", "features": []}
    for ring in all_lines:
        lon = np.array([p[0] for p in ring]); lat = np.array([p[1] for p in ring])
        E, N = lonlat_to_utm(lon, lat)
        inside = (E.max() > xmin) & (E.min() < xmax) & (N.max() > ymin) & (N.min() < ymax)
        if inside:
            osm_gj["features"].append({"type": "Feature", "properties": {},
                                       "geometry": {"type": "LineString",
                                                    "coordinates": ring}})
    (OUT / "osm_roads.geojson").write_text(json.dumps(osm_gj))

    # ---- 7. figures
    p_lo, p_hi = np.percentile(rgb[valid], (2, 98), axis=0)
    rgb_s = np.clip((rgb - p_lo) / (p_hi - p_lo), 0, 1)
    rgb_s[~valid] = 0
    panels = [rgb_s.copy()]
    for m, col in ((osm, (255, 60, 60)), (pred_bin, (60, 255, 60))):
        im = rgb_s.copy()
        im[m] = np.array(col) / 255.0
        panels.append(im)
    gap = np.ones((H, 8, 3)); gap[..., 1:] = 0.2
    fig = np.concatenate([panels[0], gap, panels[1], gap, panels[2]], axis=1)
    Image.fromarray((fig * 255).astype(np.uint8)).save(OUT / "side_by_side.png")

    ov = rgb_s.copy()
    ov[err == 2] = [1, 0.2, 0.2]
    ov[err == 3] = [0.2, 0.3, 1]
    Image.fromarray((ov * 255).astype(np.uint8)).save(OUT / "error_overlay.png")

    # ---- 8. Leaflet map with toggle layers
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"/>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{height:100%%;margin:0}#map{height:100%%}</style></head><body>
<div id="map"></div><script>
const OSM = %(osm)s, PRED = %(pred)s, MODEL_ONLY = %(monly)s, OSM_ONLY = %(oonly)s;
const map = L.map('map', {preferCanvas: true, maxZoom: 22});
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 22, maxNativeZoom: 18, attribution: '&copy; Esri'}).addTo(map);
function layer(gj, color, weight) {
  return L.geoJSON(gj, {style: {color, weight, opacity: 0.9}});
}
const layers = {
  'OSM roads': layer(OSM, '#ff4040', 3),
  'Predicted roads': layer(PRED, '#40ff40', 2),
  'Model-only (FP or OSM missing)': layer(MODEL_ONLY, '#ff00ff', 2.5),
  'OSM-only (missed by model)': layer(OSM_ONLY, '#3399ff', 2.5),
};
Object.values(layers).forEach(l => l.addTo(map));
L.control.layers(null, layers, {collapsed: false}).addTo(map);
const b = L.geoJSON(OSM).getBounds();
map.fitBounds(b);
</script></body></html>""" % {
        "osm": (OUT / "osm_roads.geojson").read_text(),
        "pred": (OUT / "pred_roads.geojson").read_text(),
        "monly": (OUT / "model_only.geojson").read_text(),
        "oonly": (OUT / "osm_only.geojson").read_text(),
    }
    (OUT / "compare.html").write_text(html)

    # ---- 9. review crops: 20 windows with most model-only pixels
    win = 128
    scores = []
    for r in range(0, H - win + 1, win):
        for c in range(0, W - win + 1, win):
            n = int((err[r:r + win, c:c + win] == 2).sum())
            if n > 0 and valid[r:r + win, c:c + win].all():
                scores.append((n, r, c))
    scores.sort(reverse=True)
    for k, (n, r, c) in enumerate(scores[:20]):
        w_rgb = rgb_s[r:r + win, c:c + win]
        w_osm = osm[r:r + win, c:c + win]
        w_pred = pred_bin[r:r + win, c:c + win]
        canvas = np.ones((win, win * 3 + 16, 3))
        canvas[:, :win] = w_rgb
        o = w_rgb.copy(); o[w_osm] = [1, 0.2, 0.2]
        canvas[:, win + 8:2 * win + 8] = o
        p = w_rgb.copy(); p[w_pred] = [0.2, 1, 0.2]
        canvas[:, 2 * win + 16:] = p
        Image.fromarray((canvas * 255).astype(np.uint8)).save(
            OUT / "review" / f"win_{k:02d}_r{r}_c{c}_modelonly{n}.png")
    print(f"saved {min(20, len(scores))} review crops")


def _dilate(x, r):
    if r <= 0:
        return x
    return torch.nn.functional.max_pool2d(x.float(), 2 * r + 1, 1, r)


if __name__ == "__main__":
    main()
