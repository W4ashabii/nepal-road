"""Browser review maps (Leaflet over Esri satellite) for a run's held-out predictions.

Reads the layers written by scripts/export_review_layers.py and writes one
self-contained HTML per held-out district:
  outputs/nepal/review_<run>/<district>_map.html
Layers: OSM roads (blue), model roads matching OSM (green), model roads not in
OSM (red), district boundary (yellow). Click a line for its details.

    .venv/bin/python scripts/make_review_map.py --run unetpp_pre_nall_s0 --open
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nrt.shp import read_dbf, read_shp  # noqa: E402

NEP = ROOT / "outputs/nepal"
HOLD = ("kaski", "chitwan", "bajhang")


def dil(x):
    p = np.pad(x, 1); out = np.zeros_like(x)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + x.shape[0], dc:dc + x.shape[1]]
    return out


def district_metrics(run, thr):
    rows = {r["tile"]: r for r in csv.DictReader(open(NEP / "tiles/tiles.csv")) if r["role"] == "test"}
    acc = defaultdict(lambda: np.zeros(4))
    for tid, r in rows.items():
        f = run / "pred" / f"{tid}.npy"
        if not f.exists():
            continue
        d = NEP / "tiles" / r["block"] / f"r{int(r['row']):04d}_c{int(r['col']):04d}"
        p = np.load(f)[0]; m = np.load(d / "mask.npy")[0] > 0; v = np.load(d / "valid.npy")[0] > 0
        pr = (p > thr) & v
        acc[r["district"]] += [(pr & dil(m)).sum(), pr.sum(), (m & dil(pr)).sum(), m.sum()]
    out = {}
    for k, a in acc.items():
        P, R = a[0] / max(1, a[1]), a[2] / max(1, a[3])
        out[k] = dict(precision=P, recall=R, f1=2 * P * R / max(1e-9, P + R))
    return out


def lines_geojson(shp, props_fn, keep=None):
    _, shapes = read_shp(str(shp)); _, recs = read_dbf(str(shp.with_suffix(".dbf")))
    feats = []
    for s, r in zip(shapes, recs):
        if not s or (keep and not keep(r)):
            continue
        for part in s:
            if len(part) >= 2:
                feats.append({"type": "Feature", "properties": props_fn(r),
                              "geometry": {"type": "LineString",
                                           "coordinates": [[round(x, 5), round(y, 5)] for x, y in part]}})
    return {"type": "FeatureCollection", "features": feats}


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"/><title>%(title)s</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{height:100%%;margin:0}#map{height:100%%}
.box{background:rgba(255,255,255,.93);padding:8px 10px;font:12px/1.45 sans-serif;border-radius:4px;box-shadow:0 1px 4px rgba(0,0,0,.3)}
.box b{font-size:13px}.sw{display:inline-block;width:18px;height:4px;margin-right:6px;vertical-align:middle}</style>
</head><body><div id="map"></div><script>
const OSM=%(osm)s, MATCH=%(match)s, NEW=%(new)s, BOUND=%(bound)s;
const map=L.map('map',{preferCanvas:true,maxZoom:20});
const sat=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:20,maxNativeZoom:18,attribution:'Imagery &copy; Esri'}).addTo(map);
const street=L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'});
const pop=f=>'<b>'+f.properties.kind+'</b>'+(f.properties.len!==undefined?'<br>length '+f.properties.len+' m<br>confidence '+f.properties.prob+'<br>share near OSM '+f.properties.osm:'')+(f.properties.hw?'<br>highway='+f.properties.hw:'');
const mk=(d,c,w)=>L.geoJSON(d,{style:{color:c,weight:w,opacity:.95},onEachFeature:(f,l)=>l.bindPopup(pop(f))});
const lOsm=mk(OSM,'#2f7bff',2), lMatch=mk(MATCH,'#26d04a',2.5), lNew=mk(NEW,'#ff2d2d',3);
const lB=L.geoJSON(BOUND,{style:{color:'#ffd400',weight:2,fill:false,dashArray:'6 4'}});
[lB,lOsm,lMatch,lNew].forEach(l=>l.addTo(map));
L.control.layers({'Satellite (Esri)':sat,'Street map':street},
 {'District boundary':lB,'OSM roads (blue)':lOsm,'Model: matches OSM (green)':lMatch,'Model: NOT in OSM (red)':lNew},{collapsed:false}).addTo(map);
const info=L.control({position:'bottomleft'});
info.onAdd=()=>{const d=L.DomUtil.create('div','box');d.innerHTML=`%(info)s`;return d};info.addTo(map);
map.fitBounds(lB.getBounds());
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unetpp_pre_nall_s0"); ap.add_argument("--open", action="store_true")
    ap.add_argument("--suffix", default="", help="'_pp' for scripts/predict_district.py output")
    ap.add_argument("--districts", nargs="*", default=list(HOLD))
    args = ap.parse_args()
    run = NEP / "runs/runs" / args.run
    rev = NEP / f"review_{args.run}{args.suffix}"
    thr = json.loads((run / "metrics.json").read_text())["chosen_threshold"]
    summ = {p["part"]: p for p in json.loads((rev / "summary.json").read_text())["parts"]}
    parts_all = json.loads((rev / "summary.json").read_text())["parts"]
    if all("tp_p" in p for p in parts_all):  # whole-district metrics from predict_district.py
        met = {}
        for d in HOLD:
            ps = [p for p in parts_all if p["district"] == d]
            P = sum(p["tp_p"] for p in ps) / max(1, sum(p["pred_px"] for p in ps))
            R = sum(p["tp_r"] for p in ps) / max(1, sum(p["osm_px"] for p in ps))
            met[d] = dict(precision=P, recall=R, f1=2 * P * R / max(1e-9, P + R))
        thr = "hysteresis 0.9/0.5 + gap bridging"
    else:
        met = district_metrics(run, thr)
    paths = []
    for d in args.districts:
        dd = rev / d
        match = {"type": "FeatureCollection", "features": []}; new = {"type": "FeatureCollection", "features": []}
        for shp in sorted(dd.glob(f"{d}_*_pred_roads.shp")):
            pf = lambda r, k: dict(kind=k, len=r.get("length_m"), prob=r.get("mean_prob"), osm=r.get("osm_frac"))
            match["features"] += lines_geojson(shp, lambda r: pf(r, "model: matches OSM"),
                                               lambda r: r.get("status") == "matches_osm")["features"]
            new["features"] += lines_geojson(shp, lambda r: pf(r, "model: NOT in OSM"),
                                             lambda r: r.get("status") == "new")["features"]
        osm = lines_geojson(dd / f"{d}_osm_roads.shp", lambda r: dict(kind="OSM road", hw=r.get("highway")))
        bpath = next(NEP.glob(f"districts/*/{d}/boundary.geojson"))
        bound = json.loads(bpath.read_text())
        parts = [p for k, p in summ.items() if k.startswith(d + "_")]
        km_m = sum(f["properties"]["len"] or 0 for f in match["features"]) / 1000  # from the shapefiles
        km_n = sum(f["properties"]["len"] or 0 for f in new["features"]) / 1000
        cov = sum(p["px_with_prediction"] for p in parts) / max(1, sum(p["px_in_district"] for p in parts))
        m = met.get(d, {})
        info = (f"<b>{d.capitalize()}</b> &middot; held out (never seen in training)<br>"
                f"model {args.run}, threshold {thr}<br>"
                f"precision <b>{m.get('precision', 0):.2f}</b> &middot; recall <b>{m.get('recall', 0):.2f}</b>"
                f" &middot; F1 <b>{m.get('f1', 0):.2f}</b> (vs OSM, 1 px)<br>"
                f"model roads: {km_m:.0f} km match OSM, <b>{km_n:.0f} km not in OSM</b><br>"
                f"prediction covers {100 * cov:.0f}% of the district (gaps: snow / edges)<br>"
                f"<span class=sw style='background:#2f7bff'></span>OSM "
                f"<span class=sw style='background:#26d04a'></span>model = OSM "
                f"<span class=sw style='background:#ff2d2d'></span>model, not in OSM<br>"
                f"<i>Esri imagery date differs from the Sentinel-2 composite (Nov 2023 - Apr 2024)</i>")
        html = HTML % dict(title=f"{d} road review", osm=json.dumps(osm), match=json.dumps(match),
                           new=json.dumps(new), bound=json.dumps(bound), info=info)
        out = rev / f"{d}_map.html"; out.write_text(html); paths.append(out)
        print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB; OSM {len(osm['features'])}, "
              f"match {len(match['features'])}, new {len(new['features'])} lines)")
    if args.open:
        for p in paths:
            subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
