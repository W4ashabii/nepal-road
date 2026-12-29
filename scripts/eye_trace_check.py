"""Eye-tracing check: roads traced by eye on satellite imagery vs OSM vs the model.

Three 1 x 1 km Chitwan areas (plains, hills, town). Roads were traced by eye on
the gridded Esri images (coordinates 0-100 across each image) and stored in
outputs/nepal/report_figs/trace/my_tracing.json.

    .venv/bin/python scripts/eye_trace_check.py prep      # gridded tracing images + areas.json
    .venv/bin/python scripts/eye_trace_check.py compare   # recall/precision vs the tracing + figures
    .venv/bin/python scripts/eye_trace_check.py map       # interactive Leaflet comparison page

Scores use a 30 m tolerance (eye tracing is accurate to ~10-20 m). Model = the
joined-lines output of scripts/predict_district.py for unetpp_pre_nall_s0.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import render_report_figs as RF  # noqa: E402

D = RF.OUT / "trace"
AREAS = {"plains": (84.31, 27.59), "hills": (84.71, 27.65), "town": (84.43, 27.685)}
RES, TOL = 2.0, 30.0


def prep():
    from PIL import ImageDraw
    D.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, (lon, lat) in AREAS.items():
        dlat = 0.5 / 111.0; dlon = 0.5 / (111.0 * math.cos(math.radians(lat)))
        lon0, lat0, lon1, lat1 = lon - dlon, lat - dlat, lon + dlon, lat + dlat
        bg, (l, r, b, t) = RF.basemap(lon0, lat0, lon1, lat1, z=17)
        W, H = bg.size
        bx0, by0 = RF.TO_M.transform(lon0, lat0); bx1, by1 = RF.TO_M.transform(lon1, lat1)
        px = lambda x, y: ((x - l) / (r - l) * W, (t - y) / (t - b) * H)
        c0, c1 = px(bx0, by1), px(bx1, by0)
        crop = bg.crop((int(c0[0]), int(c0[1]), int(c1[0]), int(c1[1]))).resize((1000, 1000))
        d = ImageDraw.Draw(crop)
        for k in range(0, 101, 10):
            v = k * 10
            d.line([(v, 0), (v, 1000)], fill=(255, 255, 0)); d.line([(0, v), (1000, v)], fill=(255, 255, 0))
            d.text((v + 2, 2), str(k), fill=(255, 255, 0)); d.text((2, v + 2), str(k), fill=(255, 255, 0))
        crop.save(D / f"{name}_grid.png")
        meta[name] = dict(lon0=lon0, lat0=lat0, lon1=lon1, lat1=lat1)
    (D / "areas.json").write_text(json.dumps(meta, indent=1))
    print("wrote gridded images to", D)


def _inputs():
    areas = json.loads((D / "areas.json").read_text())
    mine = json.loads((D / "my_tracing.json").read_text())
    return areas, mine


def _to_ll(a, pts):
    return np.array([[a["lon0"] + x / 100 * (a["lon1"] - a["lon0"]), a["lat1"] - y / 100 * (a["lat1"] - a["lat0"])]
                     for x, y in pts])


def compare():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw
    from pyproj import Transformer
    areas, mine = _inputs()
    to_utm = Transformer.from_crs(4326, 32645, always_xy=True)

    def raster(lines, a):
        x0, y0 = to_utm.transform(a["lon0"], a["lat0"]); x1, y1 = to_utm.transform(a["lon1"], a["lat1"])
        im = Image.new("L", (int((x1 - x0) / RES), int((y1 - y0) / RES)), 0); dr = ImageDraw.Draw(im)
        for ln in lines:
            X, Y = to_utm.transform(ln[:, 0], ln[:, 1])
            dr.line(list(zip(((np.asarray(X) - x0) / RES).tolist(), ((y1 - np.asarray(Y)) / RES).tolist())), fill=255)
        return np.asarray(im) > 0

    dil = lambda m, r: F.max_pool2d(torch.from_numpy(m.astype(np.float32))[None, None], 2 * r + 1, 1, r)[0, 0].numpy() > 0
    osm_all = RF.load_osm("chitwan"); after = RF.load_lines("chitwan", "after"); before = RF.load_lines("chitwan", "before")
    res = {}
    for name, a in areas.items():
        box = (a["lon0"] - .01, a["lat0"] - .01, a["lon1"] + .01, a["lat1"] + .01)
        ref = [_to_ll(a, p) for p in mine[name]]
        osm = RF.clip(osm_all, *box)
        mod = [l for l, _, _ in RF.clip(after, *box)]; bef = [l for l, _, _ in RF.clip(before, *box)]
        R = raster(ref, a); r = int(TOL / RES); Rd = dil(R, r)
        out = {"my_km": float(R.sum() * RES / 1000)}
        for lab, ls in (("OSM", osm), ("Model (joined)", mod), ("Model (before)", bef)):
            X = raster(ls, a); Xd = dil(X, r)
            out[lab] = dict(recall=float((R & Xd).sum() / max(1, R.sum())),
                            precision=float((X & Rd).sum() / max(1, X.sum())), km=float(X.sum() * RES / 1000))
        res[name] = out
        bg, ext = RF.basemap(a["lon0"], a["lat0"], a["lon1"], a["lat1"], z=17)
        bx0, by0 = RF.TO_M.transform(a["lon0"], a["lat0"]); bx1, by1 = RF.TO_M.transform(a["lon1"], a["lat1"])
        fig, axes = plt.subplots(1, 3, figsize=(21, 7.6), dpi=100)
        for ax, (t, ls, c, key) in zip(axes, (("My tracing (by eye)", ref, "#ffe600", None),
                                               ("OSM", osm, RF.COL["osm"], "OSM"),
                                               ("Model (joined lines)", mod, "#ff4dd2", "Model (joined)"))):
            tt = t if key is None else f"{t}   recall {out[key]['recall']:.0%} · precision {out[key]['precision']:.0%}"
            RF.draw_panel(ax, bg, ext, [(l, c, 3.0, 0.95) for l in ls], (bx0, by0, bx1, by1), tt)
        plt.subplots_adjust(left=0.003, right=0.997, top=0.93, bottom=0.01, wspace=0.01)
        fig.savefig(RF.OUT / f"mytrace_{name}.png"); plt.close(fig)
    (D / "results.json").write_text(json.dumps(res, indent=1))
    for n, o in res.items():
        print(f"{n:7s} my roads {o['my_km']:.1f} km")
        for k in ("OSM", "Model (joined)", "Model (before)"):
            print(f"    {k:15s} recall {o[k]['recall']:.2f}  precision {o[k]['precision']:.2f}  ({o[k]['km']:.1f} km)")


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"/><title>Chitwan: my tracing vs OSM vs model</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{height:100%;margin:0}#map{height:100%}.box{background:rgba(255,255,255,.94);padding:8px 10px;font:13px/1.5 sans-serif;border-radius:4px;box-shadow:0 1px 4px rgba(0,0,0,.3)}
.box button{margin:2px 4px 6px 0;padding:4px 10px;font-weight:bold;cursor:pointer}.sw{display:inline-block;width:18px;height:4px;margin-right:5px;vertical-align:middle}</style></head>
<body><div id="map"></div><script>
const MINE=%MINE%, OSM=%OSM%, MOD=%MOD%, BOX=%BOX%, BTN=%BTN%;
const map=L.map('map',{preferCanvas:true,maxZoom:20});
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:20,maxNativeZoom:18,attribution:'Imagery &copy; Esri'}).addTo(map);
const lOsm=L.geoJSON(OSM,{style:{color:'#3d8bff',weight:4,opacity:.9}}).addTo(map);
const lMod=L.geoJSON(MOD,{style:{color:'#ff4dd2',weight:3,opacity:.95}}).addTo(map);
const lMine=L.geoJSON(MINE,{style:{color:'#ffe600',weight:3,opacity:1,dashArray:'8 5'}}).addTo(map);
const lBox=L.geoJSON(BOX,{style:{color:'#ffffff',weight:2,fill:false,dashArray:'4 4'}}).addTo(map);
L.control.layers(null,{'My tracing by eye (yellow, dashed)':lMine,'OSM (blue)':lOsm,'Model, joined lines (pink)':lMod,'Traced areas':lBox},{collapsed:false}).addTo(map);
const info=L.control({position:'bottomleft'});
info.onAdd=()=>{const d=L.DomUtil.create('div','box');
 d.innerHTML='<b>Chitwan: my tracing vs OSM vs model</b><br>'+BTN.map((b,i)=>`<button onclick="go(${i})">${b.name}</button>`).join('')+
 '<div id="sc"></div><span class=sw style="background:#ffe600"></span>me &nbsp;<span class=sw style="background:#3d8bff"></span>OSM &nbsp;<span class=sw style="background:#ff4dd2"></span>model<br><i>30 m tolerance; my tracing is approximate and incomplete in the town</i>';
 L.DomEvent.disableClickPropagation(d); return d};
info.addTo(map);
function go(i){map.fitBounds(BTN[i].b);document.getElementById('sc').innerHTML=BTN[i].txt}
go(0);
</script></body></html>"""


def make_map():
    areas, mine = _inputs()
    res = json.loads((D / "results.json").read_text())
    fc = lambda ls: {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "LineString",
                                                          "coordinates": [[round(x, 6), round(y, 6)] for x, y in l]}} for l in ls]}
    layers = {"mine": [], "osm": [], "model": []}; boxes = []; btns = []
    osm_all = RF.load_osm("chitwan"); mod_all = RF.load_lines("chitwan", "after")
    for name, a in areas.items():
        m = 0.004; box = (a["lon0"] - m, a["lat0"] - m, a["lon1"] + m, a["lat1"] + m)
        layers["mine"] += [_to_ll(a, p).tolist() for p in mine[name]]
        layers["osm"] += [l.tolist() for l in RF.clip(osm_all, *box)]
        layers["model"] += [l.tolist() for l, _, _ in RF.clip(mod_all, *box)]
        r = res[name]
        boxes.append({"type": "Feature", "properties": {"name": name}, "geometry": {"type": "Polygon", "coordinates": [[
            [a["lon0"], a["lat0"]], [a["lon1"], a["lat0"]], [a["lon1"], a["lat1"]], [a["lon0"], a["lat1"]], [a["lon0"], a["lat0"]]]]}})
        btns.append(dict(name=name, b=[[a["lat0"], a["lon0"]], [a["lat1"], a["lon1"]]],
                         txt=f"<b>{name}</b> &middot; my roads {r['my_km']:.1f} km<br>OSM: recall {r['OSM']['recall']:.0%}, "
                             f"precision {r['OSM']['precision']:.0%}<br>Model: recall {r['Model (joined)']['recall']:.0%}, "
                             f"precision {r['Model (joined)']['precision']:.0%}"))
    html = (HTML.replace("%MINE%", json.dumps(fc(layers["mine"]))).replace("%OSM%", json.dumps(fc(layers["osm"])))
            .replace("%MOD%", json.dumps(fc(layers["model"])))
            .replace("%BOX%", json.dumps({"type": "FeatureCollection", "features": boxes})).replace("%BTN%", json.dumps(btns)))
    out = RF.OUT / "chitwan_my_tracing_map.html"; out.write_text(html)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prep", "compare", "map"])
    s = ap.parse_args().step
    {"prep": prep, "compare": compare, "map": make_map}[s]()
