"""Figures for the visual review report (before/after line fixes, charts).

Before = threshold 0.9 on separate test tiles (outputs/nepal/review_<run>/).
After  = overlapping windows + hysteresis + gap bridging (review_<run>_pp/).
Backgrounds: Esri World Imagery tiles (cached in outputs/nepal/report_figs/tiles).

    .venv/bin/python scripts/render_report_figs.py candidates   # find + render candidate areas
    .venv/bin/python scripts/render_report_figs.py figs --areas <json>
"""
import argparse
import io
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nrt.shp import read_dbf, read_shp  # noqa: E402

NEP = ROOT / "outputs/nepal"
RUN = "unetpp_pre_nall_s0"
OUT = NEP / "report_figs"
TILES = OUT / "tiles"
TO_M = Transformer.from_crs(4326, 3857, always_xy=True)
COL = dict(match="#2ee05a", new="#ff2a2a", osm="#3d8bff")


def load_lines(d, which):
    base = NEP / (f"review_{RUN}" if which == "before" else f"review_{RUN}_pp") / d
    out = []
    for shp in sorted(base.glob(f"{d}_*_pred_roads.shp")):
        _, shapes = read_shp(str(shp)); _, recs = read_dbf(str(shp.with_suffix(".dbf")))
        for s, r in zip(shapes, recs):
            for part in s or []:
                a = np.asarray(part, float)
                if len(a) >= 2:
                    out.append((a, r.get("status"), float(r.get("length_m") or 0)))
    return out


def load_osm(d):
    shp = NEP / f"review_{RUN}" / d / f"{d}_osm_roads.shp"
    _, shapes = read_shp(str(shp))
    return [np.asarray(p, float) for s in shapes for p in (s or []) if len(p) >= 2]


def cell_stats(lines, size):
    """km per (cell) by status; endpoints per cell (all line ends)."""
    km = defaultdict(lambda: defaultdict(float)); ends = defaultdict(int)
    for a, st, L in lines:
        mid = a[len(a) // 2]
        key = (math.floor(mid[0] / size), math.floor(mid[1] / size))
        km[key][st] += L / 1000
        for e in (a[0], a[-1]):
            ends[(math.floor(e[0] / size), math.floor(e[1] / size))] += 1
    return km, ends


# ---------------------------------------------------------------- basemap
def deg2tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def tile_bounds_m(x, y, z):
    n = 2 ** z; R = 20037508.342789244
    w = 2 * R / n
    return -R + x * w, R - (y + 1) * w, -R + (x + 1) * w, R - y * w


def basemap(lon0, lat0, lon1, lat1, z=16):
    TILES.mkdir(parents=True, exist_ok=True)
    x0, y1 = deg2tile(lon0, lat0, z); x1, y0 = deg2tile(lon1, lat1, z)
    xs = range(int(x0), int(x1) + 1); ys = range(int(y0), int(y1) + 1)
    img = Image.new("RGB", (256 * len(xs), 256 * len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            f = TILES / f"{z}_{x}_{y}.jpg"
            if not f.exists():
                url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                req = urllib.request.Request(url, headers={"User-Agent": "road-review-figures/1.0"})
                f.write_bytes(urllib.request.urlopen(req, timeout=30).read()); time.sleep(0.05)
            img.paste(Image.open(f).convert("RGB"), (256 * i, 256 * j))
    l, b, _, _ = tile_bounds_m(xs[0], ys[-1], z); _, _, r, t = tile_bounds_m(xs[-1], ys[0], z)
    return img, (l, r, b, t)


def draw_panel(ax, bg, ext, layers, bbox_m, title):
    ax.imshow(bg, extent=ext, interpolation="bilinear")
    for arr, color, lw, alpha in layers:
        x, y = TO_M.transform(arr[:, 0], arr[:, 1])
        ax.plot(x, y, color=color, lw=lw, alpha=alpha, solid_capstyle="round")
    ax.set_xlim(bbox_m[0], bbox_m[2]); ax.set_ylim(bbox_m[1], bbox_m[3])
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def clip(lines, lon0, lat0, lon1, lat1):
    out = []
    for item in lines:
        a = item[0] if isinstance(item, tuple) else item
        if (a[:, 0].max() >= lon0 and a[:, 0].min() <= lon1 and a[:, 1].max() >= lat0 and a[:, 1].min() <= lat1):
            out.append(item)
    return out


def render_area(name, d, lon, lat, half_km, path, osm_too=True):
    dlat = half_km / 111.0; dlon = half_km / (111.0 * math.cos(math.radians(lat)))
    lon0, lat0, lon1, lat1 = lon - dlon, lat - dlat, lon + dlon, lat + dlat
    bg, ext = basemap(lon0, lat0, lon1, lat1)
    bx0, by0 = TO_M.transform(lon0, lat0); bx1, by1 = TO_M.transform(lon1, lat1)
    osm = clip(load_osm(d), lon0, lat0, lon1, lat1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.2), dpi=110)
    for ax, which, title in ((axes[0], "before", "BEFORE: confident pixels only"),
                             (axes[1], "after", "AFTER: joined lines")):
        ls = clip(load_lines(d, which), lon0, lat0, lon1, lat1)
        layers = [(a, COL["osm"], 2.2, 0.9) for a in osm] if osm_too else []
        layers += [(a, COL["match"] if st == "matches_osm" else COL["new"], 2.6, 0.95) for a, st, _ in ls]
        draw_panel(ax, bg, ext, layers, (bx0, by0, bx1, by1), title)
    fig.text(0.01, 0.01, "blue = OSM road   green = model road on OSM   red = model road NOT in OSM   "
             "| imagery: Esri World Imagery", fontsize=10, color="#333")
    plt.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.04, wspace=0.01)
    fig.savefig(path); plt.close(fig)


def candidates():
    OUT.mkdir(parents=True, exist_ok=True)
    size = 0.02  # ~2 km cells
    picks = []
    for d in ("chitwan", "kaski", "bajhang"):
        bkm, bends = cell_stats(load_lines(d, "before"), size)
        akm, aends = cell_stats(load_lines(d, "after"), size)
        cells = set(bkm) | set(akm)
        frag = sorted(cells, key=lambda c: -(bends[c] - aends[c]) * (sum(bkm[c].values()) > 6))
        joinerr = sorted(cells, key=lambda c: -(akm[c]["new"] - bkm[c]["new"]))
        newroads = sorted(cells, key=lambda c: -bkm[c]["new"])
        for kind, lst in (("breaks", frag), ("join_errors", joinerr), ("unmapped", newroads)):
            for k, c in enumerate(lst[:3]):
                lon, lat = (c[0] + 0.5) * size, (c[1] + 0.5) * size
                picks.append(dict(kind=kind, district=d, lon=lon, lat=lat, rank=k,
                                  before_km=round(sum(bkm[c].values()), 1), after_km=round(sum(akm[c].values()), 1),
                                  before_new=round(bkm[c]["new"], 1), after_new=round(akm[c]["new"], 1),
                                  before_ends=bends[c], after_ends=aends[c]))
    for p in picks:
        if (p["kind"] == "breaks" and p["district"] == "chitwan") or \
           (p["kind"] == "unmapped" and p["district"] == "bajhang") or \
           (p["kind"] == "join_errors" and p["district"] in ("chitwan", "kaski")):
            if p["rank"] <= 1:
                f = OUT / f"cand_{p['kind']}_{p['district']}_{p['rank']}.png"
                render_area(p["kind"], p["district"], p["lon"], p["lat"], 1.0, f)
                p["file"] = str(f)
    (OUT / "candidates.json").write_text(json.dumps(picks, indent=1))
    for p in picks:
        if "file" in p:
            print(p)




# ---------------------------------------------------------------- 4-category panels
def pred_rasters(d):
    import tifffile
    out = []
    md = json.loads(next(NEP.glob(f"districts/*/{d}/metadata.json")).read_text())
    for p in md["parts"]:
        tag = f"{d}_{p['epsg']}"
        f = NEP / f"review_{RUN}_pp" / d / f"{tag}_pred.tif"
        out.append(dict(epsg=p["epsg"], x0=p["transform"]["x0"], ytop=p["transform"]["ytop"],
                        arr=tifffile.imread(f), tr=Transformer.from_crs(4326, p["epsg"], always_xy=True)))
    return out


def missed_segments(osm_lines, rasters, tol_px=2):
    """Split OSM lines into runs with no model road within tol_px (20 m)."""
    from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401
    def dil(a, r):
        m = a == 1; o = m.copy()
        for _ in range(r):
            p = np.pad(o, 1)
            o = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
        return o
    near = [dil(r["arr"], tol_px) for r in rasters]
    out = []
    for a in osm_lines:
        seg_len = np.hypot(np.diff(a[:, 0]) * 97000, np.diff(a[:, 1]) * 111000)
        pts = [a[0]]
        for i in range(len(a) - 1):  # densify to ~10 m
            n = max(1, int(seg_len[i] // 10))
            for t in range(1, n + 1):
                pts.append(a[i] + (a[i + 1] - a[i]) * t / n)
        pts = np.array(pts); status = []
        for lon, lat in pts:
            r = rasters[0] if (len(rasters) == 1 or (lon < 84.0) == (rasters[0]["epsg"] == 32644)) else rasters[1]
            x, y = r["tr"].transform(lon, lat)
            c, rr = int((x - r["x0"]) // 10), int((r["ytop"] - y) // 10)
            H, W = r["arr"].shape
            if not (0 <= rr < H and 0 <= c < W) or r["arr"][rr, c] == 255:
                status.append(None)  # no prediction here
            else:
                status.append(not near[rasters.index(r)][rr, c])
        run = []
        for p, s in zip(pts, status):
            if s:
                run.append(p)
            else:
                if len(run) >= 3:
                    out.append(np.array(run))
                run = []
        if len(run) >= 3:
            out.append(np.array(run))
    return out


def render_categories(d, lon, lat, half_km, path, title_prefix=""):
    dlat = half_km / 111.0; dlon = half_km / (111.0 * math.cos(math.radians(lat)))
    lon0, lat0, lon1, lat1 = lon - dlon, lat - dlat, lon + dlon, lat + dlat
    bg, ext = basemap(lon0, lat0, lon1, lat1)
    bx0, by0 = TO_M.transform(lon0, lat0); bx1, by1 = TO_M.transform(lon1, lat1)
    osm = clip(load_osm(d), lon0 - 0.01, lat0 - 0.01, lon1 + 0.01, lat1 + 0.01)
    after = clip(load_lines(d, "after"), lon0, lat0, lon1, lat1)
    missed = missed_segments(osm, pred_rasters(d))
    km = lambda ls: sum(np.hypot(np.diff(a[:, 0]) * 97 * math.cos(math.radians(lat)) / math.cos(math.radians(28)),
                                 np.diff(a[:, 1]) * 111).sum() for a in ls)
    panels = [("OSM roads", [(a, COL["osm"], 2.8) for a in osm]),
              ("Model = OSM", [(a, COL["match"], 2.8) for a, st, _ in after if st == "matches_osm"]),
              ("Extra: model, not in OSM", [(a, COL["new"], 2.8) for a, st, _ in after if st == "new"]),
              ("Missed: OSM, not found", [(a, "#ffa31a", 3.2) for a in missed])]
    fig, axes = plt.subplots(1, 4, figsize=(24, 6.6), dpi=100)
    for ax, (t, layers) in zip(axes, panels):
        draw_panel(ax, bg, ext, [(a, c, w, 0.97) for a, c, w in layers], (bx0, by0, bx1, by1), t)
    plt.subplots_adjust(left=0.003, right=0.997, top=0.92, bottom=0.01, wspace=0.01)
    fig.savefig(path); plt.close(fig)


def pick_category_areas():
    size = 0.02; picks = {}
    for d in ("chitwan", "kaski", "bajhang"):
        akm, _ = cell_stats(load_lines(d, "after"), size)
        okm = defaultdict(float)
        for a in load_osm(d):
            mid = a[len(a) // 2]
            okm[(math.floor(mid[0] / size), math.floor(mid[1] / size))] += np.hypot(
                np.diff(a[:, 0]) * 97, np.diff(a[:, 1]) * 111).sum()
        best = max(set(akm) & set(okm), key=lambda c: min(okm[c], 25) * min(akm[c]["new"], 6) * min(akm[c]["matches_osm"], 25))
        picks[d] = ((best[0] + 0.5) * size, (best[1] + 0.5) * size)
    return picks


# ---------------------------------------------------------------- charts
def charts():
    import csv
    runs = {r["run_id"]: r for r in csv.DictReader(open(NEP / "runs/runs.csv"))}
    res = [l for l in (NEP / "runs/SCALING_RESULTS.md").read_text().splitlines() if l.startswith("| n")]
    rows = []
    for l in res:
        c = [x.strip() for x in l.strip("|").split("|")]
        rows.append(dict(model=c[0], pct={"nall": 100, "n4": 75, "n2": 50}[c[0][:2] if c[0] != "nall" else "nall"],
                         f1=float(c[3]), kaski=float(c[6]), chitwan=float(c[7]), bajhang=float(c[8])))
    # scaling chart
    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    cols = dict(all="#1d2330", chitwan="#2ea043", kaski="#1f6feb", bajhang="#d1242f")
    for key, lab in (("chitwan", "Chitwan"), ("kaski", "Kaski"), ("bajhang", "Bajhang"), ("f1", "All three")):
        xs = [r["pct"] for r in rows]; ys = [r[key] for r in rows]
        c = cols["all" if key == "f1" else key]
        ax.scatter(xs, ys, color=c, s=40, alpha=0.75, zorder=3)
        means = [np.mean([r[key] for r in rows if r["pct"] == p]) for p in (50, 75, 100)]
        ax.plot([50, 75, 100], means, color=c, lw=2.5 if key == "f1" else 1.8, label=lab)
    ax.set_xticks([50, 75, 100]); ax.set_xticklabels(["50%\n(~35 districts)", "75%\n(~55 districts)", "100%\n(74 districts)"])
    ax.set_ylabel("F1 on held-out districts"); ax.set_ylim(0.6, 0.82)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("More training districts: small gains after 50%", loc="left", fontweight="bold", pad=28)
    fig.tight_layout(); fig.savefig(OUT / "chart_scaling.png"); plt.close(fig)
    # before / after fixes chart
    pp = json.loads((NEP / f"review_{RUN}_pp/summary.json").read_text())["parts"]
    before = {"chitwan": (0.845, 0.748), "kaski": (0.801, 0.747), "bajhang": (0.638, 0.692)}
    after = {}
    for d in before:
        ps = [p for p in pp if p["district"] == d]
        after[d] = (sum(p["tp_p"] for p in ps) / sum(p["pred_px"] for p in ps), sum(p["tp_r"] for p in ps) / sum(p["osm_px"] for p in ps))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=130, sharey=True)
    for ax, k, t in ((axes[0], 0, "Precision vs OSM"), (axes[1], 1, "Recall vs OSM")):
        x = np.arange(3); ds = ["chitwan", "kaski", "bajhang"]
        ax.bar(x - 0.18, [before[d][k] for d in ds], 0.36, color="#9aa4b2", label="before (broken lines)")
        ax.bar(x + 0.18, [after[d][k] for d in ds], 0.36, color="#1f6feb", label="after (joined lines)")
        for i, d in enumerate(ds):
            ax.text(i - 0.18, before[d][k] + 0.01, f"{before[d][k]:.2f}", ha="center", fontsize=9)
            ax.text(i + 0.18, after[d][k] + 0.01, f"{after[d][k]:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([d.capitalize() for d in ds]); ax.set_ylim(0, 1)
        ax.set_title(t, loc="left", fontweight="bold"); ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "chart_before_after.png"); plt.close(fig)
    print("charts written")


def final_figs():
    for d, (lon, lat) in pick_category_areas().items():
        render_categories(d, lon, lat, 1.0, OUT / f"cats_{d}.png")
        print("cats", d, lon, lat)
    charts()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["candidates", "final"])
    args = ap.parse_args()
    candidates() if args.mode == "candidates" else final_figs()
