"""All-Nepal 128 px tiles + splits for the data-scaling experiment.

Source: the exact district cuts (outputs/nepal/districts/<belt>/<district>/,
one file set per UTM zone; never resampled). Same recipe as Stage 3
(make_tiles_v2.py): OSM roads of the 15 highway classes drawn 3 px wide on the
10 m grid (national roads file, so roads near district borders are drawn as in
v2), MAJOR/MINOR/TRACK classes, valid = reflectance not nodata AND pixel in the
district AND not snow-excluded (snow > 0.30*valid or valid < 5); label = road AND
valid; tiles 128 px, stride 128, valid share >= 50 %.

Roles (fixed per tile, independent of the experiment):
  test  - every valid tile of the held-out districts (Kaski, Chitwan, Bajhang)
  val   - every valid tile in validation chunks: 8x8-tile chunks, ~15 % of each
          training district part (random, seed 0)
  train - other tiles of training districts: all road tiles (>= 50 road px)
          plus 5 % of road-free tiles; tiles within 1 tile of a val tile dropped
Tile dir: outputs/nepal/tiles/<district>_<epsg>/r<row>_c<col>/ (v2 file layout)
Metadata: outputs/nepal/tiles/tiles.csv

Splits (outputs/nepal/splits/): the 74 training districts are ordered by
centroid longitude and cut into 4 contiguous groups of ~equal train tiles;
2 groups = (G0+G1), (G2+G3). Split nK_k trains on every group except k (so it
can predict group k out of fold); nall trains on all 74. Val = val tiles of the
training districts (capped at 3000, seed 0); test = held-out tiles. Hard stops:
tile in two sets, held-out district in train/val.
"""
import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from nrt.shp import read_dbf, read_shp  # noqa: E402
from prepare_tiles import DEFAULT_CLASSES  # noqa: E402

NEP = ROOT / "outputs/nepal"
DIST = NEP / "districts"
OUT = NEP / "tiles"
SPLITS = NEP / "splits"
ROADS = ROOT / "data/raw/osm/nepal_roads.shp"
HOLDOUT = {"kaski", "chitwan", "bajhang"}
TILE, MIN_VALID, MIN_ROAD, EMPTY_FRAC = 128, 0.50, 50, 0.05
CHUNK, VAL_FRAC, VAL_CAP = 8, 0.15, 3000
MIN_FREE_GB = 6
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link",
         "primary_link", "secondary_link"}
MINOR = {"tertiary", "tertiary_link", "residential", "living_street",
         "unclassified", "service", "road"}

_R = None


def roads():
    global _R
    if _R is None:
        _, shapes = read_shp(str(ROADS)); _, recs = read_dbf(str(ROADS.with_suffix(".dbf")))
        keep = set(DEFAULT_CLASSES); _R = []
        for s, r in zip(shapes, recs):
            hw = (r or {}).get("highway")
            if not s or hw not in keep:
                continue
            cls = 1 if hw in MAJOR else 2 if hw in MINOR else 3
            for ring in s:
                a = np.asarray(ring, float)
                _R.append((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max(), cls, a))
    return _R


def road_canvases(epsg, x0, ytop, W, H):
    """Same drawing as make_tiles_v2.road_canvases (3 px stroke), national file."""
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = inv.transform([x0 - 100, x0 + W * 10 + 100] * 2,
                             [ytop + 100] * 2 + [ytop - H * 10 - 100] * 2)
    lo0, lo1, la0, la1 = min(lon), max(lon), min(lat), max(lat)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    cs = {k: Image.new("L", (W, H), 0) for k in ("all", 1, 2, 3)}
    ds = {k: ImageDraw.Draw(v) for k, v in cs.items()}
    for xl, yl, xh, yh, cls, a in roads():
        if xh < lo0 or xl > lo1 or yh < la0 or yl > la1:
            continue
        E, N = tr.transform(a[:, 0], a[:, 1])
        cols, rows = (np.asarray(E) - x0) / 10.0, (ytop - np.asarray(N)) / 10.0
        if cols.max() < -5 or cols.min() > W + 5 or rows.max() < -5 or rows.min() > H + 5:
            continue
        pts = list(zip(cols.tolist(), rows.tolist()))
        ds[cls].line(pts, fill=255, width=3, joint="curve")
        ds["all"].line(pts, fill=255, width=3, joint="curve")
    g = {k: np.asarray(v) > 0 for k, v in cs.items()}
    return g["all"], g[1], g[2], g[3]


def district_parts():
    out = []
    for md in sorted(DIST.glob("*/*/metadata.json")):
        m = json.loads(md.read_text())
        for p in m["parts"]:
            out.append((m["district"], m["belt"], md.parent, p))
    return out


def cell(epsg, x0, ytop):
    """Global 1280 m grid cell of a tile (per UTM zone)."""
    return (int(epsg), int(round(ytop / 1280.0)), int(round(x0 / 1280.0)))


def tile_district(name, belt, ddir, p):
    epsg = p["epsg"]; tag = f"{name}_{epsg}"
    t = p["transform"]; x0, ytop = t["x0"], t["ytop"]; H, W = t["shape"]
    refl = tifffile.imread(ddir / f"{tag}_refl_int16.tif").reshape(6, H, W)
    cnt = tifffile.imread(ddir / f"{tag}_counts_uint16.tif").reshape(3, H, W)
    inside = tifffile.imread(ddir / f"{tag}_mask_uint8.tif").reshape(H, W) > 0
    sv = cnt[0].astype(np.int64); snow = cnt[1].astype(np.int64)
    valid = inside & (refl != -32768).all(0) & ~((snow > 0.30 * sv) | (sv < 5))
    allr, maj, minr, trk = road_canvases(epsg, x0, ytop, W, H)
    classes = np.zeros((H, W), np.uint8)
    classes[minr] = 2; classes[trk] = 3; classes[maj] = 1
    # tile grid anchored to the zone's global 1280 m grid (consistent chunks)
    gx0, gy0 = int(np.floor(x0 / 1280.0)), int(np.ceil(ytop / 1280.0))
    off_c = int(round((gx0 * 1280 - x0) / 10)); off_r = int(round((ytop - gy0 * 1280) / 10))
    cand = []
    for r in range(off_r, H, TILE):
        for c in range(off_c, W, TILE):
            if r < 0 or c < 0 or r + TILE > H or c + TILE > W:
                continue  # a partial grid cell at the cut's edge
            v = valid[r:r + TILE, c:c + TILE]
            vs = float(v.mean())
            if vs < MIN_VALID:
                continue
            road_valid = allr[r:r + TILE, c:c + TILE] & v
            _, gr, gc = cell(epsg, x0 + c * 10, ytop - r * 10)
            cand.append(dict(r=r, c=c, gr=gr, gc=gc, vs=vs, road=int(road_valid.sum())))
    return dict(tag=tag, epsg=epsg, x0=x0, ytop=ytop, refl=refl, valid=valid, allr=allr,
                maj=maj, minr=minr, trk=trk, classes=classes, snow=(snow > 0.30 * sv) | (sv < 5),
                cand=cand)


def assign_roles(name, D, rng, test_cells):
    if name in HOLDOUT:
        for t in D["cand"]:
            t["role"] = "test"
            test_cells.add((D["epsg"], t["gr"], t["gc"]))
        return
    near_test = lambda t: any((D["epsg"], t["gr"] + dr, t["gc"] + dc) in test_cells
                              for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    chunks = sorted({(t["gr"] // CHUNK, t["gc"] // CHUNK) for t in D["cand"]})
    n_val = max(1, int(round(VAL_FRAC * len(chunks)))) if len(chunks) > 3 else 0
    val_chunks = set(map(tuple, rng.permutation(chunks)[:n_val].tolist())) if n_val else set()
    val_cells = {(t["gr"], t["gc"]) for t in D["cand"] if (t["gr"] // CHUNK, t["gc"] // CHUNK) in val_chunks}
    for t in D["cand"]:
        if near_test(t):
            t["role"] = "gap"  # within 1 tile of a held-out test tile
        elif (t["gr"], t["gc"]) in val_cells:
            t["role"] = "val"
        elif any((t["gr"] + dr, t["gc"] + dc) in val_cells for dr in (-1, 0, 1) for dc in (-1, 0, 1)):
            t["role"] = "gap"
        elif t["road"] >= MIN_ROAD or rng.random() < EMPTY_FRAC:
            t["role"] = "train"
        else:
            t["role"] = "skip"


def write_tiles(name, belt, D, rows):
    n = 0
    for t in D["cand"]:
        if t["role"] not in ("train", "val", "test"):
            continue
        r, c = t["r"], t["c"]; sl = (slice(r, r + TILE), slice(c, c + TILE))
        td = OUT / D["tag"] / f"r{r // TILE:04d}_c{c // TILE:04d}"
        td.mkdir(parents=True, exist_ok=True)
        v = D["valid"][sl]; road_valid = D["allr"][sl] & v
        np.save(td / "image.npy", D["refl"][:, r:r + TILE, c:c + TILE].astype(np.int16))
        np.save(td / "mask.npy", road_valid[None].astype(np.uint8))
        np.save(td / "mask_classes.npy", D["classes"][sl][None].astype(np.uint8))
        np.save(td / "valid.npy", v[None].astype(np.uint8))
        rows.append(dict(
            tile=f"{D['tag']}_r{r // TILE:04d}_c{c // TILE:04d}", district=name, belt=belt,
            block=D["tag"], row=r // TILE, col=c // TILE, x0=D["x0"] + c * 10,
            ytop=D["ytop"] - r * 10, crs=f"EPSG:{D['epsg']}", role=t["role"],
            valid_px=int(v.sum()), valid_share=round(t["vs"], 4),
            road_px=int(road_valid.sum()), road_px_total=int(D["allr"][sl].sum()),
            major_px=int((D["maj"][sl] & v).sum()), minor_px=int((D["minr"][sl] & v).sum()),
            track_px=int((D["trk"][sl] & v).sum()),
            snow_excluded_share=round(float(D["snow"][sl].mean()), 4),
            road_share_valid=round(float(road_valid.mean()), 5),
            road_tile=int(road_valid.sum() >= MIN_ROAD)))
        n += 1
    return n


def make_tiles():
    OUT.mkdir(parents=True, exist_ok=True)
    done_csv = OUT / "tiles.csv"
    rows, done = [], set()
    if done_csv.exists():
        rows = list(csv.DictReader(open(done_csv)))
        done = {r["block"] for r in rows}
    test_cells = {cell(int(r["crs"].split(":")[1]), float(r["x0"]), float(r["ytop"]))
                  for r in rows if r["role"] == "test"}
    parts = sorted(district_parts(), key=lambda x: (x[0] not in HOLDOUT, x[0], x[3]["epsg"]))
    for name, belt, ddir, p in parts:
        tag = f"{name}_{p['epsg']}"
        if tag in done:
            continue
        free = shutil.disk_usage(str(ROOT)).free / 1e9
        if free < MIN_FREE_GB:
            raise SystemExit(f"STOP: disk free {free:.1f} GB < {MIN_FREE_GB} GB")
        D = tile_district(name, belt, ddir, p)
        seed = int.from_bytes(tag.encode()[:8].ljust(8, b"_"), "little") % (2 ** 32)
        assign_roles(name, D, np.random.default_rng(seed), test_cells)
        new = []
        n = write_tiles(name, belt, D, new)
        rows += new
        cnt = defaultdict(int)
        for t in D["cand"]:
            cnt[t["role"]] += 1
        print(f"{tag:28s} {belt:5s} candidates {len(D['cand']):5d}  " +
              " ".join(f"{k} {cnt[k]}" for k in ("train", "val", "gap", "skip", "test")) +
              f"  written {n}  free {free:.0f} GB", flush=True)
        with open(done_csv, "w", newline="") as f:  # checkpoint after each district part
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def norm_stats(train_ids, rows_by_id, rng, n=3000):
    ids = list(rng.permutation(train_ids)[:n])
    s = np.zeros(6); s2 = np.zeros(6); cnt = 0
    for tid in ids:
        r = rows_by_id[tid]
        d = OUT / r["block"] / f"r{int(r['row']):04d}_c{int(r['col']):04d}"
        img = np.clip(np.load(d / "image.npy").astype(np.float64) / 10000.0, 0, None)
        v = np.load(d / "valid.npy")[0] > 0
        x = img[:, v]
        s += x.sum(1); s2 += (x ** 2).sum(1); cnt += x.shape[1]
    mean = s / cnt
    return mean.tolist(), np.sqrt(s2 / cnt - mean ** 2).tolist()


def make_splits(rows):
    SPLITS.mkdir(parents=True, exist_ok=True)
    by_id = {r["tile"]: r for r in rows}
    cent = {}
    for md in DIST.glob("*/*/metadata.json"):
        m = json.loads(md.read_text())
        g = json.loads((md.parent / "boundary.geojson").read_text())["features"][0]["geometry"]
        from shapely.geometry import shape
        cent[m["district"]] = shape(g).centroid.x
    train_d = sorted({r["district"] for r in rows if r["district"] not in HOLDOUT}, key=lambda d: cent[d])
    ntr = defaultdict(int)
    for r in rows:
        if r["role"] == "train":
            ntr[r["district"]] += 1
    total = sum(ntr[d] for d in train_d)
    groups, acc, g = [[], [], [], []], 0, 0
    for d in train_d:
        if acc >= (g + 1) * total / 4 and g < 3:
            g += 1
        groups[g].append(d); acc += ntr[d]
    halves = [groups[0] + groups[1], groups[2] + groups[3]]
    test = [r["tile"] for r in rows if r["role"] == "test"]
    specs = {"nall": train_d}
    for k in range(4):
        specs[f"n4_{k}"] = [d for d in train_d if d not in groups[k]]
    for k in range(2):
        specs[f"n2_{k}"] = [d for d in train_d if d not in halves[k]]
    summary = {"groups4": groups, "halves": halves, "holdout": sorted(HOLDOUT), "splits": {}}
    for name, ds in specs.items():
        dset = set(ds)
        tr = [r["tile"] for r in rows if r["role"] == "train" and r["district"] in dset]
        va_all = [r["tile"] for r in rows if r["role"] == "val" and r["district"] in dset]
        va = sorted(np.random.default_rng(0).permutation(va_all)[:VAL_CAP].tolist())
        s_tr, s_va, s_te = set(tr), set(va), set(test)
        if (s_tr & s_va) or (s_tr & s_te) or (s_va & s_te):
            raise SystemExit(f"HARD STOP: split {name} shares tiles between sets")
        if HOLDOUT & {by_id[t]["district"] for t in tr + va}:
            raise SystemExit(f"HARD STOP: held-out district in train/val of {name}")
        mean, std = norm_stats(tr, by_id, np.random.default_rng(0))
        out_of_fold = sorted(set(train_d) - dset)
        sp = dict(name=name, train_districts=ds, out_of_fold_districts=out_of_fold,
                  test_districts=sorted(HOLDOUT), train=tr, val=va, test=test,
                  normalization=dict(mean=mean, std=std, note="train tiles, valid px, DN/10000 clipped at 0"),
                  stats=dict(train=len(tr), val=len(va), val_pool=len(va_all), test=len(test),
                             train_road_px=int(sum(int(by_id[t]["road_px"]) for t in tr))))
        (SPLITS / f"split_{name}.json").write_text(json.dumps(sp))
        summary["splits"][name] = dict(sp["stats"], train_districts=len(ds), out_of_fold=len(out_of_fold))
        print(f"split {name}: {len(ds)} districts, train {len(tr)} val {len(va)} (pool {len(va_all)}) test {len(test)}")
    (SPLITS / "splits_summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits-only", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(OUT / "tiles.csv"))) if args.splits_only else make_tiles()
    make_splits(rows)


if __name__ == "__main__":
    main()
