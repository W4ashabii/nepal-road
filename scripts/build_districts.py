"""Cut exact per-district imagery + roads from the national export blocks.

Pixel rule: a 10 m pixel belongs to a district if its centre (converted to
lon/lat exactly, per pixel) lies in the OSM district polygon; the first
district (alphabetical) wins a centre exactly on a shared border, so every
Nepal pixel has exactly one district. Districts crossing 84E get one file per
UTM zone (lon < 84 -> EPSG:32644, else EPSG:32645); nothing is resampled -
the blocks share the zone's 10 m grid (phase 0 is asserted) and pixels are
copied verbatim. Pixels outside the district: reflectance -32768, counts 0,
mask 0.

Roads: national OSM lines (data/raw/osm/nepal_roads.shp) intersected exactly
with each district polygon (in lon/lat, i.e. along the OSM border edges).

    python scripts/build_districts.py --labels            # per-block label rasters
    python scripts/build_districts.py --build all         # districts with all blocks done
    python scripts/build_districts.py --verify            # coverage + road checks
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from pyproj import Geod, Transformer
from shapely.geometry import LineString, box, mapping, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import export_blocks as EB  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402
from nrt.shp_write import write_road_shapefile  # noqa: E402

NEP = ROOT / "outputs/nepal"
PLAN = NEP / "plan/blocks.json"
BND = NEP / "plan/boundaries"
BLOCKS = NEP / "blocks"
DIST_OUT = NEP / "districts"
ROADS = ROOT / "data/raw/osm/nepal_roads.shp"
ALLOW_PARTIAL = False  # tests only
ZONES = {32644: (78.0, 84.0), 32645: (84.0, 90.0)}
GEOD = Geod(ellps="WGS84")

HIMAL = {"taplejung", "sankhuwasabha", "solukhumbu", "dolakha", "sindhupalchowk",
         "rasuwa", "manang", "mustang", "dolpa", "jumla", "kalikot", "mugu", "humla",
         "bajura", "bajhang", "darchula_district_nepal"}
TERAI = {"jhapa", "morang", "sunsari", "saptari", "siraha", "dhanusha", "mahottari",
         "sarlahi", "rautahat", "bara", "parsa", "chitwan", "nawalpur_district",
         "nawalparasi_w", "rupandehi", "kapilvastu", "dang", "banke", "bardiya",
         "kailali", "kanchanpur_district"}
# clean folder names for the OSM slugs that carry suffixes
NAME = {"darchula_district_nepal": "darchula", "kanchanpur_district": "kanchanpur",
        "ilam_district": "ilam", "nawalpur_district": "nawalpur",
        "nawalparasi_w": "parasi", "western_rukum_district": "rukum_west",
        "eastern_rukum": "rukum_east", "sindhupalchowk": "sindhupalchok"}
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link", "primary_link",
         "secondary_link"}
TRACK = {"track"}


def belt(slug):
    return "himal" if slug in HIMAL else "terai" if slug in TERAI else "pahad"


def road_class(hw):
    return "major" if hw in MAJOR else "track" if hw in TRACK else "minor"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ geometry
_D = None


def districts():
    """slug -> dict(id, name, belt, geom, parts{epsg: prepared lon/lat geom})."""
    global _D
    if _D is None:
        summ = json.loads((BND / "boundaries_summary.json").read_text())["districts"]
        _D = {}
        for i, slug in enumerate(sorted(summ), start=1):
            g = shape(json.loads((BND / "districts" / f"{slug}.geojson").read_text())
                      ["features"][0]["geometry"])
            parts = {}
            for epsg, (lo, hi) in ZONES.items():
                p = g.intersection(box(lo, 20.0, hi, 35.0))
                if not p.is_empty and p.area > 0:
                    shapely.prepare(p)
                    parts[epsg] = p
            _D[slug] = dict(id=i, slug=slug, name=NAME.get(slug, slug), belt=belt(slug),
                            osm_name=summ[slug]["name"], relation=summ[slug]["relation"],
                            area_km2=summ[slug]["area_km2"], geom=g, parts=parts)
        if len(_D) != 77:
            raise SystemExit(f"expected 77 districts, found {len(_D)}")
        assert len(HIMAL & set(_D)) == 16 and len(TERAI & set(_D)) == 21, "belt slugs mismatch"
    return _D


def plan_blocks():
    plan = json.loads(PLAN.read_text())
    return [b for d in plan["districts"].values() for b in d["blocks"]]


def block_grid(b):
    meta = json.loads((BLOCKS / b["block"] / "metadata.json").read_text())
    t = meta["transform"]
    x0, ytop, (H, W) = t["x0"], t["ytop"], t["shape"]
    if x0 % 10 or ytop % 10:
        raise SystemExit(f"{b['block']}: grid phase {x0 % 10},{ytop % 10} != 0 - would need resampling")
    return meta, int(x0), int(ytop), H, W


_BB = {}


def block_lonlat_bounds(b):
    if b["block"] in _BB:
        return _BB[b["block"]]
    _BB[b["block"]] = _block_lonlat_bounds(b)
    return _BB[b["block"]]


def _block_lonlat_bounds(b):
    epsg = int(b["crs"].split(":")[1])
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    xs = np.linspace(b["e0"], b["e1"], 50); ys = np.linspace(b["n0"], b["n1"], 50)
    X, Y = np.meshgrid(xs, ys)
    lon, lat = inv.transform(X.ravel(), Y.ravel())
    return box(min(lon) - 0.01, min(lat) - 0.01, max(lon) + 0.01, max(lat) + 0.01)


# ------------------------------------------------------------------ labels
def label_block(b):
    """uint8 district-id raster on the block grid (0 = not Nepal / other zone)."""
    out = BLOCKS / b["block"] / "district_labels.npz"
    if out.exists():
        return
    meta, x0, ytop, H, W = block_grid(b)
    epsg = int(b["crs"].split(":")[1])
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    bb = block_lonlat_bounds(b)
    cands = [d for d in districts().values() if epsg in d["parts"]
             and d["parts"][epsg].intersects(bb)]
    lab = np.zeros((H, W), np.uint8)
    xs = x0 + 5.0 + 10.0 * np.arange(W)
    step = 256
    for r0 in range(0, H, step):
        r1 = min(H, r0 + step)
        ys = ytop - 5.0 - 10.0 * np.arange(r0, r1)
        X, Y = np.meshgrid(xs, ys)
        lon, lat = inv.transform(X, Y)
        sub = lab[r0:r1]
        for d in cands:  # alphabetical: first district wins shared-border centres
            p = d["parts"][epsg]
            mnx, mny, mxx, mxy = p.bounds
            m = (sub == 0) & (lon >= mnx) & (lon <= mxx) & (lat >= mny) & (lat <= mxy)
            if m.any():
                hit = shapely.intersects_xy(p, lon[m], lat[m])
                sub.flat[np.flatnonzero(m)[hit]] = d["id"]
    counts = {str(i): int(n) for i, n in zip(*np.unique(lab, return_counts=True)) if i}
    np.savez_compressed(out, labels=lab, x0=x0, ytop=ytop, epsg=epsg)
    (BLOCKS / b["block"] / "district_counts.json").write_text(json.dumps(counts))
    log(f"  [{b['block']}] labels: " + ", ".join(
        f"{next(d['name'] for d in districts().values() if d['id'] == int(k))} {v}"
        for k, v in counts.items()))


def blocks_needed(slug):
    """Blocks whose rectangle can contain pixels of this district (per zone)."""
    d = districts()[slug]
    need = []
    for b in plan_blocks():
        epsg = int(b["crs"].split(":")[1])
        if epsg in d["parts"] and d["parts"][epsg].intersects(block_lonlat_bounds(b)):
            need.append(b)
    return need


def ready_districts():
    """Districts whose candidate blocks are all done and labelled."""
    done = {b["block"] for b in plan_blocks() if b.get("status") == "done"
            and (BLOCKS / b["block"] / "district_labels.npz").exists()}
    out = []
    for slug in districts():
        need = blocks_needed(slug)
        if need and all(b["block"] in done for b in need):
            out.append(slug)
    return out


# ------------------------------------------------------------------ build
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_district(slug, force=False):
    d = districts()[slug]
    ddir = DIST_OUT / d["belt"] / d["name"]
    if (ddir / "metadata.json").exists() and not force:
        return ddir
    ddir.mkdir(parents=True, exist_ok=True)
    parts_meta = []
    for epsg in sorted(d["parts"]):
        srcs = []
        for b in blocks_needed(slug):
            if int(b["crs"].split(":")[1]) != epsg:
                continue
            lp = BLOCKS / b["block"] / "district_labels.npz"
            if ALLOW_PARTIAL and not lp.exists():
                continue
            z = np.load(lp)
            m = z["labels"] == d["id"]
            if not m.any():
                continue
            rows = np.flatnonzero(m.any(1)); cols = np.flatnonzero(m.any(0))
            srcs.append(dict(b=b, x0=int(z["x0"]), ytop=int(z["ytop"]),
                             r0=rows[0], r1=rows[-1] + 1, c0=cols[0], c1=cols[-1] + 1))
        if not srcs:
            continue
        gx0 = min(s["x0"] + 10 * s["c0"] for s in srcs)
        gx1 = max(s["x0"] + 10 * s["c1"] for s in srcs)
        gyt = max(s["ytop"] - 10 * s["r0"] for s in srcs)
        gyb = min(s["ytop"] - 10 * s["r1"] for s in srcs)
        H, W = (gyt - gyb) // 10, (gx1 - gx0) // 10
        refl = np.full((6, H, W), -32768, np.int16)
        cnt = np.zeros((3, H, W), np.uint16)
        mask = np.zeros((H, W), np.uint8)
        conflicts = dup = 0
        used = []
        for s in srcs:
            b = s["b"]
            z = np.load(BLOCKS / b["block"] / "district_labels.npz")
            r, _ = EB.read_tif(BLOCKS / b["block"] / f"{b['block']}_refl_int16.tif")
            c, _ = EB.read_tif(BLOCKS / b["block"] / f"{b['block']}_counts_uint16.tif")
            sl = (slice(s["r0"], s["r1"]), slice(s["c0"], s["c1"]))
            m = z["labels"][sl] == d["id"]
            R0 = (gyt - (s["ytop"] - 10 * s["r0"])) // 10
            C0 = (s["x0"] + 10 * s["c0"] - gx0) // 10
            dst = (slice(R0, R0 + m.shape[0]), slice(C0, C0 + m.shape[1]))
            already = mask[dst].astype(bool) & m
            if already.any():  # overlapping blocks: values must agree
                dup += int(already.sum())
                conflicts += int((refl[(slice(None),) + dst][:, already] !=
                                  r[(slice(None),) + sl][:, already]).any(0).sum())
            new = m & ~mask[dst].astype(bool)
            for k in range(6):
                refl[k][dst][new] = r[k][sl][new]
            for k in range(3):
                cnt[k][dst][new] = c[k][sl][new]
            mask[dst][new] = 1
            used.append(dict(block=b["block"], job_id=b.get("job_id"), pixels=int(new.sum())))
        tag = f"{d['name']}_{epsg}"
        geo = dict(actual_x0=gx0, actual_ytop=gyt, geokeys=next(
            (x["b"].get("geokeys") for x in srcs if x["b"].get("geokeys")), None))
        EB.write_tif(ddir / f"{tag}_refl_int16.tif", refl, geo, -32768)
        EB.write_tif(ddir / f"{tag}_counts_uint16.tif", cnt, geo, 0)
        EB.write_tif(ddir / f"{tag}_mask_uint8.tif", mask[None], geo, 0)
        inside = mask.astype(bool)
        n_in = n_valid = n_snow = 0
        for q0 in range(0, H, 512):  # chunked: big districts are >10^8 px
            ins = inside[q0:q0 + 512]
            vc = cnt[0, q0:q0 + 512].astype(np.uint32); sc = cnt[1, q0:q0 + 512].astype(np.uint32)
            n_in += int(ins.sum())
            n_valid += int((ins & (refl[0, q0:q0 + 512] != -32768)).sum())
            n_snow += int((ins & ((10 * sc > 3 * vc) | (vc < 5))).sum())
        preview(refl, inside, ddir / f"{tag}_preview.png")
        parts_meta.append(dict(
            epsg=epsg, crs=f"EPSG:{epsg}",
            transform=dict(x0=gx0, ytop=gyt, pixel=10.0, shape=[H, W]),
            district_pixels=n_in, district_km2_pixels=n_in / 1e4,
            valid_share=n_valid / max(1, n_in),
            snow_excluded_share=n_snow / max(1, n_in),
            overlap_pixels=dup, overlap_conflicts=conflicts, source_blocks=used))
        if conflicts:
            log(f"  WARNING {tag}: {conflicts} overlap pixels differ between blocks")
    roads = clip_roads(slug, ddir)
    (ddir / "boundary.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"district": d["name"], "belt": d["belt"],
                                           "osm_relation": d["relation"]},
         "geometry": mapping(d["geom"])}]}))
    meta = dict(district=d["name"], osm_name=d["osm_name"], osm_relation=d["relation"],
                belt=d["belt"], area_km2_geodesic=d["area_km2"],
                window=["2023-11-01", "2024-04-30"],
                bands="B02,B03,B04,B08,B11,B12 (refl, DN/10000); valid_count,snow_count,cloud_shadow_count",
                nodata=dict(reflectance=-32768, counts=0, mask=0),
                pixel_rule="pixel centre in district polygon (lon/lat); verbatim copy, no resampling",
                parts=parts_meta, roads=roads,
                recipe="configs/recipe_v2.json (also in source_blocks/*/)")
    meta["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p))
                     for p in sorted(ddir.iterdir()) if p.name != "metadata.json"}
    (ddir / "metadata.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item()))
    log(f"  built {d['belt']}/{d['name']}: " + "; ".join(
        f"EPSG:{p['epsg']} {p['shape'] if 'shape' in p else p['transform']['shape']} "
        f"{p['district_pixels']} px valid {p['valid_share']*100:.1f}%" for p in parts_meta) +
        f"; roads {roads['km_total']:.0f} km")
    return ddir


def preview(refl, inside, path, step=4):
    rgb = refl[[2, 1, 0], ::step, ::step].astype(np.float32)
    keep = inside[::step, ::step] & (rgb[0] != -32768)
    out = np.zeros(rgb.shape[1:] + (3,), np.uint8)
    if keep.any():
        for k in range(3):
            lo, hi = np.percentile(rgb[k][keep], (2, 98))
            out[..., k] = np.clip((rgb[k] - lo) / max(1, hi - lo) * 255, 0, 255)
        out[~keep] = 0
    Image.fromarray(out).save(path, optimize=True)


# ------------------------------------------------------------------ roads
_R = None


def national_roads():
    global _R
    if _R is None:
        _, shapes = read_shp(str(ROADS))
        _, recs = read_dbf(str(ROADS.with_suffix(".dbf")))
        geoms, attrs = [], []
        for s, r in zip(shapes, recs):
            if not s or not r:
                continue
            for part in s:
                if len(part) >= 2:
                    geoms.append(LineString(part)); attrs.append(r)
        _R = (np.array(geoms, dtype=object), attrs, shapely.STRtree(geoms))
    return _R


def clip_roads(slug, ddir):
    d = districts()[slug]
    geoms, attrs, tree = national_roads()
    g = d["geom"]
    lines, recs = [], []
    for i in tree.query(g, predicate="intersects"):
        inter = geoms[i].intersection(g)
        parts = [inter] if inter.geom_type == "LineString" else [
            x for x in getattr(inter, "geoms", []) if x.geom_type == "LineString"]
        for p in parts:
            if p.is_empty or len(p.coords) < 2:
                continue
            a = attrs[i]
            lines.append(list(p.coords))
            recs.append(dict(osm_id=a.get("osm_id", ""), highway=a.get("highway", ""),
                             rclass=road_class(a.get("highway", "")), name=a.get("name", ""),
                             district=d["name"], length_m=round(GEOD.geometry_length(p), 1)))
    fields = [("osm_id", "C", 12, 0), ("highway", "C", 20, 0), ("rclass", "C", 6, 0),
              ("name", "C", 80, 0), ("district", "C", 24, 0), ("length_m", "N", 12, 1)]
    write_road_shapefile(str(ddir / f"{d['name']}_roads.shp"), lines, recs, fields=fields)
    km = defaultdict(float)
    for r in recs:
        km[r["rclass"]] += r["length_m"] / 1000
    return dict(n_lines=len(recs), km_total=sum(km.values()),
                km_by_class={k: round(v, 1) for k, v in km.items()},
                source="OpenStreetMap (c) contributors, ODbL; pbf 2026-12-19",
                clip="exact intersection with the district polygon")


# ------------------------------------------------------------------ verify
def verify():
    D = districts()
    rep = dict(districts_built=0, missing=[], zone={}, gaps_px=0, roads={})
    nepal = shape(json.loads((BND / "nepal.geojson").read_text())["features"][0]["geometry"])
    for slug, d in D.items():
        md = DIST_OUT / d["belt"] / d["name"] / "metadata.json"
        if not md.exists():
            rep["missing"].append(d["name"]); continue
        rep["districts_built"] += 1
    # coverage: Nepal pixel centres with no district label, per block
    for b in plan_blocks():
        lp = BLOCKS / b["block"] / "district_labels.npz"
        if b.get("status") != "done" or not lp.exists():
            continue
        z = np.load(lp)
        lab = z["labels"]; x0, ytop, epsg = int(z["x0"]), int(z["ytop"]), int(z["epsg"])
        lo, hi = ZONES[epsg]
        part = nepal.intersection(box(lo, 20, hi, 35)); shapely.prepare(part)
        H, W = lab.shape
        rr = np.arange(0, H, 7); cc = np.arange(0, W, 7)  # every 7th px (sample)
        X, Y = np.meshgrid(x0 + 5.0 + 10.0 * cc, ytop - 5.0 - 10.0 * rr)
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(X, Y)
        inn = shapely.intersects_xy(part, lon, lat)
        gaps = inn & (lab[np.ix_(rr, cc)] == 0)
        extra = ~inn & (lab[np.ix_(rr, cc)] > 0)
        rep["gaps_px"] += int(gaps.sum())
        rep.setdefault("labelled_outside_nepal_px", 0)
        rep["labelled_outside_nepal_px"] += int(extra.sum())
    rep["gaps_note"] = "sampled every 7th row/col; Nepal pixel centres with no district"
    # pixels per district vs geodesic area
    ratios = {}
    for slug, d in D.items():
        md = DIST_OUT / d["belt"] / d["name"] / "metadata.json"
        if md.exists():
            m = json.loads(md.read_text())
            px_km2 = sum(p["district_pixels"] for p in m["parts"]) / 1e4
            ratios[d["name"]] = px_km2 / d["area_km2"]
            rep["roads"][d["name"]] = m["roads"]["km_total"]
    if ratios:
        v = np.array(list(ratios.values()))
        rep["pixel_area_over_geodesic"] = dict(min=float(v.min()), max=float(v.max()),
                                               worst=min(ratios, key=lambda k: -abs(ratios[k] - 1)))
    rep["roads_km_sum"] = sum(rep["roads"].values())
    geoms, attrs, tree = national_roads()
    shapely.prepare(nepal)
    tot = sum(GEOD.geometry_length(geoms[i].intersection(nepal))
              for i in tree.query(nepal, predicate="intersects")) / 1000
    rep["roads_km_nepal"] = tot
    rep["roads"] = f"{len(rep['roads'])} districts"
    (NEP / "verify_districts.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep, indent=1))
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", action="store_true", help="label all done blocks")
    ap.add_argument("--build", nargs="*", help="district names/slugs, or 'all' (ready ones)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.labels:
        for b in plan_blocks():
            if b.get("status") == "done":
                label_block(b)
    if args.build is not None:
        names = ready_districts() if args.build in ([], ["all"]) else [
            s for s, d in districts().items() if s in args.build or d["name"] in args.build]
        for s in names:
            build_district(s, force=args.force)
    if args.verify:
        verify()


if __name__ == "__main__":
    main()
