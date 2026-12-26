"""Stage 3a: cut 128 px tiles from the v2 blocks with labels and valid masks.

Per block (its own backend grid, never resampled):
  * OSM roads rasterized on the block grid (prepare_tiles settings: 15 highway
    classes, buffer_px=1 -> 3 px stroke), plus MAJOR / MINOR / TRACK masks.
  * valid = reflectance != nodata, not rows 0-1, not out of range, quality mask
    (where one exists), and not snow-excluded (snow > 0.30*valid or valid < 5).
  * overlap strips assigned to another block (blocks.json) are removed; a tile
    that touches such a strip is dropped, so no tile spans two blocks.
  * 128 px tiles, stride 128, valid share >= 50%.

Tile dir: outputs/v2/tiles/<block>/r<row>_c<col>/
  image.npy         (6,128,128) int16 raw DN (nodata -32768)
  mask.npy          (1,128,128) uint8 OSM roads (all classes)
  mask_classes.npy  (1,128,128) uint8 0 bg, 1 MAJOR, 2 MINOR, 3 TRACK
  valid.npy         (1,128,128) uint8 1 = usable for loss/metrics
Metadata: outputs/v2/tiles/tiles.csv (one row per tile).

Also runs the overlap check, the mask/image alignment check (3 blocks per
district) and saves 8 visual checks per district in outputs/v2/tile_checks/.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tifffile
from PIL import Image, ImageDraw
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_tiles import DEFAULT_CLASSES  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402

PLAN = ROOT / "outputs/v2/plan/blocks.json"
OUT = ROOT / "outputs/v2/tiles"
CHECKS = ROOT / "outputs/v2/tile_checks"
TILE = 128
MIN_VALID = 0.50
MIN_ROAD_TRAIN = 50
EMPTY_FRAC = 0.05
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link",
         "primary_link", "secondary_link"}
MINOR = {"tertiary", "tertiary_link", "residential", "living_street",
         "unclassified", "service", "road"}
TRACK = {"track"}
DISTRICT_SHP = {
    "kaski": Path.home() / "Downloads/kaski_roads/kaski_roads.shp",
    "bajhang": Path.home() / "Downloads/bajhang_roads/bajhang_roads.shp",
    "chitwan": ROOT / "data/raw/osm/chitwan_roads.shp",
}


def read_tif(path):
    with tifffile.TiffFile(path) as tf:
        a = tf.pages[0].asarray()
        tags = {t.name: t.value for t in tf.pages[0].tags.values()}
    return a, tags


def road_canvases(district, crs, x0, ytop, W, H):
    """Rasterize OSM roads on the block grid: (binary, major, minor, track)."""
    shp = DISTRICT_SHP[district]
    _, shapes = read_shp(str(shp))
    _, recs = read_dbf(str(shp.with_suffix(".dbf")))
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    c_all = Image.new("L", (W, H), 0)
    c_maj = Image.new("L", (W, H), 0)
    c_min = Image.new("L", (W, H), 0)
    c_trk = Image.new("L", (W, H), 0)
    d_all, d_maj = ImageDraw.Draw(c_all), ImageDraw.Draw(c_maj)
    d_min, d_trk = ImageDraw.Draw(c_min), ImageDraw.Draw(c_trk)
    keep = set(DEFAULT_CLASSES)
    n = 0
    for s, r in zip(shapes, recs):
        hw = (r or {}).get("highway")
        if not s or hw not in keep:
            continue
        if hw in MAJOR:
            draw = d_maj
        elif hw in MINOR:
            draw = d_min
        else:
            draw = d_trk
        for ring in s:
            lon = np.array([p[0] for p in ring]); lat = np.array([p[1] for p in ring])
            E, N = tr.transform(lon, lat)
            cols, rows = (E - x0) / 10.0, (ytop - N) / 10.0
            if (cols.max() < -5 or cols.min() > W + 5 or
                    rows.max() < -5 or rows.min() > H + 5):
                continue
            pts = list(zip(cols.tolist(), rows.tolist()))
            draw.line(pts, fill=255, width=3, joint="curve")
            d_all.line(pts, fill=255, width=3, joint="curve")
            n += 1
    return (np.asarray(c_all) > 0, np.asarray(c_maj) > 0,
            np.asarray(c_min) > 0, np.asarray(c_trk) > 0, n)


def excluded_mask(b, x0, ytop, H, W):
    ex = np.zeros((H, W), bool)
    for s in b.get("overlap_strips", []):
        if s["assignment"] != "exclude":
            continue
        e0, n0, e1, n1 = s["rect"]
        c0 = int(round((e0 - x0) / 10)); c1 = int(round((e1 - x0) / 10))
        r0 = int(round((ytop - n1) / 10)); r1 = int(round((ytop - n0) / 10))
        ex[max(0, r0):min(H, r1), max(0, c0):min(W, c1)] = True
    return ex


def make_tiles():
    plan = json.loads(PLAN.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for dname, dc in plan["districts"].items():
        for b in dc["blocks"]:
            if b.get("status") not in ("done", "done_adjacency_review"):
                print(f"skip {b['block']} ({b.get('status')})")
                continue
            d = ROOT / "outputs/v2/blocks" / b["block"]
            meta = json.loads((d / "metadata.json").read_text())
            refl, tags = read_tif(ROOT / meta["refl_file"])
            counts, _ = read_tif(ROOT / meta["counts_file"])
            H, W = refl.shape[1:]
            x0, ytop = meta["transform"]["x0"], meta["transform"]["ytop"]
            valid = (refl != -32768).any(0) & (refl != -32768).all(0)
            valid[:2] = False
            sv = counts[0].astype(np.int64)
            snow = counts[1].astype(np.int64)
            snow_excl = (snow > 0.30 * sv) | (sv < 5)
            valid &= ~snow_excl
            qp = meta.get("quality_mask_file")
            if qp and (ROOT / qp).exists():
                q, _ = read_tif(ROOT / qp)
                qq = q[0] if q.ndim == 3 else q
                valid &= qq > 0
            ex = excluded_mask(b, x0, ytop, H, W)
            allr, maj, minr, trk, nl = road_canvases(dname, b["crs"], x0, ytop, W, H)
            classes = np.zeros((H, W), np.uint8)
            classes[minr] = 2; classes[trk] = 3; classes[maj] = 1
            n_ok = n_span = 0
            for r in range(0, H - TILE + 1, TILE):
                for c in range(0, W - TILE + 1, TILE):
                    sl = (slice(r, r + TILE), slice(c, c + TILE))
                    if ex[sl].any():
                        n_span += 1
                        continue
                    v = valid[sl]
                    vs = float(v.mean())
                    if vs < MIN_VALID:
                        continue
                    road = allr[sl]
                    road_valid = road & v
                    if road_valid.sum() == 0 and road.sum() > 0:
                        pass  # roads only in invalid pixels: metadata records it
                    td = OUT / b["block"] / f"r{r//TILE:04d}_c{c//TILE:04d}"
                    td.mkdir(parents=True, exist_ok=True)
                    np.save(td / "image.npy", refl[:, r:r + TILE, c:c + TILE].astype(np.int16))
                    np.save(td / "mask.npy", road_valid[None].astype(np.uint8))
                    np.save(td / "mask_classes.npy", classes[sl][None].astype(np.uint8))
                    np.save(td / "valid.npy", v[None].astype(np.uint8))
                    rows.append(dict(
                        tile=f"{b['block']}_r{r//TILE:04d}_c{c//TILE:04d}",
                        district=dname, block=b["block"], row=r // TILE, col=c // TILE,
                        x0=x0 + c * 10, ytop=ytop - r * 10, crs=b["crs"],
                        valid_px=int(v.sum()), valid_share=round(vs, 4),
                        road_px=int(road_valid.sum()), road_px_total=int(road.sum()),
                        major_px=int((maj[sl] & v).sum()),
                        minor_px=int((minr[sl] & v).sum()),
                        track_px=int((trk[sl] & v).sum()),
                        snow_excluded_share=round(float(snow_excl[sl].mean()), 4),
                        road_share_valid=round(float(road_valid.mean()), 5),
                        road_tile=int(road_valid.sum() >= MIN_ROAD_TRAIN)))
                    n_ok += 1
            print(f"{b['block']:22s} {W}x{H}px  tiles {n_ok}  dropped-at-strip {n_span}  "
                  f"roads {nl} lines")
    with open(OUT / "tiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} tiles -> {OUT/'tiles.csv'}")
    return rows


def overlap_check(rows):
    by = {}
    for t in rows:
        by.setdefault(t["crs"], []).append(
            (t["x0"], t["ytop"] - TILE * 10, t["x0"] + TILE * 10, t["ytop"], t["tile"]))
    bad = []
    for crs, items in by.items():
        items.sort()
        active = []
        for it in items:
            active = [a for a in active if a[2] > it[0]]
            for a in active:
                if a[1] < it[3] and it[1] < a[3]:
                    bad.append((a[4], it[4]))
            active.append(it)
    print(f"overlap check: {len(bad)} overlapping tile pairs")
    return bad


def shift_mask(m, dy, dx):
    out = np.zeros_like(m)
    H, W = m.shape
    ys = slice(max(0, dy), H + min(0, dy)); xs = slice(max(0, dx), W + min(0, dx))
    yt = slice(max(0, -dy), H + min(0, -dy)); xt = slice(max(0, -dx), W + min(0, -dx))
    out[ys, xs] = m[yt, xt]
    return out


def dilate(m, r):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0].numpy() > 0)


def alignment_check(rows):
    """Mean B4/B8 contrast of the road mask vs its 3 px ring, under shifts."""
    shifts = [(0, 0)] + [(dy, dx) for k in (1, 2, 3) for (dy, dx) in
                         ((k, 0), (-k, 0), (0, k), (0, -k))]
    by_district = {}
    for t in rows:
        if t["road_px"] >= MIN_ROAD_TRAIN:
            by_district.setdefault(t["district"], []).append(t)
    results = []
    for dname, ts in by_district.items():
        block_px = {}
        for t in ts:
            block_px[t["block"]] = block_px.get(t["block"], 0) + t["road_px"]
        blocks = [k for k, _ in sorted(block_px.items(), key=lambda kv: -kv[1])[:3]]
        for blk in blocks:
            cand = [t for t in ts if t["block"] == blk]
            rng = np.random.default_rng(0)
            pick = cand if len(cand) <= 20 else [cand[i] for i in
                                                rng.choice(len(cand), 20, replace=False)]
            acc = {s: [] for s in shifts}
            for t in pick:
                d = OUT / t["block"] / f"r{t['row']:04d}_c{t['col']:04d}"
                img = np.load(d / "image.npy").astype(np.float32)
                road = np.load(d / "mask.npy")[0] > 0
                val = np.load(d / "valid.npy")[0] > 0
                for s in shifts:
                    rs = shift_mask(road, *s) & val
                    if rs.sum() < 20:
                        continue
                    bg = dilate(rs, 3) & ~dilate(rs, 1) & val
                    if bg.sum() < 20:
                        continue
                    for band in (2, 3):
                        B = img[band]
                        sd = B[val].std() + 1e-6
                        acc[s].append((B[rs].mean() - B[bg].mean()) / sd)
            if not acc[(0, 0)]:
                continue
            mean = {s: float(np.mean(v)) for s, v in acc.items() if v}
            best = max(mean, key=mean.get)
            results.append(dict(district=dname, block=blk, best_shift=list(best),
                                best_contrast=mean[best], zero_contrast=mean[(0, 0)],
                                ratio=mean[best] / (mean[(0, 0)] + 1e-9)))
            print(f"  align {dname:8s} {blk:18s} best shift {best} "
                  f"contrast {mean[best]:.3f} vs {mean[(0,0)]:.3f} at 0 "
                  f"(ratio {mean[best]/(mean[(0,0)]+1e-9):.2f})")
    bad = [r for r in results if r["ratio"] > 1.2 and r["best_shift"] != [0, 0]]
    print(f"alignment check: {len(results)} blocks, {len(bad)} with a clearly stronger shift")
    return results, bad


def visual_checks(rows):
    CHECKS.mkdir(parents=True, exist_ok=True)
    for dname in ("kaski", "bajhang", "chitwan"):
        ts = [t for t in rows if t["district"] == dname and t["road_px"] >= MIN_ROAD_TRAIN]
        rng = np.random.default_rng(0)
        pick = [ts[i] for i in rng.choice(len(ts), min(8, len(ts)), replace=False)]
        for t in pick:
            d = OUT / t["block"] / f"r{t['row']:04d}_c{t['col']:04d}"
            img = np.load(d / "image.npy").astype(np.float32)
            road = np.load(d / "mask.npy")[0] > 0
            val = np.load(d / "valid.npy")[0] > 0
            rgb = np.stack([img[2], img[1], img[0]], -1)
            lo, hi = np.percentile(rgb[val], (2, 98), axis=0) if val.any() else (0, 3000)
            p = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
            p[~val] = 0
            outline = dilate(road, 1) & ~road
            ov = p.copy(); ov[road] = [0, 1, 0]; ov[outline] = [1, 0, 0]
            vm = np.zeros((TILE, TILE, 3), np.float32); vm[val] = 1
            gap = np.ones((TILE, 4, 3), np.float32) * 0.2
            fig = np.concatenate([p, gap, ov, gap, vm], axis=1)
            Image.fromarray((fig * 255).astype(np.uint8)).save(
                CHECKS / f"{dname}_{t['tile']}.png")
    print(f"visual checks: 8 per district -> {CHECKS}")


def main():
    rows = make_tiles()
    bad = overlap_check(rows)
    if bad:
        raise SystemExit(f"STOP: overlapping tiles: {bad[:5]}")
    align, bad_align = alignment_check(rows)
    if bad_align:
        raise SystemExit(f"STOP: mask/image offset: {bad_align}")
    visual_checks(rows)
    bh = [t for t in rows if t["district"] == "bajhang"]
    rp = np.array([t["road_px"] for t in bh])
    print("\nBajhang road pixels per tile (OSM sparse):")
    print(f"  n {len(rp)}  min {rp.min()}  p25 {np.percentile(rp,25):.0f}  "
          f"median {np.median(rp):.0f}  p75 {np.percentile(rp,75):.0f}  "
          f"p90 {np.percentile(rp,90):.0f}  max {rp.max()}  "
          f"share <50 px {(rp<50).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
