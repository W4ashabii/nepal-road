"""Whole-district road prediction with post-processing, for review maps.

For each held-out district part (the exact district cut, native 10 m grid):
  1. overlapping-window inference: 128 px windows (the training size), stride
     64, Hann-weighted blending -> seamless probability raster (no tile seams)
  2. hysteresis: seeds p > HI, grown through connected pixels p > LO
  3. thinning, then gap bridging: a line end is joined to the nearest road
     pixel (model or OSM) within BRIDGE_PX that lies ahead of it (+-35 deg) if
     the mean probability along the joining segment is >= BRIDGE_P
  4. isolated fragments (both ends free) shorter than MIN_ISO_M are dropped
  5. vectorise; tag each line matches_osm / new (>= 50 % within 20 m of OSM)
Writes the same layer set as export_review_layers.py into
outputs/nepal/review_<run>_pp/<district>/ plus summary.json with
district-level precision / recall / F1 against OSM (1 px tolerance).

    .venv/bin/python scripts/predict_district.py --run unetpp_pre_nall_s0
"""
import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_all_v2b as C  # noqa: E402  (model builder for the 'pre' variant)
import make_tiles_nepal as MT  # noqa: E402
from export_review_layers import geotags  # noqa: E402
from nrt.shp_write import write_road_shapefile  # noqa: E402
from nrt.vectorize import _dp, thin, trace  # noqa: E402

NEP = ROOT / "outputs/nepal"
HOLD = ("kaski", "chitwan", "bajhang")
WIN, STRIDE = 128, 64
HI, LO = 0.9, 0.5
BRIDGE_PX, BRIDGE_P, CONE_DEG = 10, 0.15, 35
MIN_ISO_M = 100


def load_model(run, device):
    C.CURRENT["variant"] = "pre"
    try:
        model = C.my_build("unetpp")
    finally:
        C.CURRENT["variant"] = None
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    return model


@torch.no_grad()
def predict(model, refl, mean, std, device, batch=12):
    _, H, W = refl.shape
    img = np.clip(refl.astype(np.float32) / 10000.0, 0, None)
    img = (img - np.array(mean, np.float32)[:, None, None]) / np.array(std, np.float32)[:, None, None]
    ph = (-(H - WIN) % STRIDE) if H > WIN else WIN - H
    pw = (-(W - WIN) % STRIDE) if W > WIN else WIN - W
    pad0 = (0.0 - np.array(mean, np.float32)) / np.array(std, np.float32)  # nodata -> reflectance 0, as in training
    imgp = np.empty((6, H + ph, W + pw), np.float32)
    imgp[:] = pad0[:, None, None]; imgp[:, :H, :W] = img
    Hp, Wp = imgp.shape[1:]
    w1 = np.hanning(WIN + 2)[1:-1].astype(np.float32); wt = np.outer(w1, w1)
    acc = np.zeros((Hp, Wp), np.float32); wsum = np.zeros((Hp, Wp), np.float32)
    pos = [(r, c) for r in range(0, Hp - WIN + 1, STRIDE) for c in range(0, Wp - WIN + 1, STRIDE)]
    for i in range(0, len(pos), batch):
        chunk = pos[i:i + batch]
        x = torch.from_numpy(np.stack([imgp[:, r:r + WIN, c:c + WIN] for r, c in chunk])).to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(x)
            out = out[-1] if isinstance(out, list) else out
        p = torch.sigmoid(out.float())[:, 0].cpu().numpy()
        for (r, c), pp in zip(chunk, p):
            acc[r:r + WIN, c:c + WIN] += pp * wt; wsum[r:r + WIN, c:c + WIN] += wt
    return (acc / np.maximum(wsum, 1e-6))[:H, :W]


def hysteresis(prob, valid, device):
    allow = torch.from_numpy((prob > LO) & valid).to(device).float()[None, None]
    cur = torch.from_numpy((prob > HI) & valid).to(device).float()[None, None]
    for _ in range(400):
        prev = cur.sum()
        for _ in range(25):
            cur = F.max_pool2d(cur, 3, 1, 1) * allow
        if cur.sum() == prev:
            break
    return cur[0, 0].cpu().numpy() > 0


def neighbours_count(sk):
    P = np.pad(sk, 1).astype(np.int8)
    return sum(np.roll(np.roll(P, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dy, dx) != (0, 0))[1:-1, 1:-1]


def bridge(sk, osm_sk, prob, valid):
    """Join line ends to road pixels ahead within BRIDGE_PX. Returns (skeleton, n_bridges)."""
    H, W = sk.shape
    nb = neighbours_count(sk)
    ends = np.argwhere(sk & (nb == 1))
    target = sk | osm_sk
    out = sk.copy(); n = 0
    for r, c in ends:
        # direction from the end back along the line (walk up to 6 px)
        path = [(r, c)]; prev = None; cur = (r, c)
        for _ in range(6):
            nxt = [(cur[0] + dy, cur[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if (dy, dx) != (0, 0) and 0 <= cur[0] + dy < H and 0 <= cur[1] + dx < W
                   and sk[cur[0] + dy, cur[1] + dx] and (cur[0] + dy, cur[1] + dx) != prev
                   and (cur[0] + dy, cur[1] + dx) not in path]
            if not nxt:
                break
            prev, cur = cur, nxt[0]; path.append(cur)
        if len(path) < 3:
            continue
        dv = np.array([r - path[-1][0], c - path[-1][1]], float); dv /= np.linalg.norm(dv) + 1e-9
        r0, r1 = max(0, r - BRIDGE_PX), min(H, r + BRIDGE_PX + 1)
        c0, c1 = max(0, c - BRIDGE_PX), min(W, c + BRIDGE_PX + 1)
        cand = np.argwhere(target[r0:r1, c0:c1]) + [r0, c0]
        if not len(cand):
            continue
        vec = cand - [r, c]; dist = np.linalg.norm(vec, axis=1)
        own = set(path)
        ok = (dist >= 2) & (dist <= BRIDGE_PX)
        cosang = (vec @ dv) / np.maximum(dist, 1e-9)
        ok &= cosang >= math.cos(math.radians(CONE_DEG))
        ok &= np.array([tuple(q) not in own for q in cand])
        if not ok.any():
            continue
        k = np.argmin(np.where(ok, dist, 1e9)); tr_, tc_ = cand[k]
        steps = int(max(abs(tr_ - r), abs(tc_ - c)))
        rr = np.round(np.linspace(r, tr_, steps + 1)).astype(int); cc = np.round(np.linspace(c, tc_, steps + 1)).astype(int)
        if not valid[rr, cc].all() or prob[rr, cc].mean() < BRIDGE_P:
            continue
        out[rr, cc] = True; n += 1
    return out, n


RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]  # N NE E SE S SW W NW


def crossing_number(sk):
    """0->1 transitions around each pixel: 1 = line end, 2 = line, >=3 = junction.
    Unlike a neighbour count, staircase corners of an 8-connected skeleton give 2."""
    P = np.pad(sk, 1).astype(np.int8); H, W = sk.shape
    ring = [P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in RING]
    return sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.int8) for i in range(8))


def trace_lines(sk):
    """Trace a skeleton into polylines; every non-node pixel is used once, so
    lengths are not double counted. Nodes (ends / junctions) are shared."""
    H, W = sk.shape
    cn = crossing_number(sk)
    node = sk & ((cn == 1) | (cn >= 3) | (cn == 0))
    visited = np.zeros_like(sk)
    order = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1)]  # 4-neighbours first

    def nbrs(r, c):
        for dy, dx in order:
            y, x = r + dy, c + dx
            if 0 <= y < H and 0 <= x < W and sk[y, x]:
                yield y, x

    def walk(start, first):
        line = [start, first]
        if node[first]:
            return line
        visited[first] = True; cur = first; prev = start
        while True:
            nxt = None
            for q in nbrs(*cur):
                if q == prev or q in line[-3:]:
                    continue
                if node[q]:
                    nxt = q; break
                if not visited[q]:
                    nxt = q; break
            if nxt is None:
                return line
            line.append(nxt)
            if node[nxt]:
                return line
            visited[nxt] = True; prev, cur = cur, nxt

    lines, seen_pairs = [], set()
    for r, c in map(tuple, np.argwhere(node)):
        for q in nbrs(r, c):
            if node[q]:
                key = frozenset(((r, c), q))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key); lines.append([(r, c), q]); continue
            if not visited[q]:
                lines.append(walk((r, c), q))
    for r, c in map(tuple, np.argwhere(sk & ~node & ~visited)):  # closed loops
        if visited[r, c]:
            continue
        visited[r, c] = True
        q = next((q for q in nbrs(r, c) if not visited[q]), None)
        if q is not None:
            lines.append(walk((r, c), q))
    return [ln for ln in lines if len(ln) >= 2], cn


def prune(skel, n=5):
    """Remove side branches shorter than n px (and isolated bits < 2n px); real
    line ends are regrown along the original skeleton."""
    orig = skel.copy(); s = skel.copy()
    for _ in range(n):
        s &= neighbours_count(s) > 1
    grow = s & (neighbours_count(s) == 1)
    keep = s.copy()
    for _ in range(n):
        grow = dilate(grow, 1) & orig & ~keep
        keep |= grow
    return keep


def dilate(m, r):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0].numpy() > 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="unetpp_pre_nall_s0")
    ap.add_argument("--reuse", action="store_true", help="reuse saved *_prob.tif (skip inference)")
    args = ap.parse_args()
    run = NEP / "runs/runs" / args.run
    sp = json.loads((NEP / "splits" / f"split_{args.run.split('_')[2]}.json").read_text())
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    device = torch.device("cuda")
    model = load_model(run, device)
    out_root = NEP / f"review_{args.run}_pp"
    summary = []
    for md in sorted(NEP.glob("districts/*/*/metadata.json")):
        m = json.loads(md.read_text()); d = m["district"]
        if d not in HOLD:
            continue
        od = out_root / d; od.mkdir(parents=True, exist_ok=True)
        for ext in ("shp", "shx", "dbf", "prj", "cpg"):
            if (md.parent / f"{d}_roads.{ext}").exists():
                shutil.copy2(md.parent / f"{d}_roads.{ext}", od / f"{d}_osm_roads.{ext}")
        new_rows = []
        for p in m["parts"]:
            epsg = p["epsg"]; tag = f"{d}_{epsg}"
            x0, ytop = p["transform"]["x0"], p["transform"]["ytop"]; H, W = p["transform"]["shape"]
            refl = tifffile.imread(md.parent / f"{tag}_refl_int16.tif").reshape(6, H, W)
            cnt = tifffile.imread(md.parent / f"{tag}_counts_uint16.tif").reshape(3, H, W)
            with tifffile.TiffFile(md.parent / f"{tag}_refl_int16.tif") as tf:
                gk = tf.pages[0].tags.get(34735); gk = tuple(gk.value) if gk else None
            inside = tifffile.imread(md.parent / f"{tag}_mask_uint8.tif").reshape(H, W) > 0
            sv = cnt[0].astype(np.int64); sn = cnt[1].astype(np.int64)
            valid = inside & (refl != -32768).all(0) & ~((sn > 0.30 * sv) | (sv < 5))
            saved = od / f"{tag}_prob.tif"
            if args.reuse and saved.exists():
                p8s = tifffile.imread(saved)
                prob = np.where(valid & (p8s != 255), p8s / 254.0, -1.0).astype(np.float32)
            else:
                prob = predict(model, refl, mean, std, device)
                prob = np.where(valid, prob, -1.0).astype(np.float32)
            del refl, cnt, sv, sn
            import gc; gc.collect(); torch.cuda.empty_cache()
            # RGB (copy from the first review export if present, else build)
            src_rgb = NEP / f"review_{args.run}" / d / f"{tag}_rgb.tif"
            if src_rgb.exists():
                shutil.copy2(src_rgb, od / f"{tag}_rgb.tif")
            p8 = np.where(prob >= 0, np.round(prob * 254), 255).astype(np.uint8)
            tifffile.imwrite(od / f"{tag}_prob.tif", p8, compression="deflate", extratags=geotags(x0, ytop, 255, gk))
            mask = hysteresis(prob, valid, device)
            osm, _, _, _ = MT.road_canvases(epsg, x0, ytop, W, H)
            osm &= valid
            sk = prune(thin(mask))
            sk, n_br = bridge(sk, thin(osm), prob, valid)
            sk = prune(thin(sk))
            final = sk | (mask & dilate(sk, 1))  # bridged skeleton + original road body
            pb = np.where(valid, final.astype(np.uint8), 255).astype(np.uint8)
            tifffile.imwrite(od / f"{tag}_pred.tif", pb, compression="deflate", extratags=geotags(x0, ytop, 255, gk))
            # metrics vs OSM on the whole district (1 px tolerance)
            pr = mask & valid
            tp_p = int((pr & dilate(osm, 1)).sum()); tp_r = int((osm & dilate(pr, 1)).sum())
            # vectorise
            near_osm = dilate(osm, 2)
            skel = thin(sk)
            lines_px, cn = trace_lines(skel)
            to_ll = Transformer.from_crs(epsg, 4326, always_xy=True)
            lines, recs = [], []; dropped = 0
            for i, ln in enumerate(lines_px):
                rr = np.array([q[0] for q in ln]); cc = np.array([q[1] for q in ln])
                simp = _dp([(float(c), float(r)) for r, c in ln], 1.0)
                xs = np.array([x0 + (c + 0.5) * 10 for c, _ in simp]); ys = np.array([ytop - (r + 0.5) * 10 for _, r in simp])
                length = float(np.hypot(np.diff(xs), np.diff(ys)).sum())
                free_ends = int(cn[ln[0]] <= 1) + int(cn[ln[-1]] <= 1)
                if free_ends == 2 and length < MIN_ISO_M:
                    dropped += 1; continue
                frac = float(near_osm[rr, cc].mean()); mp = float(np.clip(prob[rr, cc], 0, 1).mean())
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
            # fragmentation: free line ends per km of predicted road
            skf = thin(final & valid); cnf = crossing_number(skf)
            ends_per_km = float((skf & (cnf == 1)).sum() / max(1e-9, skf.sum() * 10 / 1000))
            km = lambda s: sum(r["length_m"] for r in recs if r["status"] == s) / 1000
            summary.append(dict(part=tag, district=d, lines=len(recs), dropped_isolated=dropped, bridges=n_br,
                                km_matches_osm=round(km("matches_osm"), 1), km_new=round(km("new"), 1),
                                px_with_prediction=int(valid.sum()), px_in_district=int(inside.sum()),
                                tp_p=tp_p, pred_px=int(pr.sum()), tp_r=tp_r, osm_px=int(osm.sum()),
                                ends_per_km=round(ends_per_km, 2)))
            print(f"{tag}: {len(recs)} lines ({dropped} short isolated dropped, {n_br} gaps bridged), "
                  f"{km('matches_osm'):.0f} km match OSM, {km('new'):.0f} km new, "
                  f"{ends_per_km:.1f} line ends/km", flush=True)
        new_rows.sort(key=lambda r: -r["length_m"])
        if new_rows:
            with open(od / f"{d}_new_roads.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(new_rows[0])); w.writeheader(); w.writerows(new_rows)
    (out_root / "summary.json").write_text(json.dumps(dict(run=args.run, hysteresis=[HI, LO],
                                                           bridge_px=BRIDGE_PX, parts=summary), indent=1))
    print("wrote", out_root)


if __name__ == "__main__":
    main()
