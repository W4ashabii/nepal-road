"""Run one v2 export block: job -> download -> checks -> int16 convert -> metadata.

One block per invocation, so submission stays sequential and each output can be
checked before the next job. Block layout: outputs/v2/plan/blocks.json.
Recipe: configs/recipe_v2.json (window b, 6 reflectance + 3 count bands).

Accepted backend grid: the output grid origin is whatever the backend returns;
it is recorded in metadata.json and never resampled to a common grid.

Invalid pixels for reflectance (nodata -32768):
  * rows 0-1 of every block (top-edge backend artifact),
  * any pixel with a reflectance DN < -1000 or > 20000 in any band,
  * valid_count == 0.
Legitimate negative DN and bright snow inside [-1000, 20000] are kept.

Converted outputs (raw int32 kept):
  <block>_refl_int16.tif   6 bands, int16, DEFLATE predictor 2, nodata -32768
  <block>_counts_uint16.tif 3 bands, uint16, DEFLATE predictor 2, nodata 0

Usage:
    .venv/bin/python scripts/export_blocks.py --block kaski_016_062 --pause 20
    .venv/bin/python scripts/export_blocks.py --block kaski_016_063 \
        --raw outputs/v2/blocks/kaski_016_063/raw/openEO.tif
"""
import argparse
import json
import math
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from export_stage0 import BANDS, build_stack  # noqa: E402
from prepare_tiles import DEFAULT_CLASSES  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402

PLAN = ROOT / "outputs/v2/plan/blocks.json"
OUT_ROOT = ROOT / "outputs/v2/blocks"
WINDOW = ("2023-11-01", "2024-04-30")
MD = np.iinfo(np.int32).min
COUNT_BANDS = ["valid_count", "snow_count", "cloud_shadow_count"]
DISTRICT_SHP = {
    "kaski": Path.home() / "Downloads/kaski_roads/kaski_roads.shp",
    "bajhang": Path.home() / "Downloads/bajhang_roads/bajhang_roads.shp",
    "chitwan": ROOT / "data/raw/osm/chitwan_roads.shp",
}


# ----------------------------------------------------------------- plan
def load_block(block_id):
    plan = json.loads(PLAN.read_text())
    for dname, d in plan["districts"].items():
        for b in d["blocks"]:
            if b["block"] == block_id:
                return plan, dname, d, b
    raise SystemExit(f"block {block_id} not in {PLAN}")


def save_plan(plan):
    tmp = PLAN.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, indent=1))
    tmp.replace(PLAN)


# ----------------------------------------------------------------- io
def read_tif(path):
    with tifffile.TiffFile(path) as tf:
        a = tf.pages[0].asarray()
        tags = {t.name: t.value for t in tf.pages[0].tags.values()}
    if a.ndim == 2:
        a = a[None]
    elif a.shape[-1] <= 9 and a.shape[0] > 9:
        a = np.moveaxis(a, -1, 0)
    return a, tags


def band_descriptions(tags):
    xml = tags.get("GDAL_METADATA")
    if not xml:
        return None
    import re
    return re.findall(r'<Item name="DESCRIPTION"[^>]*>([^<]*)</Item>', xml)


def epsg_from_tags(tags):
    gk = tags.get("GeoKeyDirectoryTag")
    if not gk:
        return None
    for k in range(4, len(gk), 4):
        if gk[k] == 3072:
            return gk[k + 3]
    return None


def rgb_preview(a, keep, path):
    rgb = np.stack([a[2], a[1], a[0]], -1).astype(np.float64)
    ok = keep & np.isfinite(rgb).all(-1)
    if ok.sum() < 10:
        return False
    lo, hi = np.percentile(rgb[ok], (2, 98), axis=0)
    img = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    img[~ok] = 0
    Image.fromarray((img * 255).astype(np.uint8)).save(path)
    return True


# ----------------------------------------------------------------- geometry
def road_mask(district, crs, x0, ytop, W, H):
    shp = DISTRICT_SHP[district]
    _, shapes = read_shp(str(shp))
    _, recs = read_dbf(str(shp.with_suffix(".dbf")))
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    keep = set(DEFAULT_CLASSES)
    n = 0
    for s, r in zip(shapes, recs):
        if not s or not r or r.get("highway") not in keep:
            continue
        for ring in s:
            lon = np.array([p[0] for p in ring]); lat = np.array([p[1] for p in ring])
            E, N = tr.transform(lon, lat)
            cols, rows = (E - x0) / 10.0, (ytop - N) / 10.0
            if (cols.max() < -5 or cols.min() > W + 5 or
                    rows.max() < -5 or rows.min() > H + 5):
                continue
            draw.line(list(zip(cols.tolist(), rows.tolist())), fill=255,
                      width=3, joint="curve")  # buffer_px=1 -> 3 px stroke
            n += 1
    return np.asarray(canvas) > 0, n


def lat_range_of_rows(ytop, rows, zone):
    from nrt.utm import utm_to_lonlat  # noqa: E402
    n_top = ytop - rows.min() * 10
    n_bot = ytop - (rows.max() + 1) * 10
    _, lat_top = utm_to_lonlat(500000.0, n_top, zone)
    _, lat_bot = utm_to_lonlat(500000.0, n_bot, zone)
    return float(min(lat_top, lat_bot)), float(max(lat_top, lat_bot)), \
        float(n_bot), float(n_top)


# ----------------------------------------------------------------- checks
def check_raw(a, tags, b, out_dir):
    problems = []
    if np.issubdtype(a.dtype, np.floating) and np.isnan(a).any():
        problems.append(f"{int(np.isnan(a).sum())} NaN")
    scale = tags.get("ModelPixelScaleTag")
    tie = tags.get("ModelTiepointTag")
    if not scale or abs(scale[0] - 10) > 1e-9 or abs(scale[1] - 10) > 1e-9:
        problems.append(f"pixel scale {scale}")
    if not tie:
        problems.append("no tiepoint")
    if epsg_from_tags(tags) != int(b["crs"].split(":")[1]):
        problems.append(f"EPSG {epsg_from_tags(tags)} != {b['crs']}")
    if problems:
        raise SystemExit(f"{b['block']}: raw check FAILED: " + "; ".join(problems))

    x0, ytop = float(tie[3]), float(tie[4])
    H, W = a.shape[1:]
    print(f"  grid: x0 {x0:.4f} ytop {ytop:.4f}  {W}x{H} px  "
          f"phase ({(x0 % 10):.4f}, {(ytop % 10):.4f}) m  {b['crs']}")
    valid = np.where(a[6] == MD, 0, a[6])
    print(f"  valid obs median {np.median(valid):.0f} p10 "
          f"{np.percentile(valid, 10):.0f} p90 {np.percentile(valid, 90):.0f}")
    desc = band_descriptions(tags)
    if desc:
        print(f"  band names: {desc}")
        if desc[:9] != BANDS + COUNT_BANDS:
            raise SystemExit(f"{b['block']}: band names {desc} != recipe")
    else:
        print("  no band descriptions; order checked by value ranges")
    refl, counts = a[:6], a[6:]
    if (refl == MD).any():
        raise SystemExit(f"{b['block']}: int32 nodata sentinel inside reflectance")
    if counts.max() > 10_000:
        raise SystemExit(f"{b['block']}: count values out of range")
    print(f"  {'band':20s} {'min':>10s} {'median':>10s} {'max':>10s}")
    for i, name in enumerate(BANDS + COUNT_BANDS):
        x = a[i]
        print(f"  {name:20s} {x.min():10.0f} {np.median(x):10.0f} {x.max():10.0f}")

    rows01 = np.zeros((H, W), bool); rows01[:2] = True
    anom = ((refl < -1000) | (refl > 20000)).any(0)
    invalid = rows01 | anom | (valid == 0)
    print(f"  anomalies: rows0-1 {int(rows01.sum())} px, out-of-range "
          f"{int(anom.sum())} px ({int((anom & ~rows01).sum())} outside rows0-1), "
          f"valid==0 {int((valid == 0).sum())}, invalid total {int(invalid.sum())} px "
          f"({invalid.mean()*100:.2f}%)")
    rgb_preview(a, ~invalid, out_dir / "preview_rgb.png")
    return a, valid, invalid, x0, ytop, H, W


def check_seam(a, valid, invalid, road, out_dir, job_results):
    zones = set()
    if job_results and Path(job_results).exists():
        jr = json.loads(Path(job_results).read_text())
        for ln in jr.get("links", []):
            t = ln.get("title", "") or ""
            if "_T" in t:
                zones.add(t.split("_T")[-1][:2])
    if not {"44", "45"} <= zones:
        print(f"  seam: single MGRS zone set {sorted(zones)} - no cross-zone seam check")
        return None
    keep = (~invalid) & (valid > 0)

    def filled_profile(x, axis):
        p = np.nanmedian(np.where(keep, x, np.nan), axis=axis)
        idx = np.arange(len(p)); good = np.isfinite(p)
        if not good.any():
            return np.zeros_like(p)
        return np.interp(idx, idx[good], p[good])

    def smooth(x, k=5):
        k = min(k, len(x))
        return np.convolve(x, np.ones(k) / k, mode="same")

    res = {}
    for axis, name in ((1, "row"), (0, "col")):
        pb = smooth(filled_profile(a[3], axis))
        d = np.abs(np.diff(pb))
        d[:20] = 0; d[-20:] = 0  # ignore array borders / anomaly margin
        pos = int(np.argmax(d))
        step = float(pb[pos + 1] - pb[pos])
        typical = float(np.percentile(d, 90))
        pv = filled_profile(valid, axis)
        vstep = float(np.median(pv[min(len(pv) - 1, pos + 1):pos + 11]) -
                      np.median(pv[max(0, pos - 10):pos + 1]))
        if name == "col":
            roads_near = int(road[:, max(0, pos - 2):pos + 3].sum())
        else:
            roads_near = int(road[max(0, pos - 2):pos + 3, :].sum())
        res[name] = dict(pos=pos, b08_step=step, typical_step=typical,
                         ratio=abs(step) / (typical + 1e-9), valid_step=vstep,
                         road_px_near=roads_near)
        print(f"  seam {name} {pos}: B08 step {step:+.0f} DN "
              f"(p90 step {typical:.1f}, ratio {abs(step)/(typical+1e-9):.1f}), "
              f"valid step {vstep:+.1f}, road px within 2 px: {roads_near}")
    strongest = max(res.values(), key=lambda r: r["ratio"])
    print(f"  seam verdict: {'visible step' if strongest['ratio'] > 3 else 'no clear step'}"
          f" (strongest ratio {strongest['ratio']:.1f})")
    (out_dir / "seam.json").write_text(json.dumps(res, indent=1))
    return res


def _abs_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def pair_stats(ma, mb):
    """Compare two converted blocks where they overlap.

    Frozen rule (final): an overlap passes unless fewer than 95% of both-valid
    pixels are identical, mean absolute difference >= 2 DN, more than 1% of
    both-valid pixels differ by >500 DN in any band, or valid_count differs by
    more than 2. Maximum difference, per-band >500 DN counts and their location
    are reported as information only.
    """
    x0a, yta = ma["actual_x0"], ma["actual_ytop"]
    x0b, ytb = mb["actual_x0"], mb["actual_ytop"]
    Ha, Wa = ma["actual_shape"]; Hb, Wb = mb["actual_shape"]
    phase = ((x0a - x0b) % 10, (yta - ytb) % 10)
    left = max(x0a, x0b); right = min(x0a + Wa * 10, x0b + Wb * 10)
    top = min(yta, ytb); bottom = max(yta - Ha * 10, ytb - Hb * 10)
    if right <= left or top <= bottom:
        return None  # abutting edge, nothing to compare
    out = dict(a=ma["block"], b=mb["block"], phase_diff_m=list(phase),
               overlap_m=[right - left, top - bottom])
    if abs(phase[0]) > 1e-6 or abs(phase[1]) > 1e-6:
        out.update(status="phase_differs")
        return out
    A, _ = read_tif(_abs_path(ma["refl_file"]))
    B, _ = read_tif(_abs_path(mb["refl_file"]))
    Ac, _ = read_tif(_abs_path(ma["counts_file"]))
    Bc, _ = read_tif(_abs_path(mb["counts_file"]))
    ca = int(round((left - x0a) / 10)); ra = int(round((yta - top) / 10))
    cb = int(round((left - x0b) / 10)); rb = int(round((ytb - top) / 10))
    nw, nh = int((right - left) // 10), int((top - bottom) // 10)
    a = A[:, ra:ra + nh, ca:ca + nw].astype(np.int32)
    b = B[:, rb:rb + nh, cb:cb + nw].astype(np.int32)
    both = (a > -32768) & (b > -32768)
    if not both.any():
        out.update(status="no_both_valid")
        return out
    d = np.abs(a[both] - b[both])
    va = Ac[0, ra:ra + nh, ca:ca + nw].astype(np.int32)
    vb = Bc[0, rb:rb + nh, cb:cb + nw].astype(np.int32)
    vc_max = int(np.abs(va - vb).max())
    per_band = {}
    big_rows = big_cols = None
    vc_big = []
    for i, n in enumerate(BANDS):
        m = both[i]
        rr, cc = np.where(m)
        dd = np.abs(a[i][rr, cc] - b[i][rr, cc])
        big = dd > 500
        rows, cols = rr[big], cc[big]
        if big.any():
            big_rows = rows if big_rows is None else np.concatenate([big_rows, rows])
            big_cols = cols if big_cols is None else np.concatenate([big_cols, cols])
            vc_big.append(np.abs(va[rows, cols] - vb[rows, cols]))
        per_band[n] = dict(n=int(m.sum()),
                           identical=float((dd == 0).mean()) if dd.size else None,
                           mean_abs=float(dd.mean()) if dd.size else None,
                           max_abs=int(dd.max()) if dd.size else None,
                           big500_count=int(big.sum()),
                           big500_frac=float(big.mean()) if dd.size else None)
    ident = float((d == 0).mean()); mean = float(d.mean()); mx = int(d.max())
    worst_big = max(v["big500_frac"] for v in per_band.values())
    ok = (ident >= 0.95 and mean < 2.0 and vc_max <= 2 and worst_big <= 0.01)
    loc = None
    if big_rows is not None:
        vcb = np.concatenate(vc_big)
        loc = dict(bbox_rows_cols=[int(big_rows.min()), int(big_cols.min()),
                                   int(big_rows.max()), int(big_cols.max())],
                   rows=dict(min=int(big_rows.min()),
                             median=int(np.median(big_rows)),
                             max=int(big_rows.max())),
                   cols=dict(min=int(big_cols.min()),
                             median=int(np.median(big_cols)),
                             max=int(big_cols.max())),
                   valid_count_diff=dict(n=int(vcb.size),
                                         nonzero_frac=float((vcb > 0).mean()),
                                         max=int(vcb.max())))
    out.update(status="compared", n_px=int(both.sum()),
               identical_frac=ident, mean_abs=mean, max_abs=mx,
               valid_count_max_diff=vc_max,
               worst_band_gt500_frac=float(worst_big),
               gt500_location=loc, per_band=per_band, passed=bool(ok))
    return out


def check_adjacent(plan, dname, b, stats_list=None):
    """Compare the current block with all finished neighbours; return stats."""
    out = []
    for other in plan["districts"][dname]["blocks"]:
        if other["block"] == b["block"] or other.get("status") != "done":
            continue
        if not other.get("refl_file") or not other.get("actual_x0"):
            continue
        st = pair_stats(b, other)
        if st is None:
            continue
        if st["status"] == "phase_differs":
            print(f"  adjacent {other['block']}: phase diff "
                  f"({st['phase_diff_m'][0]:.3f},{st['phase_diff_m'][1]:.3f}) m, "
                  f"overlap {st['overlap_m'][0]:.0f}x{st['overlap_m'][1]:.0f} m, "
                  f"phase differs -> pixel values not directly comparable")
        elif st["status"] == "no_both_valid":
            print(f"  adjacent {other['block']}: overlap has no both-valid px")
        else:
            print(f"  adjacent {other['block']}: overlap {st['overlap_m'][0]:.0f}x"
                  f"{st['overlap_m'][1]:.0f} m, {st['n_px']} both-valid samples, "
                  f"identical {st['identical_frac']*100:.2f}%, mean {st['mean_abs']:.3f}, "
                  f"max {st['max_abs']} DN, worst band >500 DN "
                  f"{st['worst_band_gt500_frac']*100:.3f}%, valid_count max diff "
                  f"{st['valid_count_max_diff']} -> {'PASS' if st['passed'] else 'FAIL'}")
        out.append(st)
        if st.get("status") == "compared" and not st["passed"]:
            raise SystemExit(f"{b['block']}: overlap fails the relaxed rule vs "
                             f"{other['block']}")
    return out


# ----------------------------------------------------------------- convert
def write_tif(path, arr, b, nodata):
    extratags = [
        # (multi-band arrays are written as SamplesPerPixel bands in
        # separate planes: int16 and uint16 files cannot share one dtype)
        (33550, "d", 3, (10.0, 10.0, 0.0), False),
        (33922, "d", 6, (0.0, 0.0, 0.0, float(b["actual_x0"]),
                         float(b["actual_ytop"]), 0.0), False),
        (42113, "s", 0, str(nodata), False),
    ]
    if b.get("geokeys"):
        gk = tuple(b["geokeys"])
        extratags.append((34735, "H", len(gk), gk, False))
    tifffile.imwrite(path, arr, photometric="minisblack", planarconfig="separate",
                     compression="deflate", predictor=2, extratags=extratags)


def convert_and_verify(a, invalid, b, out_dir):
    refl = a[:6]
    ok = ~invalid
    lo, hi = int(refl[:, ok].min()), int(refl[:, ok].max())
    if lo < -32767 or hi > 32767:
        raise SystemExit(f"{b['block']}: kept reflectance {lo}..{hi} does not fit int16")
    refl16 = refl.astype(np.int16)
    refl16[:, invalid] = -32768
    counts = a[6:9].astype(np.int64)
    counts[counts == MD] = 0
    if (counts < 0).any() or counts.max() > 65535:
        raise SystemExit(f"{b['block']}: count band out of uint16 range")
    counts16 = counts.astype(np.uint16)

    refl_path = out_dir / f"{b['block']}_refl_int16.tif"
    counts_path = out_dir / f"{b['block']}_counts_uint16.tif"
    write_tif(refl_path, refl16, b, -32768)
    write_tif(counts_path, counts16, b, 0)

    r, _ = read_tif(refl_path)
    c, _ = read_tif(counts_path)
    H, W = a.shape[1:]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, H * W, size=min(50_000, H * W))
    inv = invalid.ravel()[idx]
    diffs = []
    for i in range(6):
        raw = a[i].ravel()[idx].astype(np.int64)
        exp = np.where(inv, -32768, raw)
        diffs.append(int(np.abs(r[i].ravel()[idx].astype(np.int64) - exp).max()))
    for i in range(3):
        raw = a[6 + i].ravel()[idx].astype(np.int64)
        exp = np.where(raw == MD, 0, raw)
        diffs.append(int(np.abs(c[i].ravel()[idx].astype(np.int64) - exp).max()))
    if max(diffs):
        raise SystemExit(f"{b['block']}: converted values differ, max diff {diffs}")
    print(f"  int16/uint16 check: 50k sampled px per band, max abs diff 0; "
          f"refl {refl_path.stat().st_size/1e6:.1f} MB, "
          f"counts {counts_path.stat().st_size/1e6:.1f} MB")
    return refl_path, counts_path


# ----------------------------------------------------------------- job
def start_with_one_429_retry(job):
    from openeo.rest import OpenEoApiPlainError
    for attempt in (1, 2):
        try:
            job.start_and_wait(max_poll_interval=60)
            return
        except OpenEoApiPlainError as e:
            if getattr(e, "http_status_code", None) == 429 and attempt == 1:
                print("  429 Too Many Requests: waiting 30 s, one resubmit")
                time.sleep(30)
                continue
            raise


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", default=None)
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--raw", default=None,
                    help="process an existing raw download instead of submitting")
    ap.add_argument("--adjacency-only", default=None,
                    help="district: compare all finished block pairs and exit")
    ap.add_argument("--record-adjacency", action="store_true",
                    help="write pair stats into metadata.json (adjacency-only)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args()

    if args.adjacency_only:
        plan = json.loads(PLAN.read_text())
        blocks = [b for b in plan["districts"][args.adjacency_only]["blocks"]
                  if b.get("status") == "done" and b.get("refl_file")]
        by_id = {b["block"]: b for b in blocks}
        metas = {b["block"]: json.loads((ROOT / Path(b["refl_file"]).parent /
                                        "metadata.json").read_text()) for b in blocks}
        for i in range(len(blocks)):
            for j in range(i + 1, len(blocks)):
                st = pair_stats(blocks[i], blocks[j])
                if st is None:
                    print(f"{blocks[i]['block']} / {blocks[j]['block']}: abutting, no overlap")
                    continue
                if st["status"] == "phase_differs":
                    print(f"{blocks[i]['block']} / {blocks[j]['block']}: phase differs "
                          f"({st['phase_diff_m'][0]:.3f},{st['phase_diff_m'][1]:.3f}) m, "
                          f"overlap {st['overlap_m'][0]:.0f}x{st['overlap_m'][1]:.0f} m")
                elif st["status"] == "no_both_valid":
                    print(f"{blocks[i]['block']} / {blocks[j]['block']}: no both-valid px")
                else:
                    print(f"{blocks[i]['block']} / {blocks[j]['block']}: overlap "
                          f"{st['overlap_m'][0]:.0f}x{st['overlap_m'][1]:.0f} m, "
                          f"identical {st['identical_frac']*100:.2f}%, mean "
                          f"{st['mean_abs']:.3f} DN, max {st['max_abs']} DN, valid_count "
                          f"max diff {st['valid_count_max_diff']} -> "
                          f"{'PASS' if st['passed'] else 'FAIL'}")
                if args.record_adjacency:
                    for name in (st["a"], st["b"]):
                        mp = ROOT / Path(by_id[name]["refl_file"]).parent / "metadata.json"
                        m = json.loads(mp.read_text())
                        adj = [x for x in m.get("adjacency", [])
                               if not (x["a"] == st["a"] and x["b"] == st["b"])]
                        adj.append(st)
                        m["adjacency"] = adj
                        mp.write_text(json.dumps(m, indent=1))
        return

    if not args.block:
        ap.error("--block is required unless --adjacency-only is used")
    plan, dname, dcfg, b = load_block(args.block)
    allowed = (("pending", None, "blocked_grid_check", "done_adjacency_review",
                "done_adjacency_fail") if args.raw else ("pending", None))
    if b.get("status") not in allowed:
        raise SystemExit(f"{args.block} status is {b.get('status')}; refusing to rerun")
    out_dir = Path(args.out_root) / args.block
    out_dir.mkdir(parents=True, exist_ok=True)

    costs = b.get("real_credits")
    job_id = b.get("job_id")
    dt_job = None
    if args.raw:
        raw_tif = Path(args.raw).resolve()
        if not raw_tif.exists():
            raise SystemExit(f"{raw_tif} missing")
        job_results = raw_tif.parent / "job-results.json"
        print(f"[{args.block}] reusing {raw_tif} (job {job_id}, credits {costs})")
    else:
        import openeo
        c = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
        stack = build_stack(c, b["e0"], b["n0"], b["e1"], b["n1"],
                            b["crs"].split(":")[1], *WINDOW, max_cloud=60)
        result = stack.save_result(format="GTiff", options={
            "compression": "deflate", "predictor": 2, "ZLEVEL": 6})
        (out_dir / "graph.json").write_text(json.dumps(result.flat_graph(), indent=1))
        if args.pause:
            time.sleep(args.pause)
        b["status"] = "running"; b["started"] = date.today().isoformat()
        save_plan(plan)
        t0 = time.time()
        job = c.create_job(result, title=f"v2 {args.block}")
        job_id = job.job_id
        print(f"[{args.block}] job id: {job_id}  ({b['billed_km2']:.1f} km2)")
        try:
            start_with_one_429_retry(job)
        except Exception as e:
            (out_dir / "failure.json").write_text(json.dumps(job.describe(), indent=1))
            if job.status() == "created":
                job.delete()
                print("  deleted the created-but-not-started job")
            b["status"] = "failed"; save_plan(plan)
            raise SystemExit(f"{args.block}: job did not start: {e}")
        dt_job = time.time() - t0
        desc = job.describe()
        costs = desc.get("costs")
        if desc.get("status") != "finished":
            (out_dir / "failure.json").write_text(json.dumps(
                {"describe": desc, "logs": job.logs()}, indent=1))
            b["status"] = "failed"; b["job_id"] = job_id; save_plan(plan)
            raise SystemExit(f"{args.block}: job {job_id} ended "
                             f"{desc.get('status')}, not resubmitting")
        print(f"  finished in {dt_job/60:.1f} min, real credits {costs}")
        raw_dir = out_dir / "raw"
        files = job.get_results().download_files(target=raw_dir)
        raw_tif = sorted(raw_dir.glob("*.tif"))[0]
        job_results = raw_dir / "job-results.json"
        print("  downloaded " + ", ".join(
            f"{Path(f).name} {Path(f).stat().st_size/1e6:.1f} MB" for f in files))

    a, tags = read_tif(raw_tif)
    a, valid, invalid, x0, ytop, H, W = check_raw(a, tags, b, out_dir)
    b.update(actual_x0=x0, actual_ytop=ytop, actual_shape=[H, W],
             geokeys=list(tags["GeoKeyDirectoryTag"]) if "GeoKeyDirectoryTag" in tags else None)

    snow = np.where(a[7] == MD, 0, a[7]).astype(np.float64)
    excluded = (snow > 0.30 * valid) | (valid < 5)
    road, n_lines = road_mask(dname, b["crs"], x0, ytop, W, H)
    road_px = int(road.sum()); road_excl = int((road & excluded).sum())
    rows_excl = np.where(excluded.any(1))[0]
    lat_lo = lat_hi = n_lo = n_hi = None
    if len(rows_excl):
        zone = int(b["crs"].split(":")[1][-2:])
        lat_lo, lat_hi, n_lo, n_hi = lat_range_of_rows(ytop, rows_excl, zone)
    print(f"  snow exclusion: {excluded.mean()*100:.2f}% of block; "
          f"OSM road px {road_px} ({n_lines} lines), excluded "
          f"{(road_excl/road_px*100 if road_px else float('nan')):.2f}%")
    if len(rows_excl):
        print(f"    exclusion rows {rows_excl.min()}..{rows_excl.max()} -> "
              f"N {n_lo:.0f}..{n_hi:.0f} m, lat {lat_lo:.4f}..{lat_hi:.4f}")
    seam = check_seam(a, valid, invalid, road, out_dir, job_results)

    refl_path, counts_path = convert_and_verify(a, invalid, b, out_dir)
    b["refl_file"] = str(refl_path.relative_to(ROOT))
    b["counts_file"] = str(counts_path.relative_to(ROOT))
    adjacency = check_adjacent(plan, dname, b)

    meta = dict(
        block=args.block, district=dname, window=list(WINDOW),
        bands=BANDS + COUNT_BANDS,
        band_order="B02,B03,B04,B08,B11,B12,valid_count,snow_count,cloud_shadow_count",
        scaling="reflectance DN 0-10000 (divide by 10000); counts are observations",
        nodata=dict(reflectance=-32768, count=0),
        nodata_note="refl int16 nodata -32768; counts uint16 nodata 0",
        crs=b["crs"],
        transform=dict(x0=x0, ytop=ytop, pixel=10.0, shape=[H, W]),
        grid_phase_m=[x0 % 10, ytop % 10],
        grid_note="accepted backend grid; not resampled to the planned 10 m origin",
        planned_extent=[b["e0"], b["n0"], b["e1"], b["n1"]],
        actual_extent=[x0, ytop - H * 10, x0 + W * 10, ytop],
        billed_km2=b["billed_km2"], district_km2=b["district_km2"],
        estimate_credits=b["credits"], real_credits=costs,
        job_id=job_id, export_date=date.today().isoformat(),
        job_seconds=round(dt_job, 1) if dt_job else None,
        merged_from=b.get("merged_from", []),
        raw_file=str(raw_tif.relative_to(ROOT)),
        raw_bytes=raw_tif.stat().st_size,
        refl_file=str(refl_path.relative_to(ROOT)),
        refl_bytes=refl_path.stat().st_size,
        counts_file=str(counts_path.relative_to(ROOT)),
        counts_bytes=counts_path.stat().st_size,
        invalid=dict(total_px=int(invalid.sum()),
                     total_share=float(invalid.mean()),
                     rows01_px=int((H * 2) * W),
                     out_of_range_px=int((((a[:6] < -1000) | (a[:6] > 20000)).any(0)).sum()),
                     valid_zero_px=int((valid == 0).sum())),
        snow=dict(excluded_share=float(excluded.mean()),
                  road_px=road_px, road_excluded_px=road_excl,
                  road_excluded_share=float(road_excl / road_px) if road_px else None,
                  lat_range=[lat_lo, lat_hi], northing_range=[n_lo, n_hi]),
        seam=seam,
        adjacency=adjacency,
        valid_median=float(np.median(valid)), valid_p10=float(np.percentile(valid, 10)),
        checks="grid accepted; anomaly mask applied; int16 sample diff 0",
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
    shutil.copy2(ROOT / "configs/recipe_v2.json", out_dir / "recipe_v2.json")

    b.update(status="done", job_id=job_id, real_credits=costs,
             raw_file=meta["raw_file"], refl_file=meta["refl_file"],
             counts_file=meta["counts_file"], completed=date.today().isoformat(),
             invalid_share=meta["invalid"]["total_share"],
             snow_excluded_share=meta["snow"]["excluded_share"],
             road_excluded_share=meta["snow"]["road_excluded_share"])
    save_plan(plan)
    if costs is not None and costs > 50:
        raise SystemExit(f"  COST > 50 credits ({costs}); stopping per budget rule")
    print(f"[{args.block}] done: {meta['refl_file']} + {meta['counts_file']} "
          f"(raw kept)")


if __name__ == "__main__":
    main()
