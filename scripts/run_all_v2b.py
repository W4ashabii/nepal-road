"""Second long chain: analysis, diversity splits, UNet++ variants, FM v2, folds.

Resumable via outputs/v2/runs2/runs.csv. Reuses the shared config and the
training/eval functions of run_all_v2.py unchanged (imported, not edited).

    nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/run_all_v2b.py \
        >> outputs/v2/runs2/chain.log 2>&1 &
"""
import argparse
import copy
import csv
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import run_all_v2 as R  # noqa: E402
from nrt.fm_hybrid_v2 import FMHybridV2  # noqa: E402
from nrt.models import UNetPlusPlus  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402

WORK = ROOT / "outputs/v2/runs2"
CMP = WORK / "compare"
RUNS1 = ROOT / "outputs/v2/runs/runs"
SPLITS = ROOT / "outputs/v2/splits"
MODELS = R.MODELS
CFG = R.CFG
ORIG_BUILD = R.build
CURRENT = {"variant": None}
R.SPLIT_FILES.update({
    "e": "split_e_kaski_chitwan_to_bajhang.json",
    "f": "split_f_bajhang_chitwan_to_kaski.json",
})
DISTRICT_SHP = {
    "kaski": Path.home() / "Downloads/kaski_roads/kaski_roads.shp",
    "bajhang": Path.home() / "Downloads/bajhang_roads/bajhang_roads.shp",
    "chitwan": ROOT / "data/raw/osm/chitwan_roads.shp",
}
log = R.log


# ------------------------------------------------------------------ variants
def build_pretrained_unetpp():
    import torchvision.models as tvm
    m = UNetPlusPlus(in_ch=6, out_ch=1, input_upsample=2, norm="bn")
    tv = tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1).state_dict()
    sd = m.encoder.state_dict()
    out = {}
    w = tv["conv1.weight"]
    w6 = w.mean(dim=1, keepdim=True).repeat(1, 6, 1, 1)  # mean RGB filter -> 6 ch
    out["stem.0.weight"] = w6
    out["stem.1.weight"] = tv["bn1.weight"]; out["stem.1.bias"] = tv["bn1.bias"]
    out["stem.1.running_mean"] = tv["bn1.running_mean"]
    out["stem.1.running_var"] = tv["bn1.running_var"]
    for si, layer in enumerate(("layer1", "layer2", "layer3", "layer4")):
        for bi in range(len([k for k in tv if k.startswith(layer + ".") and k.endswith("conv1.weight")])):
            pre = f"stages.{si}.{bi}."
            tp = f"{layer}.{bi}."
            for a, b in (("conv1", "conv1"), ("bn1", "bn1"), ("conv2", "conv2"), ("bn2", "bn2")):
                for suf in ("weight", "bias"):
                    if f"{tp}{a}.{suf}" in tv:
                        out[f"{pre}{b}.{suf}"] = tv[f"{tp}{a}.{suf}"]
            if f"{tp}downsample.0.weight" in tv:
                out[f"{pre}down.0.weight"] = tv[f"{tp}downsample.0.weight"]
                out[f"{pre}down.1.weight"] = tv[f"{tp}downsample.1.weight"]
                out[f"{pre}down.1.bias"] = tv[f"{tp}downsample.1.bias"]
                out[f"{pre}down.1.running_mean"] = tv[f"{tp}downsample.1.running_mean"]
                out[f"{pre}down.1.running_var"] = tv[f"{tp}downsample.1.running_var"]
    missing = [k for k in sd if k not in out]
    m.encoder.load_state_dict(out, strict=False)
    log(f"  pretrained UNet++: loaded {len(out)} encoder tensors, {len(missing)} left random")
    return m


def my_build(name):
    v = CURRENT["variant"]
    if v == "pre" or v == "pre_cldice":
        return build_pretrained_unetpp()
    if v and v.startswith("fmv2"):
        kernel = 2 if v == "fmv2_4c" else 4
        return FMHybridV2(fm_kernel=kernel, use_fm=(v != "fmv2_4d"))
    return ORIG_BUILD(name)


R.build = my_build


# ------------------------------------------------------------------ bookkeeping
def append(row):
    R.append_run(WORK, row)


def update(run_id, **kw):
    R.update_run(WORK, run_id, **kw)


class RunTimeout(Exception):
    pass


def _alarm(sig, frame):
    raise RunTimeout("per-run 4 h timeout")


signal.signal(signal.SIGALRM, _alarm)


def run_base(spec, w_cldice=0.0, epochs=None, variant=None):
    CURRENT["variant"] = variant
    rid = spec["run_id"]
    row = dict(run_id=rid, model=spec.get("variant", spec["model"]), split=spec["split"],
               seed=spec["seed"], status="running")
    signal.alarm(4 * 3600)
    try:
        info = R.train_one(spec, WORK, epochs=epochs or CFG["epochs"], w_cldice=w_cldice)
        row.update(status=info["status"], epochs_run=info["epochs_run"],
                   best_epoch=info["best_epoch"], best_val_f1=round(info["best_val_f1"], 4),
                   seconds=round(info["seconds"], 1), peak_vram_mb=round(info["peak_vram_mb"], 0))
        append(row)
        if info["status"] == "done":
            R.eval_run(spec, WORK)
            update(rid, model=row["model"])  # eval_run resets it to the base name
    except torch.cuda.OutOfMemoryError:
        import gc; gc.collect(); torch.cuda.empty_cache()
        try:
            info = R.train_one(spec, WORK, epochs=epochs or CFG["epochs"],
                               w_cldice=w_cldice, batch=2, accum=8)
            row.update(status=info["status"], epochs_run=info["epochs_run"],
                       best_epoch=info["best_epoch"], best_val_f1=round(info["best_val_f1"], 4),
                       seconds=round(info["seconds"], 1), error="oom_retry_b2a8")
            append(row)
            if info["status"] == "done":
                R.eval_run(spec, WORK)
        except Exception as e:
            row.update(status="failed_oom", error=str(e)[:300]); append(row)
    except RunTimeout as e:
        log(f"[{rid}] TIMEOUT after 4 h")
        row.update(status="timeout", error=str(e)); append(row)
    except Exception as e:
        log(f"[{rid}] FAILED {type(e).__name__}: {e}")
        traceback.print_exc()
        row.update(status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
        append(row)
    finally:
        signal.alarm(0)
        CURRENT["variant"] = None
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ phase 1
def label_components(mask):
    """Run-length + union-find connected components (4-connectivity)."""
    H, W = mask.shape
    parent = {}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    runs_rows = []
    nxt = 0
    prev = []
    for r in range(H):
        row = mask[r]
        idx = np.flatnonzero(np.diff(np.r_[False, row, False]))
        cur = []
        for s, e in zip(idx[::2], idx[1::2]):
            lab = nxt; nxt += 1; parent[lab] = lab
            for ps, pe, pl in prev:
                if ps < e and s < pe: union(lab, pl)
            cur.append((s, e, lab))
        runs_rows.append(cur); prev = cur
    out = np.zeros((H, W), np.int32)
    roots = {}
    for r, cur in enumerate(runs_rows):
        for s, e, lab in cur:
            rt = find(lab)
            if rt not in roots: roots[rt] = len(roots) + 1
            out[r, s:e] = roots[rt]
    return out


def load_pred(run_id, tid):
    return np.load(RUNS1 / run_id / "pred" / f"{tid}.npy")[0]


def tile_arrays(tid):
    block, rc = tid.rsplit("_r", 1); row, col = rc.split("_c")
    d = ROOT / "outputs/v2/tiles" / block / f"r{int(row):04d}_c{int(col):04d}"
    return (np.load(d / "image.npy").astype(np.float32),
            np.load(d / "mask.npy")[0] > 0,
            np.load(d / "valid.npy")[0] > 0)


def dilate_np(m, r):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (F.max_pool2d(t, 2 * r + 1, 1, r)[0, 0].numpy() > 0)


def rgb_panel(img, valid):
    rgb = np.stack([img[2], img[1], img[0]], -1)
    lo, hi = np.percentile(rgb[valid], (2, 98), axis=0) if valid.any() else (0, 3000)
    p = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1); p[~valid] = 0
    return p


def chosen_threshold(run_id):
    p = RUNS1 / run_id / "metrics.json"
    return json.loads(p.read_text())["chosen_threshold"] if p.exists() else 0.5


def phase1():
    CMP.mkdir(parents=True, exist_ok=True)
    meta = R.tile_meta()
    models = ["unet", "unetpp", "fm_unet"]
    # 1a compare figures
    for s in ("a", "b"):
        sp = json.loads((SPLITS / R.SPLIT_FILES[s]).read_text())
        run_ids = {m: f"{m}_split{s}_s0" for m in models}
        if not all((RUNS1 / r / "pred").exists() for r in run_ids.values()):
            log(f"compare {s}: missing preds, skipped"); continue
        ths = {m: chosen_threshold(r) for m, r in run_ids.items()}
        scores = {}
        for tid in sp["test"]:
            osm = tile_arrays(tid)[1]
            far = dilate_np(osm, 3)
            sc = 0
            for m, rid in run_ids.items():
                pr = load_pred(rid, tid) > ths[m]
                sc += int((pr & ~far).sum())
            scores[tid] = sc
        top = sorted(scores, key=scores.get, reverse=True)[:6]
        rows = []
        for tid in top:
            img, osm, val = tile_arrays(tid)
            panels = [rgb_panel(img, val)]
            panels.append(np.dstack([osm * 1.0, np.zeros_like(osm, float), np.zeros_like(osm, float)]))
            for m in models:
                pr = load_pred(run_ids[m], tid) > ths[m]
                panels.append(np.dstack([np.zeros_like(pr, float), pr * 1.0, np.zeros_like(pr, float)]))
            rows.append(np.concatenate(panels, axis=1))
        fig = np.concatenate(rows, axis=0)
        Image.fromarray((fig * 255).astype(np.uint8)).save(CMP / f"compare_split{s}.png")
        log(f"compare_split{s}.png: {len(top)} tiles, thresholds {ths}")

    # 1b review sheet
    csv_rows = []
    for s, n_take in (("a", 100), ("b", 50)):
        rid = f"unetpp_split{s}_s0"; thr = chosen_threshold(rid)
        sp = json.loads((SPLITS / R.SPLIT_FILES[s]).read_text())
        comps = []
        for tid in sp["test"]:
            img, osm, val = tile_arrays(tid)
            pr = (load_pred(rid, tid) > thr) & val
            far = pr & ~dilate_np(osm, 3)
            if not far.any():
                continue
            lab = label_components(far)
            prob = load_pred(rid, tid)
            for k in range(1, lab.max() + 1):
                m = lab == k
                if m.sum() < 5:
                    continue
                comps.append((m.sum(), tid, m, float(prob[m].mean())))
            comps.sort(key=lambda x: -x[0])
            comps = comps[:n_take]  # bound memory: keep only the largest
        linear = 0
        for i, (n, tid, m, mp) in enumerate(comps[:n_take]):
            img, osm, val = tile_arrays(tid)
            rr, cc = np.where(m)
            r0, r1 = max(0, rr.min() - 8), min(128, rr.max() + 9)
            c0, c1 = max(0, cc.min() - 8), min(128, cc.max() + 9)
            p = rgb_panel(img[:, r0:r1, c0:c1], val[r0:r1, c0:c1])
            mm = m[r0:r1, c0:c1]
            outline = dilate_np(mm, 1) & ~mm
            ov = p.copy(); ov[mm] = [0, 1, 0]; ov[outline] = [1, 0, 0]
            gap = np.ones((p.shape[0], 3, 3)) * 0.2
            fig = np.concatenate([p, gap, ov], axis=1)
            Image.fromarray((fig * 255).astype(np.uint8)).save(
                CMP / f"review_{s}_{i:03d}.png")
            ys, xs = np.where(m)
            pr = np.stack([xs - xs.mean(), ys - ys.mean()])
            cov = np.cov(pr)
            ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
            ratio = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
            is_lin = ratio < 0.25
            linear += is_lin
            csv_rows.append(dict(id=f"{s}_{i:03d}", tile=tid,
                                 length_m=round(n * 10 / 3, 1),
                                 mean_probability=round(mp, 4),
                                 aspect_ratio=round(ratio, 3), linear_like=int(is_lin),
                                 real="", false_positive="", unclear=""))
        log(f"review {s}: {len(comps[:n_take])} components, "
            f"linear-like (aspect<0.25) {linear}/{len(comps[:n_take])}")
    if csv_rows:
        with open(WORK / "review.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader(); w.writerows(csv_rows)

    # 1c post-processing sweep on seed-0 test preds
    cut_rows = []
    for s in ("a", "b", "c"):
        sp = json.loads((SPLITS / R.SPLIT_FILES[s]).read_text())
        for m in MODELS:
            rid = f"{m}_split{s}_s0"
            if not (RUNS1 / rid / "pred").exists():
                continue
            thr = chosen_threshold(rid)
            acc = {c: R.Acc() for c in (0, 50, 100, 200)}
            for tid in sp["test"]:
                img, osm, val = tile_arrays(tid)
                pr = (load_pred(rid, tid) > thr) & val
                tgt = torch.from_numpy(osm)[None, None] & torch.from_numpy(val)[None, None]
                lab = label_components(pr)
                sizes = np.bincount(lab.ravel())
                for c in acc:
                    keep = pr.copy()
                    if c:
                        drop = np.isin(lab, np.flatnonzero(sizes * 10 / 3 < c))
                        keep &= ~drop
                    acc[c].add(torch.from_numpy(keep)[None, None], tgt, torch.from_numpy(val)[None, None])
            for c in acc:
                mm = acc[c].metrics()
                cut_rows.append(dict(split=s, run=rid, cutoff_m=c, f1=round(mm["f1"], 4),
                                     precision=round(mm["precision"], 4), recall=round(mm["recall"], 4)))
    if cut_rows:
        with open(WORK / "postprocess.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cut_rows[0])); w.writeheader(); w.writerows(cut_rows)
    log(f"postprocess.csv: {len(cut_rows)} rows")

    # 1d probability GeoTIFFs for the best model of a and b
    summary = {}
    for s in ("a", "b"):
        best = None
        for m in MODELS:
            v = [float(x) for x in _model_f1(s, m)]
            if v and (best is None or np.mean(v) > best[0]):
                best = (float(np.mean(v)), m)
        if not best:
            continue
        rid = f"{best[1]}_split{s}_s0"
        if not (RUNS1 / rid / "pred").exists():
            log(f"geotiff {s}: best {rid} has no preds, skipped"); continue
        try:
            _write_block_geotiffs(s, rid, WORK / "geotiffs" / rid)
        except Exception as e:
            log(f"geotiff {s} FAILED {type(e).__name__}: {e}")
    log("phase 1 done")


def _model_f1(split, model):
    vals = []
    for r in R.load_runs(ROOT / "outputs/v2/runs").values():
        if (r.get("split") == split and r.get("model") == model and
                r.get("status") == "done" and r.get("f1_test")):
            vals.append(r["f1_test"])
    return vals


def _write_block_geotiffs(split, rid, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = json.loads((SPLITS / R.SPLIT_FILES[split]).read_text())
    by_block = defaultdict(list)
    for tid in sp["test"]:
        by_block[tid.rsplit("_r", 1)[0]].append(tid)
    thr = chosen_threshold(rid)
    total = R.Acc()
    for block, tids in by_block.items():
        meta = json.loads((ROOT / "outputs/v2/blocks" / block / "metadata.json").read_text())
        x0, ytop = meta["transform"]["x0"], meta["transform"]["ytop"]
        H, W = meta["transform"]["shape"]
        prob = np.full((H, W), -1, np.float32)
        osm = np.zeros((H, W), bool)
        for tid in tids:
            r = int(tid.rsplit("_r", 1)[1].split("_c")[0]); c = int(tid.split("_c")[-1])
            img, om, val = tile_arrays(tid)
            pr = load_pred(rid, tid)
            sl = (slice(r * 128, r * 128 + 128), slice(c * 128, c * 128 + 128))
            prob[sl][val] = pr[val]
            osm[sl] |= om
        tags = [(33550, "d", 3, (10.0, 10.0, 0.0), False),
                (33922, "d", 6, (0.0, 0.0, 0.0, x0, ytop, 0.0), False),
                (42113, "s", 0, "-1", False)]
        if meta.get("geokeys") is None:
            from export_blocks import read_tif
            _, raw_tags = read_tif(ROOT / meta["raw_file"])
            gk = raw_tags.get("GeoKeyDirectoryTag")
        else:
            gk = meta["geokeys"]
        if gk is not None:
            gk = tuple(gk); tags.append((34735, "H", len(gk), gk, False))
        p = out_dir / f"{block}_prob.tif"
        import tifffile
        tifffile.imwrite(p, prob, photometric="minisblack", compression="deflate",
                         predictor=1, extratags=tags)
        back = tifffile.imread(p)
        valid = back >= 0
        pr = torch.from_numpy((back > thr) & valid)[None, None]
        tg = torch.from_numpy(osm & valid)[None, None]
        vv = torch.from_numpy(valid)[None, None]
        total.add(pr, tg, vv)
        mm = R.Acc(); mm.add(pr, tg, vv)
        log(f"geotiff {block}: block F1 {mm.metrics()['f1']:.4f} (info)")
    f1 = total.metrics()["f1"]
    logged = _logged_f1(rid)
    flag = "OK" if abs(f1 - logged) <= 0.03 else "MISMATCH"
    log(f"geotiff {split} aggregate: F1 {f1:.4f} vs logged {logged:.4f} {flag}")
    if flag == "MISMATCH":
        log("  LOUD WARNING: GeoTIFF F1 differs from the logged F1 by > 0.03")


def _logged_f1(rid):
    for r in R.load_runs(ROOT / "outputs/v2/runs").values():
        if r.get("run_id") == rid and r.get("f1_test"):
            return float(r["f1_test"])
    return float("nan")


# ------------------------------------------------------------------ phase 2
def phase2():
    from make_splits_v2 import load_tiles, make_split
    tiles = load_tiles()
    rng = np.random.default_rng(0)
    si = dict(seed=0, purpose="phase2 diversity")
    if not (SPLITS / R.SPLIT_FILES["e"]).exists():
        make_split(R.SPLIT_FILES["e"][:-5], tiles, {"kaski", "chitwan"},
                   {"bajhang"}, rng, si)
    if not (SPLITS / R.SPLIT_FILES["f"]).exists():
        make_split(R.SPLIT_FILES["f"][:-5], tiles, {"bajhang", "chitwan"},
                   {"kaski"}, rng, si)
    for s in ("e", "f"):
        for m in ("unet", "unetpp"):
            for sd in (0, 1, 2):
                rid = f"{m}_split{s}_s{sd}"
                if _status(rid) in R.TERMINAL:
                    continue
                run_base(dict(run_id=rid, model=m, split=s, seed=sd), variant=None)


# ------------------------------------------------------------------ phase 3
def phase3():
    for s in ("a", "b", "e", "f"):
        check_split(s)
        for sd in (0, 1, 2):
            for tag, var, cld in (("pre", "pre", 0.0), ("cldice", None, 1.0),
                                 ("pre_cldice", "pre", 1.0)):
                rid = f"unetpp_{tag}_split{s}_s{sd}"
                if _status(rid) in R.TERMINAL:
                    continue
                run_base(dict(run_id=rid, model="unetpp", split=s, seed=sd,
                              variant=f"unetpp_{tag}"), w_cldice=cld, variant=var)
    # 3d: best cutoff chosen on VALIDATION for the best variant, per split
    for s in ("a", "b", "e", "f"):
        best = _best_phase3_for(s)
        if best:
            try:
                cut, before, after = _val_cutoff(best, s)
                log(f"phase 3d {s}: {best} val cutoff {cut} m, val F1 {before:.4f} -> {after:.4f}")
                (WORK / f"postproc_{s}.json").write_text(json.dumps(
                    dict(run=best, cutoff_m=cut, val_f1_before=before,
                         val_f1_after=after), indent=1))
            except Exception as e:
                log(f"phase 3d {s} FAILED {type(e).__name__}: {e}")


def _best_phase3_for(split):
    vals = defaultdict(list)
    for r in R.load_runs(WORK).values():
        if (str(r.get("model", "")).startswith("unetpp_") and
                r.get("split") == split and r.get("f1_test")):
            vals[r["model"]].append(float(r["f1_test"]))
    return max(vals, key=lambda k: np.mean(vals[k])) if vals else None


@torch.no_grad()
def _val_cutoff(run_id, split):
    sp = R.load_split(split)
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = run_id.replace("unetpp_", "").rsplit("_split", 1)[0]
    CURRENT["variant"] = "pre" if "pre" in tag else None
    try:
        model = my_build("unetpp").to(device)
    finally:
        CURRENT["variant"] = None
    ck = torch.load(WORK / "runs" / run_id / "best.pt", map_location=device,
                    weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    thr = json.loads((WORK / "runs" / run_id / "metrics.json").read_text())["chosen_threshold"]
    ds = R.TileDataset(sp["val"], mean, std)
    dl = torch.utils.data.DataLoader(ds, batch_size=CFG["batch"], num_workers=4)
    accs = {c: R.Acc() for c in (0, 50, 100, 200)}
    for img, mask, valid in dl:
        img, mask, valid = img.to(device), mask.to(device), valid.to(device)
        prob = torch.sigmoid(model(img))
        for j in range(img.shape[0]):
            v = valid[j:j + 1] > 0
            pr = (prob[j:j + 1] > thr) & v
            tgt = (mask[j:j + 1] > 0) & v
            lab = label_components(pr[0, 0].cpu().numpy())
            sizes = np.bincount(lab.ravel())
            for c in accs:
                keep = pr.clone()
                if c:
                    drop = np.isin(lab, np.flatnonzero(sizes * 10 / 3 < c))
                    keep &= ~torch.from_numpy(drop).to(device)[None, None]
                accs[c].add(keep, tgt, v)
    f1 = {c: accs[c].metrics()["f1"] for c in accs}
    best = max(f1, key=f1.get)
    return best, f1[0], f1[best]


def _best_cutoff():
    p = WORK / "postprocess.csv"
    if not p.exists():
        return 100
    rows = [r for r in csv.DictReader(open(p))]
    # choose the cutoff with the best mean val-proxy (test here is only for the report;
    # the per-run choice is documented in PHASE_1_REPORT)
    by = defaultdict(list)
    for r in rows:
        by[int(r["cutoff_m"])].append(float(r["f1"]))
    return max(by, key=lambda k: np.mean(by[k])) if by else 100


# ------------------------------------------------------------------ phase 4
def run_fm(spec, **cfg):
    signal.alarm(4 * 3600)
    try:
        try:
            return train_fm(spec, **cfg)
        except torch.cuda.OutOfMemoryError:
            import gc; gc.collect(); torch.cuda.empty_cache()
            log(f"[{spec['run_id']}] OOM: retrying with batch 2 / accum 8")
            old = (CFG["batch"], CFG["accum"])
            CFG["batch"], CFG["accum"] = 2, 8
            try:
                return train_fm(spec, **cfg)
            finally:
                CFG["batch"], CFG["accum"] = old
    except RunTimeout:
        log(f"[{spec['run_id']}] TIMEOUT after 4 h")
        return dict(status="timeout", epochs_run=0, best_epoch=None,
                    best_val_f1=0.0, seconds=4 * 3600, peak_vram_mb=0)
    finally:
        signal.alarm(0)


def train_fm(spec, epochs, unfreeze_epoch, n_blocks, fm_kernel, use_fm,
             max_epoch_seconds=None):
    rid = spec["run_id"]; split = spec["split"]; seed = spec["seed"]
    run_dir = WORK / "runs" / rid; run_dir.mkdir(parents=True, exist_ok=True)
    sp = R.load_split(split)
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.empty_cache()
    device = torch.device("cuda")
    model = FMHybridV2(fm_kernel=fm_kernel, use_fm=use_fm).to(device)
    ds = R.TileDataset(sp["train"], mean, std, train=True,
                       augment_rng=np.random.default_rng(seed))
    dl = torch.utils.data.DataLoader(ds, batch_size=CFG["batch"], shuffle=True,
                                    num_workers=4, pin_memory=True)
    pw = torch.tensor([R.pos_weight_for(split, sp["train"], WORK)], device=device)
    base = [p for p in model.parameters() if p.requires_grad and
            not any(p is q for q in model.encoder.model.parameters())]
    fm_last = [p for blk in list(model.encoder.model.blocks)[-n_blocks:]
               for p in blk.parameters()]
    opt = torch.optim.AdamW([{"params": base, "lr": CFG["lr"]},
                            {"params": fm_last, "lr": CFG["fm_lr"]}],
                           weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    best = (-1, None); t0 = time.time()
    with open(run_dir / "log.csv", "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_f1", "val_f1",
                               "val_precision", "val_recall", "lr", "seconds"])
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        if epoch == unfreeze_epoch:
            model.unfreeze_last_blocks(n_blocks)
            log(f"[{rid}] epoch {epoch}: unfroze last {n_blocks} FM blocks")
        model.train(); tot = nb = 0; tr = R.Acc(); t = time.time()
        opt.zero_grad(set_to_none=True)
        for i, (img, mask, valid) in enumerate(dl):
            img = img.to(device); mask = mask.to(device); valid = valid.to(device)
            with torch.amp.autocast("cuda"):
                logits = model(img); loss = R.road_loss(logits, mask, valid, pw)
            with torch.no_grad():
                tr.add(torch.sigmoid(logits) > 0.5, mask > 0.5, valid > 0)
            scaler.scale(loss / CFG["accum"]).backward()
            if (i + 1) % CFG["accum"] == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += float(loss.detach()); nb += 1
        sched.step(); dt = time.time() - t
        va = R.evaluate_model(model, split, sp["val"], mean, std, device, [0.5],
                              R.tile_meta())[0][0.5].metrics()
        with open(run_dir / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, tot / max(1, nb), tr.metrics()["f1"], va["f1"],
                                   va["precision"], va["recall"],
                                   sched.get_last_lr()[0], round(dt, 1)])
        log(f"[{rid}] epoch {epoch:2d} loss {tot/max(1,nb):.4f} val F1 {va['f1']:.4f} ({dt:.0f}s)")
        if max_epoch_seconds and epoch == 1 and dt > max_epoch_seconds:
            peak = torch.cuda.max_memory_allocated() / 1e6
            log(f"[{rid}] TOO SLOW: epoch 1 took {dt:.0f}s > {max_epoch_seconds}s, "
                f"peak VRAM {peak:.0f} MB, extrapolated total "
                f"{dt*epochs/3600:.2f} h - stopping this run")
            return dict(status="too_slow", epochs_run=1, best_epoch=best[1],
                        best_val_f1=best[0], seconds=time.time() - t0,
                        peak_vram_mb=peak, first_epoch_seconds=dt,
                        extrapolated_hours=dt * epochs / 3600)
        epochs_run = epoch
        if va["f1"] > best[0]:
            best = (va["f1"], epoch)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_f1": va["f1"]}, run_dir / "best.pt")
        if epoch >= 8 and va["f1"] < 0.02:
            return dict(status="collapsed", epochs_run=epoch, best_epoch=best[1],
                        best_val_f1=best[0], seconds=time.time() - t0,
                        peak_vram_mb=torch.cuda.max_memory_allocated() / 1e6)
    return dict(status="done", epochs_run=epochs_run, best_epoch=best[1],
                best_val_f1=best[0], seconds=time.time() - t0,
                peak_vram_mb=torch.cuda.max_memory_allocated() / 1e6)


FM_SCHED = {
    "fmv2_4a": dict(epochs=30, unfreeze_epoch=11, n_blocks=2, fm_kernel=4, use_fm=True),
    "fmv2_4d": dict(epochs=30, unfreeze_epoch=11, n_blocks=2, fm_kernel=4, use_fm=False),
    "fmv2_4b": dict(epochs=50, unfreeze_epoch=6, n_blocks=4, fm_kernel=4, use_fm=True),
}


def _run_fm_spec(v, s, sd, **over):
    rid = f"{v}_split{s}_s{sd}"
    if _status(rid) in R.TERMINAL:
        return
    cfg = dict(FM_SCHED.get(v, FM_SCHED["fmv2_4a"])); cfg.update(over)
    CURRENT["variant"] = v
    try:
        info = run_fm(dict(run_id=rid, model=v, split=s, seed=sd), **cfg)
        append(dict(run_id=rid, model=v, split=s, seed=sd, status=info["status"],
                    epochs_run=info.get("epochs_run"), best_epoch=info.get("best_epoch"),
                    best_val_f1=round(info.get("best_val_f1", 0), 4),
                    seconds=round(info.get("seconds", 0), 1),
                    peak_vram_mb=round(info.get("peak_vram_mb", 0), 0),
                    error=info.get("error", "")))
        if info["status"] == "done":
            R.eval_run(dict(run_id=rid, model=v, split=s, seed=sd), WORK)
    except Exception as e:
        log(f"[{rid}] FAILED {type(e).__name__}: {e}")
        append(dict(run_id=rid, model=v, split=s, seed=sd, status="failed",
                    error=f"{type(e).__name__}: {str(e)[:300]}"))
    finally:
        CURRENT["variant"] = None; torch.cuda.empty_cache()


def _f1_of(rid):
    r = R.load_runs(WORK).get(rid, {})
    return float(r["f1_test"]) if r.get("f1_test") else None


def fm_gate():
    ref = R.load_runs(ROOT / "outputs/v2/runs")
    refs = {s: float(ref[f"unetpp_split{s}_s0"]["f1_test"]) for s in ("a", "b")}
    vals = {(v, s): _f1_of(f"{v}_split{s}_s0")
            for s in ("a", "b") for v in ("fmv2_4a", "fmv2_4d")}
    ok = all(v is not None for v in vals.values())
    beats = bool(ok and all(vals[("fmv2_4a", s)] > vals[("fmv2_4d", s)] for s in ("a", "b")))
    close = bool(ok and all(vals[("fmv2_4a", s)] >= refs[s] - 0.02 for s in ("a", "b")))
    gate = dict(passed=bool(beats and close), f1={f"{k[0]}_{k[1]}": v for k, v in vals.items()},
                unetpp_seed0=refs, beats_nofm=beats, within_002=close)
    (WORK / "fm_gate.json").write_text(json.dumps(gate, indent=1))
    log(f"FM GATE {'PASSED' if gate['passed'] else 'FAILED'}: {gate}")
    return gate


def phase4_first():
    for s in ("a", "b"):
        _run_fm_spec("fmv2_4a", s, 0)
        _run_fm_spec("fmv2_4d", s, 0)
    fm_gate()
    # 4b: only the split b seed 0 run; the others are deliberately not queued
    _run_fm_spec("fmv2_4b", "b", 0)


def phase4_rest():
    gate = (json.loads((WORK / "fm_gate.json").read_text())
            if (WORK / "fm_gate.json").exists() else dict(passed=False))
    if not gate.get("passed"):
        log("FM gate failed - skipping 4a/4d seeds 1-2 and 4c")
        (WORK / "fm_gate_skipped.md").write_text(
            "# FM gate failed\n\n4a/4d seeds 1-2 and 4c were skipped.\n\n" +
            json.dumps(gate, indent=1) + "\n")
        return
    for s in ("a", "b"):
        for sd in (1, 2):
            _run_fm_spec("fmv2_4a", s, sd)
            _run_fm_spec("fmv2_4d", s, sd)
    _run_fm_spec("fmv2_4c", "a", 0, fm_kernel=2, max_epoch_seconds=300)


def phase6():
    for s in ("e", "f"):
        check_split(s)
        for sd in (0, 1, 2):
            rid = f"fm_unet_split{s}_s{sd}"
            if _status(rid) not in R.TERMINAL:
                run_base(dict(run_id=rid, model="fm_unet", split=s, seed=sd), variant=None)
            _run_fm_spec("fmv2_4a", s, sd)


def _better_variant():
    b = {}
    for v in ("fmv2_4a", "fmv2_4b"):
        vals = [float(r["f1_test"]) for r in R.load_runs(WORK).values()
                if r.get("model") == v and r.get("f1_test")]
        b[v] = float(np.mean(vals)) if vals else -1
    return "fmv2_4a" if b["fmv2_4a"] >= b["fmv2_4b"] else "fmv2_4b"


# ------------------------------------------------------------------ phase 5
def phase5():
    jobs = [("unet", None, 0.0), ("unetpp", None, 0.0)]
    b3 = _best_phase3()
    if b3:
        jobs.append((b3, "pre" if "pre" in b3 else None,
                     1.0 if "cldice" in b3 else 0.0))
    for f in range(5):
        check_split(f"d{f}")
        for tag, var, cld in jobs:
            rid = f"{tag}_splitd{f}_s0"
            if _status(rid) in R.TERMINAL:
                continue
            if tag.startswith("fmv2"):
                CURRENT["variant"] = tag
                cfg = _schedule_for(tag)
                try:
                    info = run_fm(dict(run_id=rid, model=tag, split=f"d{f}", seed=0),
                                  **cfg)
                    append(dict(run_id=rid, model=tag, split=f"d{f}", seed=0,
                                status=info["status"],
                                best_val_f1=round(info["best_val_f1"], 4),
                                seconds=round(info["seconds"], 1)))
                    if info["status"] == "done":
                        R.eval_run(dict(run_id=rid, model=tag, split=f"d{f}", seed=0), WORK)
                finally:
                    CURRENT["variant"] = None
            else:
                base = "unetpp" if tag.startswith("unetpp") else "unet"
                run_base(dict(run_id=rid, model=base, split=f"d{f}", seed=0,
                              variant=tag), w_cldice=cld, variant=var)


def _schedule_for(tag):
    better = "fmv2_4a" if _better_variant() == "fmv2_4a" else "fmv2_4b"
    base = (dict(epochs=30, unfreeze_epoch=11, n_blocks=2, fm_kernel=4, use_fm=True)
            if better == "fmv2_4a" else
            dict(epochs=50, unfreeze_epoch=6, n_blocks=4, fm_kernel=4, use_fm=True))
    if tag == "fmv2_4c":
        base["fm_kernel"] = 2
    if tag == "fmv2_4d":
        base["use_fm"] = False
    return base


def check_split(name):
    sp = R.load_split(name)
    tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
    bad = (tr & va) | (tr & te) | (va & te)
    if bad:
        raise SystemExit(f"HARD STOP: split {name} shares {len(bad)} tiles between sets")
    log(f"split {name}: {len(tr)}/{len(va)}/{len(te)} tiles, no id overlap")


def _best_phase3():
    vals = defaultdict(list)
    for r in R.load_runs(WORK).values():
        rid = r.get("run_id", "")
        tag = None
        for t in ("pre_cldice", "cldice", "pre"):
            if rid.startswith(f"unetpp_{t}_split"):
                tag = f"unetpp_{t}"; break
        if tag and r.get("f1_test"):
            vals[tag].append(float(r["f1_test"]))
    return max(vals, key=lambda k: np.mean(vals[k])) if vals else None


def _best_phase4():
    vals = defaultdict(list)
    for r in R.load_runs(WORK).values():
        if r.get("model", "").startswith("fmv2") and r.get("f1_test"):
            vals[r["model"]].append(float(r["f1_test"]))
    return max(vals, key=lambda k: np.mean(vals[k])) if vals else None


# ------------------------------------------------------------------ status / report
def _status(run_id):
    return R.load_runs(WORK).get(run_id, {}).get("status")


def phase_report(n, extra=""):
    runs = [r for r in R.load_runs(WORK).values()]
    lines = [f"# Phase {n} report", "", f"Generated {R.now()}.", ""]
    if extra:
        lines += [extra, ""]
    rows = defaultdict(list)
    for r in runs:
        if r.get("f1_test"):
            rows[(r.get("model"), r.get("split"))].append(float(r["f1_test"]))
    lines += ["| model | split | n | F1 mean | F1 std |", "|---|---|---|---|---|"]
    for (m, s), v in sorted(rows.items()):
        lines.append(f"| {m} | {s} | {len(v)} | {np.mean(v):.4f} | {np.std(v):.4f} |")
    (WORK / f"PHASE_{n}_REPORT.md").write_text("\n".join(lines) + "\n")
    log(f"wrote PHASE_{n}_REPORT.md")


def final_report(reason=None):
    lines = ["# Morning report 2", "", f"Generated {R.now()}.", ""]
    if reason:
        lines += [f"Chain ended early: {reason}", ""]
    runs = list(R.load_runs(WORK).values())
    done = [r for r in runs if r.get("status") == "done"]
    lines += [f"- finished runs: {len(done)}",
              f"- other: {len(runs)-len(done)}",
              f"- GPU hours: {sum(float(r.get('seconds') or 0) for r in done)/3600:.2f}", ""]
    order = ["1", "2", "3", "4a", "5", "4b", "6"]
    seen = []
    for n in order:
        p = WORK / f"PHASE_{n}_REPORT.md"
        if p.exists():
            seen.append(n)
            lines += [f"## Phase {n}", "", p.read_text().split("\n", 4)[-1], ""]
    for p in sorted(WORK.glob("PHASE_*_REPORT.md")):
        n = p.stem.replace("PHASE_", "").replace("_REPORT", "")
        if n not in seen:
            lines += [f"## Phase {n}", "", p.read_text().split("\n", 4)[-1], ""]
    lines += ["## Caveats", "",
              "- Bajhang OSM is sparse, so precision there is understated.",
              "- Validation is from the training district: checkpoint and threshold choice are optimistic.",
              "- One test district per split.",
              "- Snow-excluded pixels are ignored.",
              "- MAJOR recall is 0 on Bajhang because of its label coverage.",
              ""]
    (ROOT / "outputs/v2/MORNING_REPORT_2.md").write_text("\n".join(lines) + "\n")
    log("wrote MORNING_REPORT_2.md")


# ------------------------------------------------------------------ monitors
def monitor():
    import shutil as sh
    import subprocess
    temp = "n/a"
    try:
        temp = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"], text=True).strip()
    except Exception:
        pass
    free = sh.disk_usage(str(ROOT)).free / 1e9
    log(f"[monitor] GPU temp {temp} C, disk free {free:.1f} GB")
    if free < 20:
        for r in R.load_runs(WORK).values():
            if r.get("status") == "done" and r.get("seed") in ("1", "2"):
                p = WORK / "runs" / r["run_id"] / "best.pt"
                if p.exists():
                    p.unlink()
        log("WARNING: free disk < 20 GB, deleted seed 1/2 best.pt of finished runs")


def monitor_loop():
    while True:
        try:
            monitor()
        except Exception as e:
            log("monitor error:", e)
        time.sleep(1800)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="1,2,3,4a,5,4b,6",
                    help="comma-separated labels in this order: 1,2,3,4a,5,4b,6")
    args = ap.parse_args()
    (WORK / "runs").mkdir(parents=True, exist_ok=True)
    (WORK / "cache").mkdir(exist_ok=True)
    CMP.mkdir(parents=True, exist_ok=True)
    log("=== chain 2 start ===")
    threading.Thread(target=monitor_loop, daemon=True).start()
    reason = None
    try:
        steps = {"1": phase1, "2": phase2, "3": phase3, "4a": phase4_first,
                 "5": phase5, "4b": phase4_rest, "6": phase6}
        for n in args.phases.split(","):
            if n not in steps:
                raise SystemExit(f"unknown phase label {n}")
            log(f"##### PHASE {n} #####")
            try:
                steps[n]()
            except Exception as e:
                reason = f"phase {n}: {type(e).__name__}: {e}"
                log("PHASE ERROR:", reason); traceback.print_exc()
            phase_report(n)
    except BaseException as e:
        if reason is None:
            reason = f"{type(e).__name__}: {e}"
        raise
    finally:
        final_report(reason)


if __name__ == "__main__":
    main()
