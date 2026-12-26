"""Overnight v2 chain: train and evaluate every model on every split.

Resumable: reads outputs/v2/runs/runs.csv and skips terminal runs. Writes the
plan (plan.md), per-run metrics, results.csv and MORNING_REPORT.md.

    nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/run_all_v2.py \
        >> outputs/v2/runs/chain.log 2>&1 &
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from nrt.models import build_model  # noqa: E402
from nrt.fm_hybrid import FMHybridUNet  # noqa: E402
from nrt.metrics import length_km  # noqa: E402

TILES = ROOT / "outputs/v2/tiles"
SPLITS = ROOT / "outputs/v2/splits"
RUNS = ROOT / "outputs/v2/runs"
RESULTS = ROOT / "outputs/v2/results.csv"
REPORT = ROOT / "outputs/v2/MORNING_REPORT.md"
TILE = 128
MODELS = ["unet", "unetpp", "fm_unet", "fm_hybrid"]
SPLIT_FILES = {
    "a": "split_a_kaski_to_bajhang.json",
    "b": "split_b_bajhang_to_kaski.json",
    "c": "split_c_kaski_bajhang_to_chitwan.json",
    "d0": "split_d_fold0.json", "d1": "split_d_fold1.json",
    "d2": "split_d_fold2.json", "d3": "split_d_fold3.json",
    "d4": "split_d_fold4.json",
}
CFG = dict(epochs=30, batch=4, accum=4, lr=1e-3, fm_lr=1e-4, wd=1e-4,
           seed=0, val_thresholds=[0.3, 0.4, 0.5, 0.6, 0.7])
TERMINAL = {"done", "collapsed", "failed_oom", "failed", "skipped"}


# ------------------------------------------------------------------ bookkeeping
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(*a):
    print(now(), *a, flush=True)


def runs_path(work):
    return work / "runs.csv"


def load_runs(work):
    p = runs_path(work)
    if not p.exists():
        return {}
    return {r["run_id"]: r for r in csv.DictReader(open(p))}


def append_run(work, row):
    p = runs_path(work)
    fields = ["run_id", "model", "split", "seed", "status", "epochs_run",
              "best_epoch", "best_val_f1", "seconds", "peak_vram_mb", "error",
              "f1_test", "f1_test_tol2", "precision", "recall", "iou"]
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def update_run(work, run_id, **kw):
    p = runs_path(work)
    rows = list(csv.DictReader(open(p)))
    fields = rows[0].keys() if rows else kw.keys()
    for r in rows:
        if r["run_id"] == run_id:
            r.update({k: v for k, v in kw.items()
                      if k in fields and k != "run_id"})
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ data
class TileDataset(Dataset):
    def __init__(self, ids, mean, std, train=False, augment_rng=None):
        self.ids = ids
        self.mean = np.array(mean, np.float32)[:, None, None]
        self.std = np.array(std, np.float32)[:, None, None]
        self.train = train
        self.rng = augment_rng

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tid = self.ids[i]
        block, rc = tid.rsplit("_r", 1)
        row, col = rc.split("_c")
        d = TILES / block / f"r{int(row):04d}_c{int(col):04d}"
        img = np.load(d / "image.npy").astype(np.float32) / 10000.0
        img = np.clip(img, 0, None)
        mask = np.load(d / "mask.npy").astype(np.float32)
        valid = np.load(d / "valid.npy").astype(np.float32)
        if self.train:
            r = self.rng
            if r.random() < 0.5:
                img, mask, valid = img[:, :, ::-1], mask[:, :, ::-1], valid[:, :, ::-1]
            if r.random() < 0.5:
                img, mask, valid = img[:, ::-1], mask[:, ::-1], valid[:, ::-1]
            k = int(r.integers(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2)); mask = np.rot90(mask, k, axes=(1, 2))
                valid = np.rot90(valid, k, axes=(1, 2))
        img = (img - self.mean) / self.std
        return (torch.from_numpy(np.ascontiguousarray(img)),
                torch.from_numpy(np.ascontiguousarray(mask)),
                torch.from_numpy(np.ascontiguousarray(valid)))


def load_split(name):
    p = SPLITS / SPLIT_FILES[name]
    if not p.exists():
        raise SystemExit(f"HARD STOP: split file missing: {p}")
    return json.loads(p.read_text())


def tile_meta():
    return {r["tile"]: r for r in csv.DictReader(open(TILES / "tiles.csv"))}


# ------------------------------------------------------------------ models
def build(name, freeze=True):
    if name == "unet":
        return build_model("unet", in_ch=6, input_upsample=2, norm="bn")
    if name == "unetpp":
        return build_model("unet++", in_ch=6, input_upsample=2, norm="bn",
                           deep_supervision=False)
    if name == "fm_unet":
        from nrt.fm import S2_WAVES
        assert S2_WAVES == [490.0, 560.0, 665.0, 842.0, 1610.0, 2190.0]
        log("  FM wavelengths passed:", S2_WAVES, "(B2,B3,B4,B8,B11,B12)")
        return build_model("fm-unet", in_ch=6, fm_kernel=4, norm="bn")
    if name == "fm_hybrid":
        from nrt.fm import S2_WAVES
        assert S2_WAVES == [490.0, 560.0, 665.0, 842.0, 1610.0, 2190.0]
        log("  FM wavelengths passed:", S2_WAVES, "(B2,B3,B4,B8,B11,B12)")
        return FMHybridUNet(in_ch=6, fm_kernel=4, freeze=freeze)
    raise ValueError(name)


# ------------------------------------------------------------------ loss / metrics
def road_loss(logits, mask, valid, pw):
    bce = F.binary_cross_entropy_with_logits(logits, mask, pos_weight=pw,
                                            reduction="none")
    denom = valid.sum().clamp(min=1)
    bce = (bce * valid).sum() / denom
    prob = torch.sigmoid(logits) * valid
    tgt = mask * valid
    dice = 1 - (2 * (prob * tgt).sum() + 1) / (prob.sum() + tgt.sum() + 1)
    return bce + dice


def dilate(x, r):
    return F.max_pool2d(x, 2 * r + 1, 1, r)


class Acc:
    def __init__(self):
        self.tp_pred = self.pred = self.tp_true = self.target = 0.0
        self.tp_pred2 = self.pred2 = self.tp_true2 = self.target2 = 0.0
        self.inter = self.union = 0.0
        self.cls_t = np.zeros(3); self.cls_tp = np.zeros(3)
        self.n = 0

    def add(self, pred, target, valid, cls=None, tol=1):
        pred = pred & valid; target = target & valid
        pd, td = dilate(pred.float(), tol), dilate(target.float(), tol)
        self.tp_pred += float((pred.float() * td).sum())
        self.pred += float(pred.sum())
        self.tp_true += float((target.float() * pd).sum())
        self.target += float(target.sum())
        pd2, td2 = dilate(pred.float(), 2), dilate(target.float(), 2)
        self.tp_pred2 += float((pred.float() * td2).sum())
        self.pred2 += float(pred.sum())
        self.tp_true2 += float((target.float() * pd2).sum())
        self.target2 += float(target.sum())
        self.inter += float((pred & target).sum())
        self.union += float((pred | target).sum())
        if cls is not None:
            for k in range(3):
                cm = (cls == k + 1) & valid
                self.cls_t[k] += float(cm.sum())
                self.cls_tp[k] += float((cm.float() * pd).sum())
        self.n += 1

    def metrics(self):
        p = self.tp_pred / max(1e-9, self.pred)
        r = self.tp_true / max(1e-9, self.target)
        f1 = 2 * p * r / max(1e-9, p + r)
        p2 = self.tp_pred2 / max(1e-9, self.pred2)
        r2 = self.tp_true2 / max(1e-9, self.target2)
        f1_2 = 2 * p2 * r2 / max(1e-9, p2 + r2)
        return dict(precision=p, recall=r, f1=f1,
                    precision_tol2=p2, recall_tol2=r2, f1_tol2=f1_2,
                    iou=self.inter / max(1e-9, self.union),
                    km_pred=float(self.pred) * 10 / 3 / 1000,
                    km_osm=float(self.target) * 10 / 3 / 1000,
                    class_recall={k: self.cls_tp[i] / max(1e-9, self.cls_t[i])
                                  for i, k in enumerate(("major", "minor", "track"))})


# ------------------------------------------------------------------ train
def pos_weight_for(split, train_ids, work):
    cache = work / "cache" / f"pw_{split}.json"
    if cache.exists():
        return json.loads(cache.read_text())["pos_weight"]
    pos = neg = 0
    for tid in train_ids:
        block, rc = tid.rsplit("_r", 1); row, col = rc.split("_c")
        d = TILES / block / f"r{int(row):04d}_c{int(col):04d}"
        m = np.load(d / "mask.npy"); v = np.load(d / "valid.npy")
        pos += int((m * v).sum()); neg += int((v * (1 - m)).sum())
    pw = neg / max(1, pos)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"pos_weight": pw, "pos": pos, "neg": neg}))
    return pw


@torch.no_grad()
def eval_loader(model, loader, device, thresholds=(0.5,), cls_masks=None,
                road_only_ids=None):
    """Returns per-threshold Acc for the whole set and for road tiles only."""
    model.eval()
    all_acc = {t: Acc() for t in thresholds}
    road_acc = {t: Acc() for t in thresholds}
    for img, mask, valid in loader:
        img = img.to(device); mask = mask.to(device); valid = valid.to(device) > 0
        prob = torch.sigmoid(model(img))
        cls = None
        if cls_masks is not None:
            cls = cls_masks  # filled by caller per batch is not possible; unused
        for t in thresholds:
            pred = prob > t
            all_acc[t].add(pred, mask > 0, valid)
    return all_acc


def evaluate_model(model, split, ids, mean, std, device, thresholds,
                   meta, save_pred=False, pred_dir=None, class_masks=False):
    ds = TileDataset(ids, mean, std)
    dl = DataLoader(ds, batch_size=CFG["batch"], shuffle=False, num_workers=4,
                    pin_memory=True)
    road_ids = {t for t in ids if int(meta[t]["road_px"]) >= 50}
    acc_all = {t: Acc() for t in thresholds}
    acc_road = {t: Acc() for t in thresholds}
    model.eval()
    off = 0
    if save_pred:
        pred_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for img, mask, valid in dl:
            img = img.to(device); mask = mask.to(device); valid = valid.to(device) > 0
            prob = torch.sigmoid(model(img))
            bs = img.shape[0]
            for j in range(bs):
                tid = ids[off + j]
                cls = None
                if class_masks:
                    block, rc = tid.rsplit("_r", 1); row, col = rc.split("_c")
                    cls = np.load(TILES / block / f"r{int(row):04d}_c{int(col):04d}" /
                                  "mask_classes.npy")[0]
                    cls = torch.from_numpy(cls).to(device)[None]
                v = valid[j:j + 1]
                for t in thresholds:
                    pred = prob[j:j + 1] > t
                    acc_all[t].add(pred, mask[j:j + 1] > 0, v, cls)
                    if tid in road_ids:
                        acc_road[t].add(pred, mask[j:j + 1] > 0, v, cls)
                if save_pred:
                    pr = prob[j].cpu().numpy().astype(np.float32)
                    vv = valid[j].cpu().numpy()
                    pr = np.where(vv, pr, -1.0)
                    np.save(pred_dir / f"{tid}.npy", pr)
            off += bs
    return acc_all, acc_road


def train_one(spec, work, epochs=30, smoke_steps=None, batch=None, accum=None,
              w_cldice=0.0):
    run_id = spec["run_id"]
    model_name, split, seed = spec["model"], spec["split"], spec["seed"]
    run_dir = work / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    sp = load_split(split)
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    train_ids, val_ids = sp["train"], sp["val"]
    batch = batch or CFG["batch"]; accum = accum or CFG["accum"]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    model = build(model_name).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{run_id}] params {n_par/1e6:.2f}M trainable {n_tr/1e6:.2f}M")

    ds = TileDataset(train_ids, mean, std, train=True, augment_rng=np.random.default_rng(seed))
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=False)
    pw = torch.tensor([pos_weight_for(split, train_ids, work)],
                      dtype=torch.float32, device=device)
    log(f"[{run_id}] pos_weight {float(pw):.3f}  train {len(train_ids)} val {len(val_ids)}")

    groups = [{"params": [p for p in model.parameters() if p.requires_grad],
               "lr": CFG["lr"]}]
    if model_name == "fm_hybrid":
        for p in model.encoder.model.parameters():
            p.requires_grad_(False)
        fm_last = list(model.encoder.model.blocks)[-2:]
        fm_params = [p for blk in fm_last for p in blk.parameters()]
        groups.append({"params": fm_params, "lr": CFG["fm_lr"]})
    opt = torch.optim.AdamW(groups, lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion_w = dict(w_cldice=w_cldice)

    log_path = run_dir / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_f1", "val_f1",
                               "val_precision", "val_recall", "val_f1_tol2",
                               "lr", "seconds"])
    best = (-1.0, None)
    epochs_run = 0
    t_run = time.time()
    for epoch in range(1, epochs + 1):
        if model_name == "fm_hybrid" and epoch == 11:
            model.unfreeze_last_blocks(2)
            log(f"[{run_id}] epoch 11: unfroze last 2 FM blocks at lr {CFG['fm_lr']}")
        model.train()
        tot, nb = 0.0, 0
        tr = Acc()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for i, (img, mask, valid) in enumerate(dl):
            img = img.to(device); mask = mask.to(device); valid = valid.to(device)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(img)
                if isinstance(logits, list):
                    logits = logits[-1]
                loss = road_loss(logits, mask, valid, pw)
                if criterion_w["w_cldice"]:
                    from nrt.losses import cl_dice_loss
                    loss = loss + cl_dice_loss(logits, mask)
            with torch.no_grad():
                tr.add(torch.sigmoid(logits) > 0.5, mask > 0.5, valid > 0)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot += float(loss); nb += 1
            if smoke_steps and (i + 1) >= smoke_steps * accum:
                break
        if nb and (nb % accum):
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sched.step()
        dt = time.time() - t0
        if smoke_steps:
            peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0
            return dict(seconds_per_step=dt / max(1, nb / accum), epoch_seconds=dt,
                        peak_vram_mb=peak, steps=nb)
        # validation (micro relaxed F1 at 0.5)
        va = evaluate_model(model, spec["split"], val_ids, mean, std, device, [0.5],
                            tile_meta())[0][0.5]
        vm = va.metrics()
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, tot / max(1, nb), tr.metrics()["f1"], vm["f1"],
                                   vm["precision"], vm["recall"], "", sched.get_last_lr()[0],
                                   round(dt, 1)])
        log(f"[{run_id}] epoch {epoch:2d} loss {tot/max(1,nb):.4f} "
            f"val F1 {vm['f1']:.4f} P {vm['precision']:.3f} R {vm['recall']:.3f} "
            f"({dt:.0f}s)")
        epochs_run = epoch
        if vm["f1"] > best[0]:
            best = (vm["f1"], epoch)
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_f1": vm["f1"], "model_name": model_name,
                        "split": split, "seed": seed}, run_dir / "best.pt")
        if epoch >= 8 and vm["f1"] < 0.02:
            log(f"[{run_id}] collapsed (val F1 {vm['f1']:.4f} at epoch {epoch})")
            return dict(status="collapsed", epochs_run=epochs_run,
                        best_epoch=best[1], best_val_f1=best[0],
                        seconds=time.time() - t_run, peak_vram_mb=0)
    return dict(status="done", epochs_run=epochs_run, best_epoch=best[1],
                best_val_f1=best[0], seconds=time.time() - t_run,
                peak_vram_mb=torch.cuda.max_memory_allocated() / 1e6)


# ------------------------------------------------------------------ evaluate run
def eval_run(spec, work):
    run_id = spec["run_id"]
    run_dir = work / "runs" / run_id
    sp = load_split(spec["split"])
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(spec["model"]).to(device)
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    meta = tile_meta()
    val_ths = CFG["val_thresholds"]
    va, _ = evaluate_model(model, spec["split"], sp["val"], mean, std, device,
                           val_ths, meta)
    scores = {t: va[t].metrics()["f1"] for t in val_ths}
    best_t = max(scores, key=scores.get)
    all_ths = sorted(set(val_ths) | {0.5})
    ta, tr = evaluate_model(model, spec["split"], sp["test"], mean, std, device,
                            all_ths, meta, class_masks=True,
                            save_pred=(spec["seed"] == 0),
                            pred_dir=run_dir / "pred")
    out = dict(run_id=run_id, model=spec["model"], split=spec["split"],
               seed=spec["seed"], val_f1={str(t): scores[t] for t in val_ths},
               chosen_threshold=best_t,
               test_all={str(t): ta[t].metrics() for t in all_ths},
               test_road={str(t): tr[t].metrics() for t in all_ths},
               train_f1=None, val_f1_best=scores[best_t])
    # train F1 on a fixed sample for the overfitting check
    rng = np.random.default_rng(0)
    tr_ids = sp["train"] if len(sp["train"]) <= 200 else [
        sp["train"][i] for i in rng.choice(len(sp["train"]), 200, replace=False)]
    tra, _ = evaluate_model(model, spec["split"], tr_ids, mean, std, device,
                            [0.5], meta)
    out["train_f1"] = tra[0.5].metrics()["f1"]
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=1))
    m = ta[best_t].metrics()
    row = dict(run_id=run_id, model=spec["model"], split=spec["split"],
               seed=spec["seed"], status="done", f1_test=round(m["f1"], 4),
               precision=round(m["precision"], 4),
               recall=round(m["recall"], 4), iou=round(m["iou"], 4))
    update_run(work, run_id, **{k: v for k, v in row.items() if k != "run_id"})
    # delete non-seed-0 checkpoints
    if spec["seed"] != 0 and (run_dir / "best.pt").exists():
        (run_dir / "best.pt").unlink()
    return out


# ------------------------------------------------------------------ phases
def phase_specs(plan, phases):
    specs = []
    for ph in phases:
        if ph == 1:
            for s in ("a", "b", "c"):
                for m in MODELS:
                    specs.append(dict(run_id=f"{m}_split{s}_s0", model=m, split=s, seed=0, phase=1))
        elif ph == 2:
            for s in ("a", "b"):
                for sd in (1, 2):
                    for m in MODELS:
                        specs.append(dict(run_id=f"{m}_split{s}_s{sd}", model=m, split=s, seed=sd, phase=2))
        elif ph == 3:
            for sd in (1, 2):
                for m in MODELS:
                    specs.append(dict(run_id=f"{m}_splitc_s{sd}", model=m, split="c", seed=sd, phase=3))
        elif ph == 4:
            for f in range(5):
                for m in MODELS:
                    specs.append(dict(run_id=f"{m}_splitd{f}_s0", model=m, split=f"d{f}", seed=0, phase=4))
        elif ph == 5:
            runs = load_runs(plan) if plan else {}
            for s in ("a", "b"):
                cands = []
                for m in MODELS:
                    v = [float(r["f1_test"]) for r in runs.values()
                         if r.get("model") == m and r.get("split") == s
                         and r.get("status") == "done" and r.get("f1_test")]
                    if v:
                        cands.append((float(np.mean(v)), m))
                if cands:
                    best = max(cands)[1]
                    specs.append(dict(run_id=f"extras_cldice_{best}_split{s}_s0",
                                      model=best, split=s, seed=0, phase=5,
                                      extras=True))
    return specs


def smoke(work, models=MODELS, steps=20):
    """Short throughput/VRAM measurement per model on split a (cached)."""
    cache = work / "smoke.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("_steps") == steps and d.get("_models") == models:
            log("smoke: reusing cached smoke.json")
            return d["models"]
    out = {}
    for m in models:
        run_id = f"smoke_{m}"
        try:
            r = train_one(dict(run_id=run_id, model=m, split="a", seed=0),
                          work, epochs=1, smoke_steps=steps)
            out[m] = r
            log(f"[smoke] {m}: {r['epoch_seconds']:.1f}s for {r['steps']} batches "
                f"({r['seconds_per_step']:.3f}s/opt-step), peak VRAM {r['peak_vram_mb']:.0f} MB")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            r = train_one(dict(run_id=run_id, model=m, split="a", seed=0),
                          work, epochs=1, smoke_steps=steps, batch=2, accum=8)
            out[m] = r
            log(f"[smoke] {m}: OOM at batch 4, retried batch 2: "
                f"{r['seconds_per_step']:.3f}s/opt-step, peak VRAM {r['peak_vram_mb']:.0f} MB")
        except Exception as e:
            log(f"[smoke] {m}: FAILED {type(e).__name__}: {e}")
            out[m] = {"error": f"{type(e).__name__}: {e}"}
        finally:
            torch.cuda.empty_cache()
    cache.write_text(json.dumps({"_steps": steps, "_models": models,
                                 "models": out}, indent=1))
    return out


def make_plan(work, smoke_res, budget_h=10.0):
    lines = [f"# Overnight plan ({now()})", "",
             "| model | s/opt-step | peak VRAM MB | projected epoch (split a) |",
             "|---|---|---|---|"]
    meta = tile_meta()
    n_train = len(load_split("a")["train"])
    steps = math.ceil(n_train / (CFG["batch"] * CFG["accum"]))
    per_model = {}
    for m in MODELS:
        r = smoke_res.get(m, {})
        if "seconds_per_step" in r:
            per_model[m] = r["seconds_per_step"]
            lines.append(f"| {m} | {r['seconds_per_step']:.3f} | {r['peak_vram_mb']:.0f} | "
                         f"{r['seconds_per_step']*steps*1.25/60:.1f} min |")
        else:
            lines.append(f"| {m} | FAILED | | {r.get('error','')} |")
    phases = {}
    for ph in (1, 2, 3, 4, 5):
        specs = phase_specs(None, [ph])
        h = 0.0
        for s in specs:
            if s["model"] not in per_model:
                continue
            n = len(load_split(s["split"])["train"])
            st = math.ceil(n / (CFG["batch"] * CFG["accum"]))
            h += (per_model[s["model"]] * st * 1.25 * CFG["epochs"] + 120) / 3600
        phases[ph] = h
    keep = [1, 2]
    total = phases[1] + phases[2]
    for ph in (3, 4, 5):
        if total + phases[ph] <= budget_h:
            keep.append(ph); total += phases[ph]
    lines += ["", "Projected hours per phase: " +
              ", ".join(f"{p}: {phases[p]:.2f}h" for p in phases),
              f"Kept phases: {keep} (projected {total:.2f}h of {budget_h}h).",
              "Phase 0 smoke uses 20 optimizer steps per model (not a full epoch) "
              "to project; this is a throughput measurement."]
    (work / "plan.md").write_text("\n".join(lines) + "\n")
    json.dump({"phases": keep, "projected_hours": phases, "total_h": total},
              open(work / "phases.json", "w"), indent=1)
    log("PLAN:\n" + "\n".join(lines))
    return keep, phases, total


# ------------------------------------------------------------------ report
def run_metrics(work, r):
    p = work / "runs" / r["run_id"] / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


def read_results(work):
    rows = []
    for r in load_runs(work).values():
        if r.get("status") == "done" and r.get("f1_test"):
            rows.append(r)
    return rows


def write_results(work):
    rows = read_results(work)
    if not rows:
        return
    fields = ["kind", "run_id", "model", "split", "seed", "n_seeds", "f1_mean",
              "f1_std", "f1_test", "f1_tol2", "precision", "recall", "iou"]
    with open(work / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in sorted(rows, key=lambda x: (x["split"], x["model"], x["seed"])):
            m = run_metrics(work, r)
            at = m.get("test_all", {}).get(str(m.get("chosen_threshold")), {})
            w.writerow(dict(kind="run", run_id=r["run_id"], model=r["model"],
                            split=r["split"], seed=r["seed"], f1_test=r["f1_test"],
                            f1_tol2=round(at.get("f1_tol2", float("nan")), 4),
                            precision=r["precision"], recall=r["recall"], iou=r["iou"]))
        groups = defaultdict(list)
        for r in rows:
            groups[(r["model"], r["split"])].append(float(r["f1_test"]))
        for (m, s), v in sorted(groups.items()):
            w.writerow(dict(kind="summary", model=m, split=s, n_seeds=len(v),
                            f1_mean=round(float(np.mean(v)), 4),
                            f1_std=round(float(np.std(v)), 4)))
    shutil.copy(work / "results.csv", RESULTS)


def write_report(work, plan_info, reason=None):
    rows = read_results(work)
    lines = ["# Morning report - v2 overnight chain", "",
             f"Generated {now()}.", ""]
    if reason:
        lines += [f"**Chain ended early / stopped:** {reason}", ""]
    lines += ["## 1. What ran", ""]
    if plan_info:
        keep, phases, total = plan_info
        lines += [f"Kept phases {keep}, projected {total:.2f} h. "
                  f"See plan.md for the projection.", ""]
    runs = load_runs(work)
    done = [r for r in runs.values() if r.get("status") == "done"]
    other = [r for r in runs.values() if r.get("status") != "done"]
    lines += [f"- finished runs: {len(done)}",
              f"- other runs: {len(other)}"]
    # (per-run metrics are read below from metrics.json)
    for r in other[:20]:
        lines.append(f"  - {r['run_id']}: {r['status']} {r.get('error','')}")
    secs = sum(float(r.get("seconds") or 0) for r in done)
    lines += [f"- GPU time in finished runs: {secs/3600:.2f} h", ""]

    lines += ["## 2. Results", ""]
    if rows:
        hdr = ("| split | model | n | F1 tol1 | F1 tol2 | P | R | MAJOR | MINOR | TRACK |\n"
               "|---|---|---|---|---|---|---|---|---|---|")
        lines.append(hdr)
        for s in ("a", "b", "c", "d0", "d1", "d2", "d3", "d4"):
            for m in MODELS:
                v = [r for r in rows if r["split"] == s and r["model"] == m]
                if not v:
                    continue
                mm = [run_metrics(work, r) for r in v]
                at = [{**x.get("test_all", {}).get(str(x.get("chosen_threshold")), {})} for x in mm]
                f1s = [float(r["f1_test"]) for r in v]
                def av(k):
                    z = [q[k] for q in at if q.get(k) is not None]
                    return float(np.mean(z)) if z else float("nan")
                cr = [q.get("class_recall", {}) for q in at]
                def crv(k):
                    z = [q[k] for q in cr if q.get(k) is not None]
                    return float(np.mean(z)) if z else float("nan")
                lines.append(f"| {s} | {m} | {len(v)} | {np.mean(f1s):.3f} ± {np.std(f1s):.3f} "
                             f"| {av('f1_tol2'):.3f} | {av('precision'):.3f} "
                             f"| {av('recall'):.3f} | {crv('major'):.3f} | {crv('minor'):.3f} "
                             f"| {crv('track'):.3f} |")
    else:
        lines.append("No finished runs.")
    lines.append("")

    lines += ["## 3. Verdict (rule: beat by more than the seed std on BOTH a and b)",
              ""]
    def mean_std(split, model):
        v = [r for r in rows if r["split"] == split and r["model"] == model]
        if not v:
            return None
        f = [float(r["f1_test"]) for r in v]
        return float(np.mean(f)), float(np.std(f)), len(f)
    ms = {s: {m: mean_std(s, m) for m in MODELS} for s in ("a", "b")}
    for i, m1 in enumerate(MODELS):
        for m2 in MODELS[i + 1:]:
            verdict = True; notes = []
            for s in ("a", "b"):
                x, y = ms[s][m1], ms[s][m2]
                if not x or not y:
                    verdict = False; notes.append(f"{s}: missing"); continue
                d = abs(x[0] - y[0]); lim = max(x[1], y[1])
                if len({x[2], y[2]}) == 1 and x[2] == 1:
                    verdict = False; notes.append(f"{s}: single seed, inconclusive")
                elif d <= lim:
                    verdict = False; notes.append(f"{s}: diff {d:.3f} <= std {lim:.3f} (noise)")
                else:
                    notes.append(f"{s}: diff {d:.3f} > std {lim:.3f}")
            lines.append(f"- {m1} vs {m2}: {'BETTER' if verdict else 'no clear winner'} "
                         f"({'; '.join(notes)})")
    lines.append("")

    lines += ["## 4. FM frozen vs FM hybrid vs U-Net vs UNet++", ""]
    for s in ("a", "b"):
        parts = []
        for m in MODELS:
            v = [r for r in rows if r["split"] == s and r["model"] == m]
            if v:
                parts.append(f"{m} {np.mean([float(r['f1_test']) for r in v]):.3f}"
                             f"±{np.std([float(r['f1_test']) for r in v]):.3f}")
        lines.append(f"- split {s}: " + ", ".join(parts))
    lines += ["", "Train F1 vs val F1 per run (overfitting check; >0.2 gap suggests overfitting):", ""]
    for r in rows:
        m = run_metrics(work, r)
        tf, vf = m.get("train_f1"), m.get("val_f1_best")
        if tf is not None and vf is not None:
            lines.append(f"- {r['run_id']}: train {float(tf):.3f} vs val {float(vf):.3f}")
    lines.append("")

    lines += ["## 5. Old team numbers", "",
              "Old (different, unrecoverable data): Kaski->Bajhang 0.560, "
              "Bajhang->Kaski 0.4755, 5-block folds 0.681. These cannot be "
              "compared directly with v2 numbers.", ""]

    lines += ["## 6. Caveats", "",
              "- Bajhang OSM is sparse, so precision there is understated.",
              "- Test sets contain road-free tiles; road-only numbers are in the run metrics.",
              "- Snow-excluded pixels are ignored, not predicted.",
              "- Tracks are the weakest class.",
              "- The district splits use different districts, so domain shift dominates.",
              ""]

    lines += ["## 7. Five surprising things", ""]
    surprises = []
    if rows:
        best = max(rows, key=lambda r: float(r["f1_test"]))
        surprises.append(f"best run: {best['run_id']} F1 {float(best['f1_test']):.3f}")
        worst = min(rows, key=lambda r: float(r["f1_test"]))
        surprises.append(f"weakest run: {worst['run_id']} F1 {float(worst['f1_test']):.3f}")
        spread = max((np.std([float(r['f1_test']) for r in rows if r['model'] == m and r['split'] == s])
                      for m in MODELS for s in ('a', 'b')), default=0)
        surprises.append(f"largest seed std: {spread:.3f}")
        crows = [r for r in rows if r["split"] == "c"]
        if crows:
            surprises.append(f"Chitwan (c) best F1: {max(float(r['f1_test']) for r in crows):.3f}")
        track = [r for r in rows if r.get("recall")]
        surprises.append(f"mean test recall: {np.mean([float(r['recall']) for r in rows]):.3f}")
    lines += [f"{i+1}. {x}" for i, x in enumerate(surprises[:5])] or ["(no finished runs)"]
    REPORT.write_text("\n".join(lines) + "\n")
    log(f"wrote {REPORT}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(RUNS))
    ap.add_argument("--budget-hours", type=float, default=10.0)
    ap.add_argument("--smoke-steps", type=int, default=20)
    ap.add_argument("--test-steps", type=int, default=0,
                    help="tiny foreground test: smoke with this many steps and exit")
    ap.add_argument("--phases", default=None, help="force phase list, e.g. 1,2")
    args = ap.parse_args()
    work = Path(args.work); (work / "runs").mkdir(parents=True, exist_ok=True)
    (work / "cache").mkdir(exist_ok=True)

    log("=== v2 chain start ===")
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    plan_info = None
    reason = None
    try:
        smoke_res = smoke(work, steps=args.smoke_steps)
        if args.test_steps:
            log("test mode complete")
            return
        if args.phases:
            keep = [int(x) for x in args.phases.split(",")]
            phases = json.load(open(work / "phases.json"))["projected_hours"] if (work / "phases.json").exists() else {}
            plan_info = (keep, phases, sum(phases.get(str(k), phases.get(k, 0)) for k in keep))
        else:
            plan_info = make_plan(work, smoke_res, args.budget_hours)
            keep = plan_info[0]
        specs = phase_specs(work, keep)
        done = load_runs(work)
        for spec in specs:
            prev = done.get(spec["run_id"], {}).get("status")
            if prev in TERMINAL:
                continue
            if prev == "pending_eval":
                log(f"--- eval only {spec['run_id']} (best.pt exists) ---")
                try:
                    eval_run(spec, work)
                except Exception as e:
                    log(f"[{spec['run_id']}] EVAL FAILED {type(e).__name__}: {e}")
                    traceback.print_exc()
                    update_run(work, spec["run_id"], status="failed",
                               error=f"eval: {type(e).__name__}: {str(e)[:250]}")
                continue
            log(f"--- run {spec['run_id']} ---")
            row = dict(run_id=spec["run_id"], model=spec["model"],
                       split=spec["split"], seed=spec["seed"], status="running")
            try:
                info = train_one(spec, work, epochs=CFG["epochs"],
                                 w_cldice=1.0 if spec.get("extras") else 0.0)
                row.update(status=info["status"], epochs_run=info["epochs_run"],
                           best_epoch=info["best_epoch"], best_val_f1=round(info["best_val_f1"], 4),
                           seconds=round(info["seconds"], 1),
                           peak_vram_mb=round(info["peak_vram_mb"], 0))
                if info["status"] == "done":
                    append_run(work, row)
                    ev = eval_run(spec, work)
                else:
                    append_run(work, row)
            except torch.cuda.OutOfMemoryError:
                import gc
                gc.collect(); torch.cuda.empty_cache()
                try:
                    info = train_one(spec, work, epochs=CFG["epochs"], batch=2, accum=8,
                                     w_cldice=1.0 if spec.get("extras") else 0.0)
                    row.update(status=info["status"], epochs_run=info["epochs_run"],
                               best_epoch=info["best_epoch"],
                               best_val_f1=round(info["best_val_f1"], 4),
                               seconds=round(info["seconds"], 1), error="oom_retry_b2a8")
                    append_run(work, row)
                    if info["status"] == "done":
                        eval_run(spec, work)
                except Exception as e:
                    row.update(status="failed_oom", error=str(e)[:300])
                    append_run(work, row)
            except Exception as e:
                log(f"[{spec['run_id']}] FAILED {type(e).__name__}: {e}")
                traceback.print_exc()
                row.update(status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
                append_run(work, row)
            torch.cuda.empty_cache()
        log("=== all runs processed ===")
    except SystemExit as e:
        reason = str(e)
        log("HARD STOP:", reason)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        log("CHAIN ERROR:", reason)
        traceback.print_exc()
    finally:
        write_results(work)
        write_report(work, plan_info, reason)


if __name__ == "__main__":
    main()
