"""Training entry point for the road segmentation baselines.

Examples
--------
Smoke test on synthetic tiles (no downloads needed):
    python -m nrt.train --data synthetic --model unet  --epochs 8 --batch 16
    python -m nrt.train --data synthetic --model unet++ --epochs 8 --batch 16

Real tiles (after prepare_tiles.py + S2 export):
    python -m nrt.train --data tiles --tiles data/processed/kaski --model unet
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from .data import SentinelRoadTiles, SyntheticRoadTiles
from .losses import RoadLoss
from .metrics import exact_iou, length_km, relaxed_scores
from .models import build_model


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="JSON file with defaults")
    p.add_argument("--data", choices=["synthetic", "tiles"], default="synthetic")
    p.add_argument("--tiles", nargs="+", default=None,
                   help="one or more tile roots for --data tiles")
    p.add_argument("--block-px", type=int, default=1024,
                   help="spatial block size for train/val splits (0 = random tiles)")
    p.add_argument("--model", choices=["unet", "unet++", "fm-unet"], default="unet")
    p.add_argument("--fm-kernel", type=int, default=4,
                   help="Copernicus-FM patch size in input pixels (fm-unet)")
    p.add_argument("--in-ch", type=int, default=6)
    p.add_argument("--norm", choices=["bn", "gn"], default="bn",
                   help="BatchNorm (default) or GroupNorm (small batches)")
    p.add_argument("--input-upsample", type=int, default=2,
                   help="bilinear input upsample factor (thin roads), 1 = off")
    p.add_argument("--size", type=int, default=256, help="synthetic tile size")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps-per-epoch", type=int, default=0,
                   help="0 = full dataset; otherwise cap (synthetic can be endless)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=1,
                   help="gradient accumulation steps (effective batch = batch * accum)")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--pos-weight", type=float, default=5.0)
    p.add_argument("--w-focal", type=float, default=0.0)
    p.add_argument("--w-cldice", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args(argv)
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        for k, v in cfg.items():
            setattr(args, k.replace("-", "_"), v)
    if args.data == "tiles" and not args.tiles:
        p.error("--tiles is required with --data tiles")
    args.out = args.out or f"outputs/{args.data}_{args.model.replace('+', 'pp')}"
    return args


def build_loaders(args):
    if args.data == "synthetic":
        n = 2000
        n_val = max(1, int(n * args.val_frac))
        train = SyntheticRoadTiles(n - n_val, size=args.size, seed=args.seed)
        val = SyntheticRoadTiles(n_val, size=args.size, seed=args.seed + 10_000)
    else:
        roots = args.tiles if isinstance(args.tiles, list) else [args.tiles]
        datasets = [SentinelRoadTiles(r) for r in roots]
        if any(len(d) == 0 for d in datasets):
            raise SystemExit("no tiles found under: " + ", ".join(roots))
        ds = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        offsets = [0]
        for d in datasets:
            offsets.append(offsets[-1] + len(d))

        def meta_of(flat):
            j = max(i for i, o in enumerate(offsets[:-1]) if o <= flat)
            return datasets[j].meta(flat - offsets[j])

        # split by spatial block, never by random tiles: neighbouring tiles
        # share roads and terrain and would leak between train and val
        rng = np.random.default_rng(args.seed)
        if args.block_px > 0:
            blocks = []
            for i in range(len(ds)):
                m = meta_of(i)
                blocks.append((m.get("district"), m["row"] // args.block_px,
                               m["col"] // args.block_px))
            uniq = sorted(set(blocks))
            val_blocks = {b for b in uniq if rng.random() < args.val_frac} or {uniq[0]}
            train_idx = [i for i, b in enumerate(blocks) if b not in val_blocks]
            val_idx = [i for i, b in enumerate(blocks) if b in val_blocks]
            print(f"{len(uniq)} spatial blocks, {len(val_blocks)} held out -> "
                  f"{len(train_idx)} train / {len(val_idx)} val tiles")
        else:
            idx = rng.permutation(len(ds)).tolist()
            n_val = max(1, int(len(ds) * args.val_frac))
            train_idx, val_idx = idx[n_val:], idx[:n_val]
        train, val = Subset(ds, train_idx), Subset(ds, val_idx)
    return (DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0,
                       pin_memory=torch.cuda.is_available(), drop_last=len(train) > args.batch),
            DataLoader(val, batch_size=args.batch, shuffle=False, num_workers=0))


@torch.no_grad()
def evaluate(model, loader, device, res_m=10.0):
    model.eval()
    agg = {"p1": 0.0, "r1": 0.0, "f1": 0.0, "f2": 0.0, "iou": 0.0,
           "len_km": 0.0, "n": 0}
    for img, mask in loader:
        img, mask = img.to(device), mask.to(device)
        logits = model(img)
        if isinstance(logits, list):
            logits = logits[-1]
        pred = (torch.sigmoid(logits) > 0.5).float()
        p, r, f1 = relaxed_scores(pred, mask, tol=1)
        _, _, f2 = relaxed_scores(pred, mask, tol=2)
        agg["p1"] += p; agg["r1"] += r; agg["f1"] += f1; agg["f2"] += f2
        agg["iou"] += exact_iou(pred, mask)
        agg["len_km"] += length_km(mask, res_m)
        agg["n"] += 1
    n = max(1, agg["n"])
    return {k: v / n for k, v in agg.items() if k != "n"}


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    model = build_model(args.model, in_ch=args.in_ch,
                        input_upsample=args.input_upsample,
                        deep_supervision=(args.model == "unet++"),
                        norm=args.norm, fm_kernel=args.fm_kernel).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={n_params/1e6:.2f}M device={device}")

    train_loader, val_loader = build_loaders(args)
    criterion = RoadLoss(pos_weight=args.pos_weight,
                         w_focal=args.w_focal, w_cldice=args.w_cldice)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    log_path = out / "log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_f1", "val_f1_tol2",
                               "val_precision", "val_recall", "val_iou",
                               "val_len_km", "seconds"])

    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        n_batches = 0
        for i, (img, mask) in enumerate(train_loader):
            if args.steps_per_epoch and i >= args.steps_per_epoch:
                break
            img, mask = img.to(device), mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(img)
                if isinstance(logits, list):
                    loss = sum(criterion(o, mask)[0] for o in logits) / len(logits)
                else:
                    loss = criterion(logits, mask)[0]
            scaler.scale(loss / args.accum).backward()
            if (i + 1) % args.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            total += float(loss)
            n_batches += 1
        sched.step()
        m = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(f"epoch {epoch:3d} loss {total/max(1, n_batches):.4f} "
              f"val F1 {m['f1']:.3f} (tol2 {m['f2']:.3f}) "
              f"P {m['p1']:.3f} R {m['r1']:.3f} IoU {m['iou']:.3f} "
              f"({dt:.1f}s)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, total / max(1, n_batches), m["f1"],
                                   m["f2"], m["p1"], m["r1"], m["iou"],
                                   m["len_km"], round(dt, 1)])
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "metrics": m}, out / "best.pt")
    print(f"best val F1 {best_f1:.3f} -> {out/'best.pt'}")
    return best_f1


if __name__ == "__main__":
    main()
