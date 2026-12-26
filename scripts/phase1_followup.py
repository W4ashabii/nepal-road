"""Phase 1 follow-up (no training): random review sheet, longer post-processing
sweep with validation-chosen cutoff, class recall before/after.

Validation inference runs on CPU so the overnight GPU chain is not disturbed.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
import run_all_v2b as D  # noqa: E402
import run_all_v2 as R  # noqa: E402

R.build = D.ORIG_BUILD  # undo the variant patch imported from run_all_v2b
torch.set_num_threads(8)
WORK = D.WORK
CMP = WORK / "compare"
TILES = ROOT / "outputs/v2/tiles"
CUTS = [0, 50, 100, 200, 300, 500]
label = D.label_components


def tile_class(tid):
    block, rc = tid.rsplit("_r", 1); row, col = rc.split("_c")
    return np.load(TILES / block / f"r{int(row):04d}_c{int(col):04d}" / "mask_classes.npy")[0]


def comp_mask(tid, k, thr, rid):
    img, osm, val = D.tile_arrays(tid)
    pr = (D.load_pred(rid, tid) > thr) & val
    far = pr & ~D.dilate_np(osm, 3)
    lab = label(far)
    return lab == k, img, osm, val


def random_review():
    rng = np.random.default_rng(0)
    out = []
    for split, rid, n_take in (("a", "unetpp_splita_s0", 50), ("b", "unetpp_splitb_s0", 30)):
        sp = R.load_split(split); thr = D.chosen_threshold(rid)
        sel, seen, all_sizes = [], 0, []
        for tid in sp["test"]:
            img, osm, val = D.tile_arrays(tid)
            pr = (D.load_pred(rid, tid) > thr) & val
            far = pr & ~D.dilate_np(osm, 3)
            if not far.any():
                continue
            lab = label(far); sizes = np.bincount(lab.ravel())
            for k in range(1, lab.max() + 1):
                n = int(sizes[k]); seen += 1; all_sizes.append(n)
                item = dict(n=n, tid=tid, k=k)
                if len(sel) < n_take:
                    sel.append(item)
                else:
                    j = int(rng.integers(0, seen))
                    if j < n_take:
                        sel[j] = item
        for i, it in enumerate(sel):
            m, img, osm, val = comp_mask(it["tid"], it["k"], thr, rid)
            rr, cc = np.where(m)
            r0, r1 = max(0, rr.min() - 8), min(128, rr.max() + 9)
            c0, c1 = max(0, cc.min() - 8), min(128, cc.max() + 9)
            p = D.rgb_panel(img[:, r0:r1, c0:c1], val[r0:r1, c0:c1])
            mm = m[r0:r1, c0:c1]; outline = D.dilate_np(mm, 1) & ~mm
            ov = p.copy(); ov[mm] = [0, 1, 0]; ov[outline] = [1, 0, 0]
            gap = np.ones((p.shape[0], 3, 3)) * 0.2
            fig = np.concatenate([p, gap, ov], axis=1)
            from PIL import Image
            Image.fromarray((fig * 255).astype(np.uint8)).save(CMP / f"review_random_{split}_{i:03d}.png")
            prob = D.load_pred(rid, it["tid"])
            ys, xs = np.where(m)
            pr2 = np.stack([xs - xs.mean(), ys - ys.mean()]); ev = np.sort(np.linalg.eigvalsh(np.cov(pr2)))[::-1]
            ratio = (ev[1] / max(ev[0], 1e-9)) ** 0.5
            out.append(dict(id=f"rand_{split}_{i:03d}", tile=it["tid"],
                            length_m=round(it["n"] * 10 / 3, 1),
                            mean_probability=round(float(prob[m].mean()), 4),
                            aspect_ratio=round(ratio, 3), linear_like=int(ratio < 0.25),
                            real="", false_positive="", unclear="", sample="random"))
        a = np.array(all_sizes)
        top = np.sort(a)[-100:] if len(a) >= 100 else a
        print(f"random review {split}: {seen} components total; all sizes "
              f"p25 {np.percentile(a,25):.0f} median {np.median(a):.0f} "
              f"p90 {np.percentile(a,90):.0f} p99 {np.percentile(a,99):.0f} max {a.max()}; "
              f"top100 min {top.min()}; random sample min {min(x['n'] for x in sel)} "
              f"median {np.median([x['n'] for x in sel]):.0f}")
    # merge with the existing top sheet, adding the sample column
    rows = []
    p = WORK / "review.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p)))
        for r in rows:
            r["sample"] = "top"
    fields = list(rows[0]) if rows else list(out[0])
    for r in out:
        rows.append(r)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"review.csv: {len(rows)} rows (top + random)")


def val_cutoff(rid, split):
    sp = R.load_split(split)
    mean, std = sp["normalization"]["mean"], sp["normalization"]["std"]
    model = R.build("unetpp" if "unetpp" in rid else "unet").cpu()
    ck = torch.load(ROOT / "outputs/v2/runs/runs" / rid / "best.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    thr = D.chosen_threshold(rid)
    ds = R.TileDataset(sp["val"], mean, std)
    dl = torch.utils.data.DataLoader(ds, batch_size=8)
    accs = {c: R.Acc() for c in CUTS}
    with torch.no_grad():
        for img, mask, valid in dl:
            prob = torch.sigmoid(model(img))
            for j in range(img.shape[0]):
                v = valid[j:j + 1] > 0
                pr = (prob[j:j + 1] > thr) & v
                tgt = (mask[j:j + 1] > 0) & v
                lab = label(pr[0, 0].numpy()); sizes = np.bincount(lab.ravel())
                for c in CUTS:
                    keep = pr.clone()
                    if c:
                        keep &= ~torch.from_numpy(np.isin(lab, np.flatnonzero(sizes * 10 / 3 < c)))[None, None]
                    accs[c].add(keep, tgt, v)
    f1 = {c: accs[c].metrics()["f1"] for c in CUTS}
    best = max(f1, key=f1.get)
    return best, f1


def postprocess_extended():
    rows = []
    for split in ("a", "b", "c"):
        for m in ("unetpp", "unet"):
            rid = f"{m}_split{split}_s0"
            if not (ROOT / "outputs/v2/runs/runs" / rid / "pred").exists():
                continue
            best, vf1 = val_cutoff(rid, split)
            sp = R.load_split(split); thr = D.chosen_threshold(rid)
            accs = {c: R.Acc() for c in CUTS}
            for tid in sp["test"]:
                img, osm, val = D.tile_arrays(tid)
                cls = tile_class(tid)
                pr = (D.load_pred(rid, tid) > thr) & val
                tgt = torch.from_numpy(osm)[None, None] & torch.from_numpy(val)[None, None]
                v = torch.from_numpy(val)[None, None]
                cl = torch.from_numpy(cls)[None]
                lab = label(pr); sizes = np.bincount(lab.ravel())
                for c in CUTS:
                    keep = pr.copy()
                    if c:
                        keep &= ~np.isin(lab, np.flatnonzero(sizes * 10 / 3 < c))
                    accs[c].add(torch.from_numpy(keep)[None, None], tgt, v, cl)
            met = {c: accs[c].metrics() for c in CUTS}
            for c in CUTS:
                mm = met[c]
                rows.append(dict(split=split, run=rid, cutoff_m=c,
                                 val_f1=round(vf1[c], 4),
                                 test_f1=round(mm["f1"], 4),
                                 precision=round(mm["precision"], 4),
                                 recall=round(mm["recall"], 4),
                                 rec_major=round(mm["class_recall"]["major"], 4),
                                 rec_minor=round(mm["class_recall"]["minor"], 4),
                                 rec_track=round(mm["class_recall"]["track"], 4)))
            print(f"{rid}: val-best cutoff {best} m; test @0 {met[0]['f1']:.4f} "
                  f"@100 {met[100]['f1']:.4f} @200 {met[200]['f1']:.4f} "
                  f"@best({best}) {met[best]['f1']:.4f} | track recall "
                  f"{met[0]['class_recall']['track']:.3f} -> {met[best]['class_recall']['track']:.3f}")
    with open(WORK / "postprocess_extended.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def add_sentence():
    s = ("The PCA aspect-ratio rule flags any elongated component, including "
         "real roads, so it is not a terrace or channel indicator.\n")
    for p in (WORK / "PHASE_1_REPORT.md", ROOT / "outputs/v2/MORNING_REPORT_2.md"):
        if p.exists():
            with open(p, "a") as f:
                f.write("\n" + s)


if __name__ == "__main__":
    random_review()
    postprocess_extended()
    add_sentence()
