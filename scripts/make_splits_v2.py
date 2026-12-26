"""Stage 3b: splits, gaps, normalization and per-split statistics.

Reads outputs/v2/tiles/tiles.csv (scripts/make_tiles_v2.py) and writes:
  outputs/v2/splits/split_a_kaski_to_bajhang.json
  outputs/v2/splits/split_b_bajhang_to_kaski.json
  outputs/v2/splits/split_c_kaski_bajhang_to_chitwan.json
  outputs/v2/splits/split_d_fold{0..4}.json
  outputs/v2/splits/splits_summary.md
and updates configs/recipe_v2.json and outputs/v2/README.md.

Rules: val = 15% of the training area by 5 km blocks; train tiles within 500 m
of a val (or, in folds, test) block are dropped. Train tiles: >= 50 road px
plus a random 5% of road-free tiles; val/test keep every valid tile.
Normalization: per-band mean/std over train tiles, valid pixels only,
clipped DN/10000.
"""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "outputs/v2/tiles"
SPLITS = ROOT / "outputs/v2/splits"
BLOCK5 = 5000
GAP = 500
MIN_ROAD = 50
EMPTY_FRAC = 0.05
VAL_FRAC = 0.15
SEED = 0


def load_tiles():
    rows = list(csv.DictReader(open(TILES / "tiles.csv")))
    for r in rows:
        for k in ("row", "col", "valid_px", "road_px", "road_px_total",
                  "major_px", "minor_px", "track_px", "road_tile"):
            r[k] = int(r[k])
        for k in ("x0", "ytop", "valid_share", "snow_excluded_share", "road_share_valid"):
            r[k] = float(r[k])
        r["block5"] = (r["district"], int((r["x0"] + 640) // BLOCK5),
                       int((r["ytop"] - 640) // BLOCK5))
        r["rect"] = (r["x0"], r["ytop"] - 1280, r["x0"] + 1280, r["ytop"])
    return rows


def rect_dist(a, b):
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(dx, dy)


def block_rect(k):
    _, i, j = k
    return (i * BLOCK5, j * BLOCK5, (i + 1) * BLOCK5, (j + 1) * BLOCK5)


def pick_blocks(area, frac, rng, exclude=()):
    cnt = Counter(t["block5"] for t in area)
    blocks = sorted(b for b in cnt if b not in exclude)
    rng.shuffle(blocks)
    target, acc, out = frac * len(area), 0, set()
    for b in blocks:
        if acc >= target:
            break
        out.add(b); acc += cnt[b]
    return out, acc / max(1, len(area))


def gap_filter(tiles, blockers):
    """Drop tiles closer than GAP metres to any blocker tile."""
    rects = sorted(b["rect"] for b in blockers)
    kept, dropped = [], 0
    for t in tiles:
        hit = False
        for r in rects:
            if r[0] - t["rect"][2] >= GAP:
                break
            if rect_dist(t["rect"], r) < GAP:
                hit = True
                break
        if hit:
            dropped += 1
        else:
            kept.append(t)
    return kept, dropped


def overlaps(items):
    """Pairs of overlapping tile rectangles (same CRS)."""
    by = defaultdict(list)
    for t in items:
        by[t["crs"]].append((t["rect"][0], t["rect"][1], t["rect"][2], t["rect"][3], t["tile"]))
    bad = []
    for _, its in by.items():
        its.sort(); active = []
        for it in its:
            active = [a for a in active if a[2] > it[0]]
            for a in active:
                if a[1] < it[3] and it[1] < a[3]:
                    bad.append((a[4], it[4]))
            active.append(it)
    return bad


def min_gap(A, B):
    if not A or not B:
        return float("inf")
    rb = [b["rect"] for b in B]
    # coarse prefilter on x to keep it fast
    rb.sort()
    best = float("inf")
    for a in A:
        for r in rb:
            if r[0] - a["rect"][2] > best:
                break
            best = min(best, rect_dist(a["rect"], r))
    return best


def normalize(train):
    s = np.zeros(6); ss = np.zeros(6); n = 0
    for t in train:
        d = TILES / t["block"] / f"r{t['row']:04d}_c{t['col']:04d}"
        img = np.clip(np.load(d / "image.npy").astype(np.float32) / 10000.0, 0, None)
        v = np.load(d / "valid.npy")[0] > 0
        if not v.any():
            continue
        x = img[:, v]
        s += x.sum(1); ss += (x ** 2).sum(1); n += v.sum()
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 1e-12))
    return mean.tolist(), std.tolist()


def stats(tiles):
    if not tiles:
        return dict(n=0)
    road = sum(t["road_px"] for t in tiles)
    area = sum(t["valid_px"] for t in tiles)
    cls = {k: sum(t[f"{k}_px"] for t in tiles) for k in ("major", "minor", "track")}
    return dict(n=len(tiles), road_px=road,
                road_share=road / max(1, area),
                tiles_ge1pct=sum(t["road_share_valid"] >= 0.01 for t in tiles),
                class_share={k: v / max(1, road) for k, v in cls.items()},
                snow_excluded_area=float(np.average(
                    [t["snow_excluded_share"] for t in tiles],
                    weights=[t["valid_px"] for t in tiles])),
                road_free=sum(t["road_px"] == 0 for t in tiles),
                road_tiles=sum(t["road_tile"] for t in tiles))


def make_split(name, tiles, train_d, test_d, rng, seed_info):
    area = [t for t in tiles if t["district"] in train_d]
    val_blocks, val_frac = pick_blocks(area, VAL_FRAC, rng)
    val = [t for t in area if t["block5"] in val_blocks]
    rest = [t for t in area if t["block5"] not in val_blocks]
    rest, gap_dropped = gap_filter(rest, val)
    train = [t for t in rest if t["road_px"] >= MIN_ROAD or
             (t["road_px"] == 0 and rng.random() < EMPTY_FRAC)]
    test = [t for t in tiles if t["district"] in test_d]
    if not any(t["road_px"] > 0 for t in test):
        raise SystemExit(f"STOP: split {name} test has no road pixels")
    for A, B, lab in ((train, val, "train/val"), (train, test, "train/test"),
                      (val, test, "val/test")):
        idsA = {t["tile"] for t in A}
        cross = [p for p in overlaps(A + B) if (p[0] in idsA) != (p[1] in idsA)]
        if cross:
            raise SystemExit(f"STOP: split {name} {lab} overlaps: {cross[:3]}")
    gap = min_gap(train, val)
    if gap < GAP - 1e-6:
        raise SystemExit(f"STOP: split {name} train/val gap {gap:.1f} m < {GAP}")
    mean, std = normalize(train)
    out = dict(name=name, seeds=seed_info, train_districts=sorted(train_d),
               test_districts=sorted(test_d), val_frac_actual=round(val_frac, 4),
               gap_dropped_tiles=gap_dropped, min_train_val_gap_m=round(gap, 1),
               normalization=dict(mean=mean, std=std,
                                  note="per band, train tiles, valid px, DN/10000 clipped at 0"),
               train=[t["tile"] for t in train], val=[t["tile"] for t in val],
               test=[t["tile"] for t in test],
               val_blocks=sorted("|".join(map(str, b)) for b in val_blocks),
               stats=dict(train=stats(train), val=stats(val), test=stats(test)))
    (SPLITS / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(f"{name:28s} train {len(train):5d}  val {len(val):5d}  test {len(test):5d}  "
          f"val {val_frac*100:.1f}%  gap {gap:.0f} m  gap-dropped {gap_dropped}")
    return out


def make_folds(tiles, rng):
    folds = defaultdict(list)
    for dname in sorted({t["district"] for t in tiles}):
        blocks = sorted({t["block5"] for t in tiles if t["district"] == dname})
        rng.shuffle(blocks)
        load = Counter()
        for b in blocks:
            f = min(range(5), key=lambda k: load[k])
            folds[f].append(b); load[f] += sum(1 for t in tiles if t["block5"] == b)
    outs = []
    for f in range(5):
        test_blocks = set(folds[f])
        rest_area = [t for t in tiles if t["block5"] not in test_blocks]
        val_blocks, val_frac = pick_blocks(rest_area, VAL_FRAC, rng)
        val = [t for t in rest_area if t["block5"] in val_blocks]
        test = [t for t in tiles if t["block5"] in test_blocks]
        rest = [t for t in rest_area if t["block5"] not in val_blocks]
        rest, gap_dropped = gap_filter(rest, val + test)
        train = [t for t in rest if t["road_px"] >= MIN_ROAD or
                 (t["road_px"] == 0 and rng.random() < EMPTY_FRAC)]
        if not any(t["road_px"] > 0 for t in test):
            raise SystemExit(f"STOP: fold {f} test has no road pixels")
        for A, B, lab in ((train, val, "train/val"), (train, test, "train/test")):
            cross = [p for p in overlaps(A + B)
                     if (p[0] in {t['tile'] for t in A}) != (p[1] in {t['tile'] for t in A})]
            if cross:
                raise SystemExit(f"STOP: fold {f} {lab} overlaps: {cross[:3]}")
        gap_v = min_gap(train, val); gap_t = min_gap(train, test)
        if min(gap_v, gap_t) < GAP - 1e-6:
            raise SystemExit(f"STOP: fold {f} gap {min(gap_v, gap_t):.1f} m < {GAP}")
        mean, std = normalize(train)
        out = dict(name=f"split_d_fold{f}", seeds=dict(split_seed=SEED, fold=f),
                   train_districts="all except test blocks", test_districts="fold blocks",
                   val_frac_actual=round(val_frac, 4), gap_dropped_tiles=gap_dropped,
                   min_train_val_gap_m=round(gap_v, 1), min_train_test_gap_m=round(gap_t, 1),
                   normalization=dict(mean=mean, std=std),
                   train=[t["tile"] for t in train], val=[t["tile"] for t in val],
                   test=[t["tile"] for t in test],
                   test_blocks=sorted("|".join(map(str, b)) for b in test_blocks),
                   stats=dict(train=stats(train), val=stats(val), test=stats(test)))
        (SPLITS / f"{out['name']}.json").write_text(json.dumps(out, indent=1))
        print(f"{out['name']:28s} train {len(train):5d}  val {len(val):5d}  test {len(test):5d}  "
              f"gap val {gap_v:.0f} m test {gap_t:.0f} m")
        outs.append(out)
    return outs


def summary(splits):
    lines = ["# v2 split summary", "",
             "Normalization is per split from train tiles (valid px, DN/10000 clipped at 0).",
             "", "| split | train | val | test | test road px | test road-free tiles | "
             "val % | train/val gap m |", "|---|---|---|---|---|---|---|---|"]
    for s in splits:
        st = s["stats"]
        lines.append(f"| {s['name']} | {st['train']['n']} | {st['val']['n']} | "
                     f"{st['test']['n']} | {st['test'].get('road_px', 0)} | "
                     f"{st['test'].get('road_free', 0)} | "
                     f"{s['val_frac_actual']*100:.1f}% | {s['min_train_val_gap_m']} |")
    lines += ["", "Per-split detail (road share over valid px; class shares of road px):", ""]
    for s in splits:
        lines.append(f"## {s['name']}")
        for part in ("train", "val", "test"):
            x = s["stats"][part]
            cs = x.get("class_share", {})
            lines.append(f"- {part}: {x['n']} tiles, road {x['road_share']*100:.3f}% of valid px, "
                         f"{x['tiles_ge1pct']} tiles >=1% road, class major/minor/track "
                         f"{cs.get('major',0)*100:.1f}/{cs.get('minor',0)*100:.1f}/"
                         f"{cs.get('track',0)*100:.1f}%, snow-excluded {x['snow_excluded_area']*100:.2f}%, "
                         f"road-free {x['road_free']}")
        lines.append("")
    (SPLITS / "splits_summary.md").write_text("\n".join(lines) + "\n")


def update_recipe(splits):
    p = ROOT / "configs/recipe_v2.json"
    cfg = json.loads(p.read_text())
    cfg["tiling"] = dict(tile_px=128, stride_px=128, min_valid_share=0.5,
                         train_keep=">=50 road px + 5% random road-free",
                         val_test_keep="all valid tiles, road-only flag recorded",
                         blocks="per backend block grid, never spanning blocks",
                         overlap="strips assigned to one block (first by block id)")
    cfg["validity"] = dict(
        pixel_valid="refl != -32768 (not nodata, not rows 0-1, not out of range), "
                    "quality mask != 0, not snow-excluded",
        snow_excluded="snow_count > 0.30*valid_count or valid_count < 5",
        note="valid mask is never a model input")
    cfg["model_input"] = "6 bands, DN/10000 clipped at 0, then per-split normalization"
    cfg["splits"] = {s["name"]: f"outputs/v2/splits/{s['name']}.json"
                     for s in splits if s["name"].startswith(("split_a", "split_b", "split_c"))}
    cfg["normalization"] = {s["name"]: s["normalization"] for s in splits
                            if s["name"].startswith(("split_a", "split_b", "split_c"))}
    p.write_text(json.dumps(cfg, indent=1))


def write_readme(tiles):
    total = sum(f.stat().st_size for f in (ROOT / "outputs/v2").rglob("*") if f.is_file())
    lines = ["# outputs/v2", "",
             "Whole-district S2 exports and derived tiles for the v2 road-segmentation runs.",
             "", "```",
             "blocks/<block>/            raw int32 openEO.tif (kept) + refl int16 / counts uint16 /",
             "                            quality mask / metadata.json / recipe_v2.json / preview",
             "tiles/<block>/rNNNN_cNNNN/ image.npy (6,128,128 int16), mask.npy (roads),",
             "                            mask_classes.npy (1 MAJOR, 2 MINOR, 3 TRACK), valid.npy",
             "tiles/tiles.csv            per-tile metadata (grid, road/class/valid/snow counts)",
             "splits/                    split_a/b/c and split_d_fold0..4 JSON + splits_summary.md",
             "tile_checks/               8 RGB+mask+valid visual checks per district",
             "plan/                      block plan, district boundaries, adjacency rule",
             "stage0/                    Stage 0 recipe-test exports",
             "```", "",
             f"Tiles and blocks currently use about **{total/1e9:.2f} GB**.", "",
             "No TIFF or npy files are committed (outputs/ is gitignored)."]
    (ROOT / "outputs/v2/README.md").write_text("\n".join(lines) + "\n")


def main():
    SPLITS.mkdir(parents=True, exist_ok=True)
    tiles = load_tiles()
    print(f"{len(tiles)} tiles, {len({t['block'] for t in tiles})} blocks")
    rng = np.random.default_rng(SEED)
    si = dict(split_seed=SEED, empty_negative_seed=SEED, fold_seed=SEED)
    splits = [
        make_split("split_a_kaski_to_bajhang", tiles, {"kaski"}, {"bajhang"}, rng, si),
        make_split("split_b_bajhang_to_kaski", tiles, {"bajhang"}, {"kaski"}, rng, si),
        make_split("split_c_kaski_bajhang_to_chitwan", tiles,
                   {"kaski", "bajhang"}, {"chitwan"}, rng, si),
    ]
    splits += make_folds(tiles, rng)
    summary(splits)
    update_recipe(splits)
    write_readme(tiles)
    print("wrote splits, summary, recipe and README")


if __name__ == "__main__":
    main()
