"""Recompile per-district Sentinel-2 cuts back into seamless mosaics.

Self-contained (needs only numpy + tifffile): run it on a download of the
Hugging Face dataset `nepal-s2-2023-24-dry`.

Every district file is an exact, non-overlapping cut on its UTM zone's common
10 m grid, so recompiling is a verbatim copy of each district's pixels (its
_mask_uint8 == 1) into one canvas per zone - no resampling, no blending.

Examples:
    # whole of Nepal -> one mosaic per UTM zone (EPSG:32644 and EPSG:32645)
    python recompile_nepal.py --root ./nepal-s2-2023-24-dry --out ./mosaic

    # only the Terai belt, or a few districts, with sha256 check of inputs
    python recompile_nepal.py --root . --out ./terai --belt terai --verify
    python recompile_nepal.py --root . --out ./west --districts kaski syangja --what refl

Outputs per zone: nepal_<epsg>_refl_int16.tif (6 bands B02,B03,B04,B08,B11,B12,
nodata -32768), nepal_<epsg>_counts_uint16.tif (valid/snow/cloud-shadow counts,
nodata 0), nepal_<epsg>_district_uint8.tif (district id, 0 = none; ids in
nepal_<epsg>_districts.json). Mosaics are written uncompressed (memory-mapped,
whole-zone files are ~10-15 GB) unless --compress is given (needs RAM for the
whole canvas).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile

BELTS = ("himal", "pahad", "terai")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def geokeys_of(path):
    with tifffile.TiffFile(path) as t:
        tag = t.pages[0].tags.get(34735)
        return tuple(tag.value) if tag else None


def geotags(x0, ytop, nodata, geokeys):
    tags = [(33550, "d", 3, (10.0, 10.0, 0.0), False),
            (33922, "d", 6, (0.0, 0.0, 0.0, float(x0), float(ytop), 0.0), False),
            (42113, "s", 0, str(nodata), False)]
    if geokeys:
        tags.append((34735, "H", len(geokeys), geokeys, False))
    return tags


def find_districts(root, belts, names):
    out = []
    for belt in belts:
        for md in sorted((root / belt).glob("*/metadata.json")):
            m = json.loads(md.read_text())
            if names and m["district"] not in names:
                continue
            out.append((md.parent, m))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset root (contains himal/ pahad/ terai/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--belt", choices=BELTS, nargs="*", default=list(BELTS))
    ap.add_argument("--districts", nargs="*", default=None, help="district folder names")
    ap.add_argument("--what", choices=("refl", "counts", "all"), default="all")
    ap.add_argument("--verify", action="store_true", help="check sha256 of every input file")
    ap.add_argument("--compress", action="store_true", help="deflate output (needs RAM)")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = find_districts(root, args.belt, set(args.districts) if args.districts else None)
    if not ds:
        raise SystemExit("no district metadata.json found under " + str(root))
    if args.verify:
        bad = [(d.name, f) for d, m in ds for f, info in m["files"].items()
               if not (d / f).exists() or sha256(d / f) != info["sha256"]]
        if bad:
            raise SystemExit(f"sha256 mismatch / missing: {bad[:10]} ({len(bad)} total)")
        print(f"sha256 OK for {sum(len(m['files']) for _, m in ds)} files")

    zones = {}
    for d, m in ds:
        for p in m["parts"]:
            zones.setdefault(p["epsg"], []).append((d, m, p))
    for epsg, parts in sorted(zones.items()):
        x0 = min(p["transform"]["x0"] for _, _, p in parts)
        ytop = max(p["transform"]["ytop"] for _, _, p in parts)
        x1 = max(p["transform"]["x0"] + 10 * p["transform"]["shape"][1] for _, _, p in parts)
        yb = min(p["transform"]["ytop"] - 10 * p["transform"]["shape"][0] for _, _, p in parts)
        H, W = int(round((ytop - yb) / 10)), int(round((x1 - x0) / 10))
        print(f"EPSG:{epsg}: {len(parts)} district parts -> {H} x {W} px "
              f"({H * W / 1e4:.0f} km2 canvas)")
        tag0 = f"{parts[0][1]['district']}_{epsg}"
        gk = geokeys_of(parts[0][0] / f"{tag0}_mask_uint8.tif")
        ids = {}
        kinds = [("refl", 6, np.int16, -32768), ("counts", 3, np.uint16, 0)]
        kinds = [k for k in kinds if args.what in ("all", k[0])] + [("district", 1, np.uint8, 0)]
        for kind, nb, dt, nod in kinds:
            path = out / f"nepal_{epsg}_{'district_uint8' if kind == 'district' else kind + ('_int16' if kind == 'refl' else '_uint16')}.tif"
            if args.compress:
                canvas = np.full((nb, H, W), nod, dt)
            else:
                canvas = tifffile.memmap(path, shape=(nb, H, W), dtype=dt, photometric="minisblack",
                                         planarconfig="separate", bigtiff=True,
                                         extratags=geotags(x0, ytop, nod, gk))
                if nod:
                    for b in range(nb):
                        canvas[b].fill(nod)
            for i, (d, m, p) in enumerate(parts, start=1):
                t = p["transform"]; h, w = t["shape"]
                r0 = int(round((ytop - t["ytop"]) / 10)); c0 = int(round((t["x0"] - x0) / 10))
                tag = f"{m['district']}_{epsg}"
                mask = tifffile.imread(d / f"{tag}_mask_uint8.tif").reshape(h, w).astype(bool)
                win = (slice(None), slice(r0, r0 + h), slice(c0, c0 + w))
                if kind == "district":
                    ids[i] = m["district"]
                    canvas[0, r0:r0 + h, c0:c0 + w][mask] = i
                else:
                    src = tifffile.imread(d / f"{tag}_{kind}_{'int16' if kind == 'refl' else 'uint16'}.tif")
                    src = src.reshape(nb, h, w)
                    sub = canvas[win]
                    for b in range(nb):
                        sub[b][mask] = src[b][mask]
            if args.compress:
                tifffile.imwrite(path, canvas, photometric="minisblack", planarconfig="separate",
                                 compression="deflate", predictor=2, bigtiff=True,
                                 extratags=geotags(x0, ytop, nod, gk))
            else:
                canvas.flush(); del canvas
            print(f"  wrote {path.name}")
        (out / f"nepal_{epsg}_districts.json").write_text(json.dumps(
            dict(crs=f"EPSG:{epsg}", x0=x0, ytop=ytop, pixel=10.0, shape=[H, W],
                 district_ids=ids), indent=1))


if __name__ == "__main__":
    main()
