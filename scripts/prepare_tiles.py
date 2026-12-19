"""Rasterize OSM road shapefiles into 256x256 label tiles.

Usage:
    python scripts/prepare_tiles.py --district kaski \
        --shp /home/sid/Downloads/kaski_roads/kaski_roads.shp \
        --out data/processed/kaski

Writes one directory per tile:
    mask.npy   (1, 256, 256) float32
    meta.json  district, row/col, lon/lat bounds, category placeholder

Imagery is NOT included: export the dry-season Sentinel-2 composite for
each tile's bounds (Copernicus Data Space) and save it as image.npy with
shape (6, 256, 256). See README section 3.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrt.geo import cut_tiles, grid_for_shapes, rasterize_lines  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402

DEFAULT_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "tertiary_link", "secondary_link", "primary_link", "motorway_link",
    "residential", "living_street", "unclassified", "service", "track",
    "road",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--district", required=True)
    ap.add_argument("--shp", required=True)
    ap.add_argument("--dbf", default=None, help="defaults to the .dbf next to --shp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=10.0, help="metres per pixel")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--buffer-px", type=int, default=1,
                    help="label stroke half-width (1 -> 3 px roads)")
    ap.add_argument("--min-road-px", type=int, default=50)
    ap.add_argument("--keep-empty-frac", type=float, default=0.05)
    ap.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    args = ap.parse_args()

    _, shapes = read_shp(args.shp)
    dbf = args.dbf or str(Path(args.shp).with_suffix(".dbf"))
    _, recs = read_dbf(dbf)
    keep = set(args.classes)
    pairs = [(s, r) for s, r in zip(shapes, recs)
             if r and r.get("highway") in keep]
    shapes = [s for s, _ in pairs]
    print(f"{len(shapes)} segments after class filter ({len(keep)} classes)")

    grid = grid_for_shapes(shapes, res=args.res)
    mask = rasterize_lines(shapes, grid, buffer_px=args.buffer_px)
    print(f"grid {grid.width}x{grid.height} px at {args.res} m, "
          f"road pixels {mask.mean()*100:.2f}%")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    n = 0
    for row, col, tile in cut_tiles(mask, size=args.tile,
                                   min_road_px=args.min_road_px,
                                   keep_empty_frac=args.keep_empty_frac):
        d = out / f"t{row:05d}_{col:05d}"
        d.mkdir(exist_ok=True)
        np.save(d / "mask.npy", tile[None].astype(np.float32))
        west, south, east, north = grid.tile_bounds(row, col, args.tile)
        meta = {"district": args.district, "row": row, "col": col,
                "bounds": [west, south, east, north],
                "res_m": args.res, "road_px": int(tile.sum()),
                "category": None}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        manifest.append([d.name, row, col, west, south, east, north,
                         int(tile.sum())])
        n += 1
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "row", "col", "west", "south", "east", "north",
                    "road_px"])
        w.writerows(manifest)
    print(f"{n} tiles -> {out}  (imagery still to be exported per tile)")


if __name__ == "__main__":
    main()
