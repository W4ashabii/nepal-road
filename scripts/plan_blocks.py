"""Plan 50x50 km export blocks over whole districts (plan only, no export).

Reads the district polygons from scripts/district_boundaries.py, projects each
to UTM, cuts a 50 km grid (aligned to multiples of 50 km) and, for every block
that intersects the district, reports the requested bbox (the bbox of the
district part, snapped out to 10 m) and its billed area.

Usage:
    .venv/bin/python scripts/plan_blocks.py \
        --boundaries outputs/v2/plan/boundaries \
        --out outputs/v2/plan --credits-per-km2 0.18
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrt.utm import epsg_for  # noqa: E402

BLOCK_M = 50_000


def snap(v, lo):
    """Snap an extent outward to the 10 m grid (lo=True -> floor, else ceil)."""
    return (math.floor(v / 10) if lo else math.ceil(v / 10)) * 10


def touches(a, b, tol=1.0):
    """Bounding boxes share an edge/corner (or overlap)."""
    return (a["e0"] <= b["e1"] + tol and b["e0"] <= a["e1"] + tol and
            a["n0"] <= b["n1"] + tol and b["n0"] <= a["n1"] + tol)


def finalize(b, rate):
    b["width_km"] = (b["e1"] - b["e0"]) / 1000
    b["height_km"] = (b["n1"] - b["n0"]) / 1000
    b["billed_km2"] = (b["e1"] - b["e0"]) * (b["n1"] - b["n0"]) / 1e6
    b["credits"] = round(b["billed_km2"] * rate, 1)


def union_billed(a, b):
    return ((max(a["e1"], b["e1"]) - min(a["e0"], b["e0"])) *
            (max(a["n1"], b["n1"]) - min(a["n0"], b["n0"])) / 1e6)


def merge_small(blocks, threshold, rate):
    """Merge every block under `threshold` billed km2 into the touching
    neighbour that adds the least billed area (repeat until none is left)."""
    blocks = [dict(b) for b in blocks]
    while True:
        small = [b for b in blocks if b["billed_km2"] < threshold]
        if not small or len(blocks) == 1:
            break
        b = min(small, key=lambda x: x["billed_km2"])
        nbs = [c for c in blocks if c is not b and touches(b, c)]
        if not nbs:
            break
        tgt = min(nbs, key=lambda c: union_billed(b, c) - c["billed_km2"])
        tgt["e0"] = min(tgt["e0"], b["e0"]); tgt["n0"] = min(tgt["n0"], b["n0"])
        tgt["e1"] = max(tgt["e1"], b["e1"]); tgt["n1"] = max(tgt["n1"], b["n1"])
        tgt["district_km2"] += b["district_km2"]
        tgt["merged_from"] = tgt["merged_from"] + [b["block"]] + b["merged_from"]
        blocks.remove(b)
        finalize(tgt, rate)
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", default="outputs/v2/plan/boundaries")
    ap.add_argument("--out", default="outputs/v2/plan")
    ap.add_argument("--block-km", type=float, default=50.0)
    ap.add_argument("--credits-per-km2", type=float, default=0.18,
                    help="provisional; replace with the rate measured from the "
                         "CDSE balance after Stage 0")
    ap.add_argument("--min-km2", type=float, default=0.1,
                    help="skip blocks whose district intersection is smaller")
    ap.add_argument("--merge-below-km2", type=float, default=0.0,
                    help="merge blocks under this billed area into a neighbour")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    block = args.block_km * 1000

    plan = {}
    for gj in sorted(Path(args.boundaries).glob("*.geojson")):
        name = gj.stem
        geom_ll = shape(json.loads(gj.read_text())["features"][0]["geometry"])
        lon, lat = geom_ll.centroid.x, geom_ll.centroid.y
        epsg = epsg_for(lon, lat)
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        geom = shp_transform(tr.transform, geom_ll)
        minx, miny, maxx, maxy = geom.bounds
        i0 = math.floor(minx / block); j0 = math.floor(miny / block)
        i1 = math.floor(maxx / block); j1 = math.floor(maxy / block)
        blocks = []
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                bx0, by0 = i * block, j * block
                cell = shape({"type": "Polygon", "coordinates": [[
                    (bx0, by0), (bx0 + block, by0), (bx0 + block, by0 + block),
                    (bx0, by0 + block), (bx0, by0)]]})
                inter = geom.intersection(cell)
                km2_in = inter.area / 1e6
                if km2_in < args.min_km2:
                    continue
                ex0, ey0, ex1, ey1 = inter.bounds
                e0, n0 = snap(ex0, True), snap(ey0, True)
                e1, n1 = snap(ex1, False), snap(ey1, False)
                b = dict(block=f"{name}_{i:03d}_{j:03d}", district=name,
                         crs=f"EPSG:{epsg}", utm_zone=int(f"{epsg}"[-2:]),
                         e0=e0, n0=n0, e1=e1, n1=n1,
                         district_km2=km2_in, merged_from=[], status="pending")
                finalize(b, args.credits_per_km2)
                blocks.append(b)
        if args.merge_below_km2 > 0:
            blocks = merge_small(blocks, args.merge_below_km2, args.credits_per_km2)
        blocks.sort(key=lambda b: b["block"])
        plan[name] = dict(epsg=epsg, district_km2=geom.area / 1e6,
                          n_blocks=len(blocks),
                          billed_km2=round(sum(b["billed_km2"] for b in blocks), 1),
                          credits=round(sum(b["credits"] for b in blocks), 1),
                          blocks=blocks)

    (out / "blocks.json").write_text(json.dumps(
        dict(credits_per_km2=args.credits_per_km2, block_km=args.block_km,
             districts=plan), indent=1))

    md = [f"# Stage 1 block plan ({args.block_km:g} km grid, rate "
          f"{args.credits_per_km2} credits/km2, merge below "
          f"{args.merge_below_km2:g} km2)", "",
          "| district | CRS | district km2 | blocks | billed km2 | provisional credits |",
          "|---|---|---|---|---|---|"]
    for name, d in plan.items():
        md.append(f"| {name} | EPSG:{d['epsg']} | {d['district_km2']:.1f} | "
                  f"{d['n_blocks']} | {d['billed_km2']:.1f} | {d['credits']:.1f} |")
    tot_km2 = sum(d["billed_km2"] for d in plan.values())
    tot_cr = sum(d["credits"] for d in plan.values())
    md += ["", f"Total billed {tot_km2:.1f} km2 -> {tot_cr:.1f} credits "
               f"(provisional rate).", ""]
    for name, d in plan.items():
        md += [f"## {name} (EPSG:{d['epsg']})", "",
               "| block | E0..E1 | N0..N1 | km | billed km2 | district km2 | credits |",
               "|---|---|---|---|---|---|---|"]
        for b in d["blocks"]:
            extra = (f" (+{', '.join(b['merged_from'])})"
                     if b.get("merged_from") else "")
            md.append(f"| {b['block']}{extra} | {b['e0']:.0f}..{b['e1']:.0f} | "
                      f"{b['n0']:.0f}..{b['n1']:.0f} | "
                      f"{b['width_km']:.1f}x{b['height_km']:.1f} | "
                      f"{b['billed_km2']:.1f} | {b['district_km2']:.1f} | "
                      f"{b['credits']:.1f} |")
        md.append("")
    (out / "blocks.md").write_text("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
