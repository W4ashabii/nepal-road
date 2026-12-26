"""Extract OSM roads from a Geofabrik .osm.pbf into a road shapefile.

Reproduces the schema of the Bajhang shapefile (see
~/Downloads/bajhang_roads/bajhang_roads.dbf): the 15 highway classes and
the major/minor/track grouping. Clips ways to a square box around a
centre point.

Usage:
    python scripts/osm_roads_to_shp.py --pbf data/raw/osm/nepal-261219.osm.pbf \
        --center 27.60,84.55 --box-km 50 --out data/raw/osm/chitwan_roads.shp
"""
import argparse
import math
from pathlib import Path

import numpy as np
import osmium

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "tertiary_link", "secondary_link", "primary_link", "motorway_link",
           "residential", "living_street", "unclassified", "service", "track",
           "road"]
GROUPS = {
    "major": {"motorway", "trunk", "primary", "secondary", "motorway_link",
              "primary_link", "secondary_link"},
    "minor": {"tertiary", "tertiary_link", "residential", "living_street",
              "unclassified", "service", "road"},
    "track": {"track"},
}
M_PER_DEG_LAT = 110574.0
M_PER_DEG_LON = 111320.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--center", required=True, help="lat,lon of the box centre")
    ap.add_argument("--box-km", type=float, default=50.0)
    ap.add_argument("--out", required=True, help="output .shp (WGS84)")
    args = ap.parse_args()

    lat0, lon0 = (float(v) for v in args.center.split(","))
    half = args.box_km * 1000 / 2
    dlat = half / M_PER_DEG_LAT
    dlon = half / (M_PER_DEG_LON * math.cos(math.radians(lat0)))
    box = (lon0 - dlon, lat0 - dlat, lon0 + dlon, lat0 + dlat)
    print(f"clip box: lon {box[0]:.4f}..{box[2]:.4f}, lat {box[1]:.4f}..{box[3]:.4f} "
          f"(50x50 km centred on {lat0},{lon0})")

    ways = []

    class Handler(osmium.SimpleHandler):
        def way(self, w):
            hw = w.tags.get("highway")
            if hw not in CLASSES:
                return
            try:
                coords = [(n.lon, n.lat) for n in w.nodes]
            except osmium.InvalidLocationError:
                return
            if len(coords) < 2:
                return
            xs = [x for x, _ in coords]; ys = [y for _, y in coords]
            if max(xs) < box[0] or min(xs) > box[2] or max(ys) < box[1] or min(ys) > box[3]:
                return
            # clip each segment to the box
            out = []
            for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
                # Liang-Barsky
                dx, dy = x2 - x1, y2 - y1
                t0, t1 = 0.0, 1.0
                ok = True
                for p, q in ((-dx, x1 - box[0]), (dx, box[2] - x1),
                             (-dy, y1 - box[1]), (dy, box[3] - y1)):
                    if p == 0:
                        if q < 0:
                            ok = False
                            break
                    else:
                        t = q / p
                        if p < 0:
                            t0 = max(t0, t)
                        else:
                            t1 = min(t1, t)
                        if t0 > t1:
                            ok = False
                            break
                if ok and t1 > t0:
                    seg = [(x1 + t0 * dx, y1 + t0 * dy), (x1 + t1 * dx, y1 + t1 * dy)]
                    if out and abs(out[-1][0] - seg[0][0]) < 1e-12 and abs(out[-1][1] - seg[0][1]) < 1e-12:
                        out.append(seg[1])
                    else:
                        if len(out) > 1:
                            ways.append((w.id, hw, w.tags.get("name") or "", out))
                        out = seg
            if len(out) > 1:
                ways.append((w.id, hw, w.tags.get("name") or "", out))

    h = Handler()
    h.apply_file(args.pbf, locations=True)

    from nrt.shp_write import write_road_shapefile
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    lines = []
    for osm_id, hw, name, coords in ways:
        length = sum(math.hypot((b[0] - a[0]) * M_PER_DEG_LON * math.cos(math.radians(lat0)),
                               (b[1] - a[1]) * M_PER_DEG_LAT)
                     for a, b in zip(coords, coords[1:]))
        records.append({"osm_id": str(osm_id), "highway": hw, "name": name,
                        "length_m": round(length, 1)})
        lines.append(coords)
    write_road_shapefile(str(out), lines, records)

    total = sum(r["length_m"] for r in records) / 1000
    area = args.box_km ** 2
    print(f"{len(lines)} way segments, {total:.0f} km road "
          f"({total / area:.3f} km/km2 in the {area:.0f} km2 box)")
    for g, hws in GROUPS.items():
        k = sum(r["length_m"] for r in records if r["highway"] in hws) / 1000
        print(f"  {g:6s}: {k:8.1f} km")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
