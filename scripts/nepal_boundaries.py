"""Nepal national + all district boundaries from the local OSM pbf.

Writes
  <out>/districts/<name>.geojson   every admin_level=6 district inside Nepal
  <out>/zones/nepal_z44.geojson     Nepal west of 84E (UTM 44N)
  <out>/zones/nepal_z45.geojson     Nepal east of 84E (UTM 45N)
  <out>/nepal.geojson, <out>/boundaries_summary.json

The zone files are what scripts/plan_blocks.py tiles (one pseudo-district per
UTM zone, so neighbouring districts never pay for the same pixels twice).

Usage:
    .venv/bin/python scripts/nepal_boundaries.py \
        --pbf data/raw/osm/nepal-261219.osm.pbf --out outputs/nepal/plan/boundaries
"""
import argparse
import json
import re
import sys
from pathlib import Path

import osmium
from pyproj import Geod
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from district_boundaries import stitch  # noqa: E402


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def build(members, ways, coords):
    outer, inner = [], []
    for typ, ref, role in members:
        if typ == "w" and ref in ways:
            (inner if role == "inner" else outer).append(ways[ref])
    polys = [Polygon([coords[n] for n in r]) for r in stitch(outer)
             if len(r) >= 4 and r[0] == r[-1] and all(n in coords for n in r)]
    holes = [Polygon([coords[n] for n in r]) for r in stitch(inner)
             if len(r) >= 4 and r[0] == r[-1] and all(n in coords for n in r)]
    g = unary_union([p.buffer(0) for p in polys])
    for h in holes:
        g = g.difference(h.buffer(0))
    n_open = sum(1 for r in stitch(outer) if r[0] != r[-1])
    return g, n_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "districts").mkdir(parents=True, exist_ok=True)
    (out / "zones").mkdir(parents=True, exist_ok=True)

    rels = {}  # id -> (kind, name, members)

    class RelH(osmium.SimpleHandler):
        def relation(self, r):
            t = r.tags
            if t.get("boundary") != "administrative":
                return
            lvl = t.get("admin_level")
            if lvl == "2" and t.get("ISO3166-1") == "NP":
                rels[r.id] = ("country", "nepal", [(m.type, m.ref, m.role) for m in r.members])
            elif lvl == "6":
                name = t.get("name:en") or t.get("name") or str(r.id)
                rels[r.id] = ("district", name, [(m.type, m.ref, m.role) for m in r.members])

    RelH().apply_file(args.pbf)
    if not any(k == "country" for k, _, _ in rels.values()):
        raise SystemExit("Nepal admin_level=2 relation (ISO3166-1=NP) not found")
    way_ids = {ref for _, _, ms in rels.values() for typ, ref, _ in ms if typ == "w"}
    ways = {}

    class WayH(osmium.SimpleHandler):
        def way(self, w):
            if w.id in way_ids:
                ways[w.id] = [n.ref for n in w.nodes]

    WayH().apply_file(args.pbf)
    node_ids = {n for w in ways.values() for n in w}
    coords = {}

    class NodeH(osmium.SimpleHandler):
        def node(self, n):
            if n.id in node_ids:
                coords[n.id] = (n.location.lon, n.location.lat)

    NodeH().apply_file(args.pbf)

    geod = Geod(ellps="WGS84")
    km2 = lambda g: abs(geod.geometry_area_perimeter(g)[0]) / 1e6
    nepal_id = next(i for i, (k, _, _) in rels.items() if k == "country")
    nepal, n_open = build(rels[nepal_id][2], ways, coords)
    if nepal.is_empty or n_open:
        raise SystemExit(f"Nepal polygon broken: empty={nepal.is_empty} open rings={n_open}")
    summary = dict(nepal=dict(relation=nepal_id, area_km2=km2(nepal), bounds=nepal.bounds),
                   districts={}, skipped=[])
    feat = lambda g, p: {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": p, "geometry": mapping(g)}]}
    (out / "nepal.geojson").write_text(json.dumps(feat(nepal, {"name": "nepal"})))

    for rid, (kind, name, ms) in sorted(rels.items(), key=lambda x: x[1][1]):
        if kind != "district":
            continue
        g, n_open = build(ms, ways, coords)
        if g.is_empty:
            summary["skipped"].append(dict(relation=rid, name=name, reason="empty polygon"))
            continue
        inside = g.intersection(nepal).area / g.area
        if inside < 0.5:  # India/China admin areas clipped into the extract
            continue
        s = slug(name)
        a = km2(g)
        summary["districts"][s] = dict(relation=rid, name=name, area_km2=a,
                                       share_inside_nepal=inside, open_rings=n_open,
                                       bounds=g.bounds)
        (out / "districts" / f"{s}.geojson").write_text(json.dumps(feat(g, {"district": s})))

    for zone, (lo, hi) in {"z44": (78.0, 84.0), "z45": (84.0, 90.0)}.items():
        part = nepal.intersection(box(lo, 25.0, hi, 31.0))
        summary[f"nepal_{zone}_km2"] = km2(part)
        (out / "zones" / f"nepal_{zone}.geojson").write_text(
            json.dumps(feat(part, {"district": f"nepal_{zone}"})))

    d_sum = sum(d["area_km2"] for d in summary["districts"].values())
    summary["district_area_sum_km2"] = d_sum
    (out / "boundaries_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Nepal {summary['nepal']['area_km2']:.0f} km2; {len(summary['districts'])} districts "
          f"summing {d_sum:.0f} km2; z44 {summary['nepal_z44_km2']:.0f} km2, "
          f"z45 {summary['nepal_z45_km2']:.0f} km2; skipped {len(summary['skipped'])}")
    bad = {k: v["open_rings"] for k, v in summary["districts"].items() if v["open_rings"]}
    if bad:
        print("districts with open rings:", bad)


if __name__ == "__main__":
    main()
