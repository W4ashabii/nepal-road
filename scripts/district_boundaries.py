"""Extract district boundary polygons from a local OSM .pbf.

The Nepal extract has the districts as admin_level=6 boundary relations, but
osmium's area assembly does not turn them into areas, so this stitches the
relation members by hand (three passes over the pbf: relations, ways, nodes).

Usage:
    .venv/bin/python scripts/district_boundaries.py \
        --pbf data/raw/osm/nepal-261219.osm.pbf --out-dir outputs/v2/plan/boundaries

Writes <district>.geojson plus boundaries_summary.json.
"""
import argparse
import json
from pathlib import Path

import osmium
from pyproj import Geod
from shapely.geometry import Point, Polygon, mapping
from shapely.ops import unary_union

# district -> admin_level=6 relation id in the Nepal pbf
DISTRICTS = {"kaski": 4588149, "bajhang": 4586291, "chitwan": 4589410}


def stitch(way_lists):
    """Join node-id ways into closed rings by matching endpoints."""
    ways = [list(w) for w in way_lists if len(w) >= 2]
    rings = []
    while ways:
        ring = ways.pop(0)
        while ring[0] != ring[-1]:
            for i, w in enumerate(ways):
                if w[0] == ring[-1]:
                    ring += w[1:]; ways.pop(i); break
                if w[-1] == ring[-1]:
                    ring += w[::-1][1:]; ways.pop(i); break
                if w[-1] == ring[0]:
                    ring = w[:-1] + ring; ways.pop(i); break
                if w[0] == ring[0]:
                    ring = w[::-1][:-1] + ring; ways.pop(i); break
            else:
                break  # open ring: keep it, caller reports it
        rings.append(ring)
    return rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbf", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--districts", nargs="*", default=list(DISTRICTS))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    ids = {DISTRICTS[d]: d for d in args.districts}
    members = {}

    class RelH(osmium.SimpleHandler):
        def relation(self, r):
            if r.id in ids:
                members[r.id] = [(m.type, m.ref, m.role) for m in r.members]

    RelH().apply_file(args.pbf)
    missing = [ids[i] for i in ids if i not in members]
    if missing:
        raise SystemExit(f"relations not found: {missing}")

    way_ids = {ref for ms in members.values() for typ, ref, _ in ms if typ == "w"}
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
    print(f"{len(members)} relations, {len(ways)}/{len(way_ids)} ways, "
          f"{len(coords)}/{len(node_ids)} nodes")

    geod = Geod(ellps="WGS84")
    summary = {}
    for rid, name in ids.items():
        outer_ways, inner_ways = [], []
        for typ, ref, role in members[rid]:
            if typ != "w" or ref not in ways:
                continue
            (inner_ways if role == "inner" else outer_ways).append(ways[ref])
        outers = stitch(outer_ways)
        inners = stitch(inner_ways)
        open_rings = [r for r in outers + inners if r[0] != r[-1]]

        polys = []
        for ring in outers:
            if len(ring) < 4:
                continue
            p = Polygon([coords[n] for n in ring])
            polys.append(p)
        holes = [[coords[n] for n in ring] for ring in inners if len(ring) >= 4]
        assigned = {i: [] for i in range(len(polys))}
        unassigned = 0
        for h in holes:
            hp = Polygon(h)
            for i, p in enumerate(polys):
                if p.contains(hp.representative_point()):
                    assigned[i].append(h); break
            else:
                unassigned += 1
        polys = [Polygon(p.exterior.coords, assigned[i]) for i, p in enumerate(polys)]
        geom = unary_union(polys)
        area, perim = geod.geometry_area_perimeter(geom)
        minx, miny, maxx, maxy = geom.bounds
        summary[name] = dict(relation=rid, area_km2=abs(area) / 1e6,
                             perimeter_km=perim / 1e3,
                             bounds=[minx, miny, maxx, maxy],
                             n_outer=len(outers), n_inner=len(inners),
                             open_rings=len(open_rings),
                             unassigned_holes=unassigned)
        (out / f"{name}.geojson").write_text(json.dumps(
            {"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"district": name},
                 "geometry": mapping(geom)}]}))
        print(f"{name:8s} area {abs(area)/1e6:8.1f} km2  bounds "
              f"{minx:.4f},{miny:.4f}..{maxx:.4f},{maxy:.4f}  "
              f"rings outer {len(outers)} inner {len(inners)} open {len(open_rings)}")
    (out / "boundaries_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
