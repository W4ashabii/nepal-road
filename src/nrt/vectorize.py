"""Turn segmentation masks into road polylines and write them as a shapefile.

Pipeline: binary mask -> Zhang-Suen thinning (numpy) -> skeleton tracing
into polylines -> Douglas-Peucker simplification -> PolyLine .shp/.shx/.dbf/.prj.

No GDAL/pyshp needed; .shp is written by hand in WGS84.
"""
import struct
from datetime import date

import numpy as np

WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
             'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
             'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


# ---------------------------------------------------------------- skeleton
def thin(mask):
    """Zhang-Suen thinning, vectorized. Returns a bool array."""
    img = mask.astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            P = np.pad(img, 1)
            p2 = P[:-2, 1:-1]; p3 = P[:-2, 2:]; p4 = P[1:-1, 2:]
            p5 = P[2:, 2:]; p6 = P[2:, 1:-1]; p7 = P[2:, :-2]
            p8 = P[1:-1, :-2]; p9 = P[:-2, :-2]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (((p2 == 0) & (p3 == 1)).astype(np.uint8) +
                 ((p3 == 0) & (p4 == 1)) + ((p4 == 0) & (p5 == 1)) +
                 ((p5 == 0) & (p6 == 1)) + ((p6 == 0) & (p7 == 1)) +
                 ((p7 == 0) & (p8 == 1)) + ((p8 == 0) & (p9 == 1)) +
                 ((p9 == 0) & (p2 == 1)))
            if step == 0:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1) &
                        (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0))
            else:
                cond = ((img == 1) & (B >= 2) & (B <= 6) & (A == 1) &
                        (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0))
            if cond.any():
                img[cond] = 0
                changed = True
    return img.astype(bool)


def _neighbors(y, x, H, W):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                yield ny, nx


def trace(skel, min_len=5):
    """Trace a skeleton into polylines of (row, col) pixel coordinates."""
    H, W = skel.shape
    pixels = set(map(tuple, np.argwhere(skel)))
    deg = {p: sum((q in pixels) for q in _neighbors(*p, H, W)) for p in pixels}
    visited_edges = set()
    lines = []

    def walk(start, nxt):
        line = [start, nxt]
        visited_edges.add(frozenset((start, nxt)))
        prev, cur = start, nxt
        while deg.get(cur, 0) == 2:  # continue through degree-2 pixels
            cand = [q for q in _neighbors(*cur, H, W)
                    if q in pixels and q != prev
                    and frozenset((cur, q)) not in visited_edges]
            if not cand:
                break
            nxt2 = cand[0]
            visited_edges.add(frozenset((cur, nxt2)))
            line.append(nxt2)
            prev, cur = cur, nxt2
        return line

    # start from endpoints and junctions so lines break at intersections
    for p in sorted(pixels):
        if deg[p] == 2:
            continue
        for q in _neighbors(*p, H, W):
            if q in pixels and frozenset((p, q)) not in visited_edges:
                line = walk(p, q)
                if len(line) >= min_len:
                    lines.append(line)
    # loops: everything left with degree 2
    for p in sorted(pixels):
        if deg.get(p) != 2:
            continue
        for q in _neighbors(*p, H, W):
            if q in pixels and frozenset((p, q)) not in visited_edges:
                line = walk(p, q)
                if len(line) >= min_len:
                    lines.append(line)
    return lines


def _dp(points, tol):
    """Douglas-Peucker on a list of (x, y)."""
    if len(points) < 3:
        return points
    a, b = np.array(points[0]), np.array(points[-1])
    ab = b - a
    nrm = np.linalg.norm(ab)
    pts = np.array(points)
    if nrm < 1e-12:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        v = pts - a
        d = np.abs(ab[0] * v[:, 1] - ab[1] * v[:, 0]) / nrm
    i = int(np.argmax(d))
    if d[i] > tol:
        left = _dp(points[:i + 1], tol)
        right = _dp(points[i:], tol)
        return left[:-1] + right
    return [points[0], points[-1]]


def mask_to_lonlat_lines(mask, west, south, east, north, min_len=5, simplify_px=1.5):
    """Mask (H, W) on a tile -> list of [(lon, lat), ...] polylines."""
    H, W = mask.shape
    skel = thin(mask > 0)
    lines = trace(skel, min_len=min_len)
    out = []
    for line in lines:
        pts = [(c / (W - 1) * (east - west) + west,
                north - r / (H - 1) * (north - south)) for r, c in line]
        out.append(_dp(pts, tol=simplify_px / W * (east - west)))
    return out


# ---------------------------------------------------------------- shapefile
def write_shapefile(path, lines, attrs=None, prj=True):
    """Write a PolyLine shapefile (WGS84). `lines`: list of [(lon, lat), ...]."""
    lines = [ln for ln in lines if len(ln) >= 2]
    allx = [x for ln in lines for x, y in ln]
    ally = [y for ln in lines for x, y in ln]
    bbox = (min(allx), min(ally), max(allx), max(ally)) if lines else (0, 0, 0, 0)

    shp = bytearray()
    shx = bytearray()
    records = bytearray()

    def header(length_words):
        return (struct.pack(">i", 9994) + b"\x00" * 20 +
                struct.pack(">i", length_words) +
                struct.pack("<ii", 1000, 3) +
                struct.pack("<4d", *bbox) +
                struct.pack("<4d", 0, 0, 0, 0))

    for i, ln in enumerate(lines, start=1):
        xs = [p[0] for p in ln]; ys = [p[1] for p in ln]
        content = (struct.pack("<i", 3) +
                   struct.pack("<4d", min(xs), min(ys), max(xs), max(ys)) +
                   struct.pack("<ii", 1, len(ln)) +
                   struct.pack("<i", 0) +
                   b"".join(struct.pack("<2d", x, y) for x, y in ln))
        offset_words = 50 + len(records) // 2
        records += struct.pack(">ii", i, len(content) // 2) + content
        shx += struct.pack(">ii", offset_words, len(content) // 2)

    total = 50 + len(records) // 2
    with open(path, "wb") as f:
        f.write(header(total)); f.write(records)
    with open(str(path)[:-3] + "shx", "wb") as f:
        f.write(header(50 + len(shx) // 2)); f.write(shx)

    # dbf
    fields = [("id", "N", 10, 0)] + (attrs or [])
    nrec = len(lines)
    rec_len = 1 + sum(l for _, _, l, _ in fields)
    hdr_len = 32 + 32 * len(fields) + 1
    dbf = bytearray()
    t = date.today()
    dbf += struct.pack("<BBBBiHH", 3, t.year - 1900, t.month, t.day, nrec,
                       hdr_len, rec_len)
    dbf += b"\x00" * 20
    for name, ftype, flen, dec in fields:
        dbf += name.encode()[:10].ljust(11, b"\x00")
        dbf += ftype.encode()
        dbf += b"\x00" * 4
        dbf += struct.pack("<BB", flen, dec)
        dbf += b"\x00" * 14
    dbf += b"\x0d"
    for i in range(nrec):
        dbf += b" "
        dbf += str(i).rjust(10).encode()
        for name, ftype, flen, dec in (attrs or []):
            val = ""
            if isinstance(attrs, dict):
                val = attrs.get(name, [""] * nrec)[i]
            dbf += str(val).encode()[:flen].ljust(flen, b" ")
    dbf += b"\x1a"
    with open(str(path)[:-3] + "dbf", "wb") as f:
        f.write(dbf)
    if prj:
        with open(str(path)[:-3] + "prj", "w") as f:
            f.write(WGS84_PRJ)


if __name__ == "__main__":
    # quick self-test on a synthetic mask
    m = np.zeros((64, 64), bool)
    m[10:50, 20:22] = True
    m[30:32, 5:60] = True
    lines = mask_to_lonlat_lines(m, 83.9, 28.2, 84.0, 28.3)
    print(len(lines), "lines,", [len(l) for l in lines], "points")
    write_shapefile("/tmp/opencode/test_roads.shp", lines)
    print("wrote /tmp/opencode/test_roads.shp")
