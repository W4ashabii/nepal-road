"""Write PolyLine shapefiles with attributes (WGS84), no GDAL needed.

Complements nrt.shp (reader) and nrt.vectorize (mask -> lines -> .shp with id).
"""
import struct
from datetime import date

WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
             'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
             'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def write_road_shapefile(path, lines, records, fields=None, prj=True):
    """Write lines [(lon, lat), ...] with one attribute record per line.

    fields: list of (name, type, length, decimals); default matches the
    road columns we keep: osm_id (C), highway (C), name (C), length_m (N).
    """
    fields = fields or [("osm_id", "C", 12, 0), ("highway", "C", 20, 0),
                        ("name", "C", 80, 0), ("length_m", "N", 12, 1)]
    lines = [ln for ln in lines if len(ln) >= 2]
    assert len(lines) == len(records), "one record per line"
    allx = [x for ln in lines for x, _ in ln]
    ally = [y for ln in lines for _, y in ln]
    bbox = (min(allx), min(ally), max(allx), max(ally)) if lines else (0, 0, 0, 0)

    def header(length_words):
        return (struct.pack(">i", 9994) + b"\x00" * 20 +
                struct.pack(">i", length_words) +
                struct.pack("<ii", 1000, 3) +
                struct.pack("<4d", *bbox) + struct.pack("<4d", 0, 0, 0, 0))

    records_bin = bytearray()
    shx = bytearray()
    for i, ln in enumerate(lines, start=1):
        xs = [p[0] for p in ln]; ys = [p[1] for p in ln]
        content = (struct.pack("<i", 3) +
                   struct.pack("<4d", min(xs), min(ys), max(xs), max(ys)) +
                   struct.pack("<ii", 1, len(ln)) +
                   struct.pack("<i", 0) +
                   b"".join(struct.pack("<2d", x, y) for x, y in ln))
        offset = 50 + len(records_bin) // 2
        records_bin += struct.pack(">ii", i, len(content) // 2) + content
        shx += struct.pack(">ii", offset, len(content) // 2)

    with open(path, "wb") as f:
        f.write(header(50 + len(records_bin) // 2)); f.write(records_bin)
    with open(path[:-3] + "shx", "wb") as f:
        f.write(header(50 + len(shx) // 2)); f.write(shx)

    rec_len = 1 + sum(fl for _, _, fl, _ in fields)
    hdr_len = 32 + 32 * len(fields) + 1
    t = date.today()
    dbf = bytearray(struct.pack("<BBBBiHH", 3, t.year - 1900, t.month, t.day,
                                len(lines), hdr_len, rec_len) + b"\x00" * 20)
    for name, ftype, flen, dec in fields:
        dbf += name.encode()[:10].ljust(11, b"\x00") + ftype.encode()
        dbf += b"\x00" * 4 + struct.pack("<BB", flen, dec) + b"\x00" * 14
    dbf += b"\x0d"
    for rec in records:
        dbf += b" "
        for name, ftype, flen, dec in fields:
            v = rec.get(name, "")
            if ftype == "N":
                txt = (f"%.{dec}f" % float(v)) if v not in ("", None) else ""
                dbf += txt.rjust(flen).encode()
            else:
                dbf += str(v).encode("latin-1", "replace")[:flen].ljust(flen, b" ")
    dbf += b"\x1a"
    with open(path[:-3] + "dbf", "wb") as f:
        f.write(dbf)
    with open(path[:-3] + "cpg", "w") as f:
        f.write("UTF-8")
    if prj:
        with open(path[:-3] + "prj", "w") as f:
            f.write(WGS84_PRJ)
