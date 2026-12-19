"""Minimal pure-Python shapefile (.shp + .dbf) reader.

No GDAL/pyshp dependency needed; the road exports are plain PolyLine
shapefiles in WGS84, which this covers.
"""
import struct


def read_shp(path):
    with open(path, "rb") as f:
        data = f.read()
    file_code, = struct.unpack(">i", data[0:4])
    assert file_code == 9994, "not a shapefile"
    shp_type, = struct.unpack("<i", data[32:36])
    shapes = []
    off = 100
    while off < len(data):
        rec_num, content_len = struct.unpack(">ii", data[off:off + 8])
        off += 8
        content = data[off:off + content_len * 2]
        off += content_len * 2
        stype, = struct.unpack("<i", content[0:4])
        if stype == 0:  # null
            shapes.append(None)
            continue
        if stype in (3, 13, 23):  # PolyLine / PolyLineZ / PolyLineM
            nparts, npoints = struct.unpack("<ii", content[36:44])
            parts = list(struct.unpack("<%di" % nparts, content[44:44 + 4 * nparts]))
            base = 44 + 4 * nparts
            pts = list(struct.unpack("<%dd" % (2 * npoints), content[base:base + 16 * npoints]))
            coords = [(pts[2 * i], pts[2 * i + 1]) for i in range(npoints)]
            parts.append(npoints)
            shapes.append([coords[parts[i]:parts[i + 1]] for i in range(nparts)])
        elif stype in (1, 11, 21):  # Point
            x, y = struct.unpack("<dd", content[4:20])
            shapes.append([(x, y)])
        else:
            shapes.append(("unsupported", stype))
    return shp_type, shapes


def read_dbf(path):
    with open(path, "rb") as f:
        data = f.read()
    nrec, = struct.unpack("<i", data[4:8])
    hdr_len, rec_len = struct.unpack("<hh", data[8:12])
    fields = []
    pos = 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b"\x00")[0].decode("latin-1")
        ftype = chr(data[pos + 11])
        flen = data[pos + 16]
        fields.append((name, ftype, flen))
        pos += 32
    records = []
    off = hdr_len
    for _ in range(nrec):
        rec = data[off:off + rec_len]
        off += rec_len
        if not rec or rec[0:1] == b"*":
            records.append(None)
            continue
        p = 1
        row = {}
        for name, ftype, flen in fields:
            raw = rec[p:p + flen]
            p += flen
            val = raw.decode("latin-1").strip()
            if ftype in "NF":
                try:
                    val = float(val) if val else None
                except ValueError:
                    pass
            row[name] = val
        records.append(row)
    return fields, records
