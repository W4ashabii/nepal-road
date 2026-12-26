"""Export dry-season Sentinel-2 composites and cut them into image.npy tiles.

Tile bounds come from data/processed/<district>/t*/meta.json
(bounds = [west, south, east, north] in WGS84, res_m = 10).

Two stages, so each can run independently:

  1. download (needs a free Copernicus Data Space account):
       .venv/bin/python scripts/export_s2.py download --district kaski \
           --season 2023-11-01:2024-04-30

     This starts ONE openEO batch job for the whole district (cheaper than
     271 synchronous downloads), waits for it, and saves
     data/processed/kaski/s2_2023-11-01_2024-04-30.tif

  2. cut into tiles (no account needed, works on any GeoTIFF):
       .venv/bin/python scripts/export_s2.py cut --district kaski \
           --tif data/processed/kaski/s2_2023-11-01_2024-04-30.tif

     Writes image.npy (6, 256, 256) float32 next to every mask.npy.

The request is made in EPSG:4326 at exactly the mask grid's 10 m degree
steps, so the composite grid and the mask grid share the same pixel size
and differ only by an integer offset.
"""
import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrt.geo import M_PER_DEG_LAT, M_PER_DEG_LON  # noqa: E402

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
REF_SCALE = 10000.0


def tile_metas(district_dir):
    metas = []
    for f in sorted(Path(district_dir).rglob("meta.json")):
        m = json.loads(f.read_text())
        m["dir"] = str(f.parent)
        metas.append(m)
    if not metas:
        raise SystemExit(f"no tiles under {district_dir} - run prepare_tiles.py first")
    return metas


def union_bounds(metas):
    w = min(m["bounds"][0] for m in metas)
    s = min(m["bounds"][1] for m in metas)
    e = max(m["bounds"][2] for m in metas)
    n = max(m["bounds"][3] for m in metas)
    return w, s, e, n


# --------------------------------------------------------------------------
# stage 1: openEO download
# --------------------------------------------------------------------------
def download(args):
    import openeo

    metas = tile_metas(args.district_dir)
    w, s, e, n = union_bounds(metas)
    lat_ref = (s + n) / 2
    dlon = 10.0 / (M_PER_DEG_LON * math.cos(math.radians(lat_ref)))
    dlat = 10.0 / M_PER_DEG_LAT
    # snap outward to the 10 m degree grid
    w = math.floor(w / dlon) * dlon
    s = math.floor(s / dlat) * dlat
    e = math.ceil(e / dlon) * dlon
    n = math.ceil(n / dlat) * dlat
    print(f"{len(metas)} tiles, request bbox {w:.6f},{s:.6f},{e:.6f},{n:.6f} "
          f"(~{int((e-w)*M_PER_DEG_LON*math.cos(math.radians(lat_ref))/10)} x "
          f"{int((n-s)*M_PER_DEG_LAT/10)} px @ 10 m)")

    if args.dry_run:
        print("dry run: not contacting the backend")
        return

    c = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()

    t0, t1 = args.season.split(":")
    cube = c.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=dict(west=w, south=s, east=e, north=n, crs="EPSG:4326"),
        temporal_extent=[t0, t1],
        bands=BANDS + ["SCL"],
        max_cloud_cover=args.max_cloud,
        properties={"eo:cloud_cover": lambda x: x <= args.max_cloud},
    )
    scl = cube.band("SCL")
    # cloud shadow, medium/high cloud, cirrus (dilated by one pixel via minimum)
    cloudy = (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)
    cube = cube.mask(cloudy)
    cube = cube.filter_bands(BANDS)
    cube = cube.reduce_dimension(dimension="t", reducer="median")
    cube = cube.resample_spatial(resolution=[dlon, dlat], projection="EPSG:4326",
                                method="cubic")
    cube = cube.save_result(format="GTiff")

    if args.job:
        job = cube.create_job(title=f"{args.district} dry-season composite",
                              out_format="GTiff")
        print(f"batch job {job.job_id} created; waiting (this can take a while)...")
        job.start_and_wait()
        out = Path(args.district_dir) / f"s2_{t0}_{t1}.tif"
        job.get_results().download_file(target=out, name=out.name)
    else:  # small test area: synchronous
        out = Path(args.district_dir) / f"s2_{t0}_{t1}.tif"
        cube.download(out, format="GTiff")
    print(f"saved {out}")



# --------------------------------------------------------------------------
# chips512 layout: UTM request, 512 px chips, 6 bands + validity count
# --------------------------------------------------------------------------
def download_chips512(args):
    import openeo
    from nrt.utm import epsg_for, lonlat_to_utm

    lat0, lon0 = (float(v) for v in args.center.split(","))
    epsg = epsg_for(lon0, lat0)
    E0, N0 = lonlat_to_utm(lon0, lat0)
    half = args.box_km * 1000 / 2
    e0 = math.floor((float(E0) - half) / 10) * 10
    n0 = math.floor((float(N0) - half) / 10) * 10
    e1 = math.ceil((float(E0) + half) / 10) * 10
    n1 = math.ceil((float(N0) + half) / 10) * 10
    print(f"layout chips512: centre {lat0},{lon0} -> EPSG:{epsg}, "
          f"extent E {e0:.0f}..{e1:.0f} N {n0:.0f}..{n1:.0f} "
          f"({(e1-e0)/1000:.0f}x{(n1-n0)/1000:.0f} km, snapped to 10 m)")
    if args.dry_run:
        print("dry run: not contacting the backend")
        return

    c = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
    t0, t1 = args.season.split(":")
    cube = c.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=dict(west=e0, south=n0, east=e1, north=n1,
                            crs=f"EPSG:{epsg}"),
        temporal_extent=[t0, t1],
        bands=BANDS + ["SCL"],
        max_cloud_cover=args.max_cloud,
    )
    scl = cube.band("SCL")
    # 0 no-data, 1 saturated, 3 shadow, 8/9 cloud, 10 cirrus
    bad = ((scl == 0) | (scl == 1) | (scl == 3) | (scl == 8) |
           (scl == 9) | (scl == 10))
    cube = cube.mask(bad)
    count = cube.filter_bands(["B02"]).reduce_dimension(dimension="t",
                                                       reducer="count")
    comp = cube.filter_bands(BANDS).reduce_dimension(dimension="t",
                                                    reducer="median")
    comp = comp.resample_spatial(resolution=10, projection=epsg, method="cubic")
    count = count.resample_spatial(resolution=10, projection=epsg, method="near")
    count = count.rename_labels(dimension="bands", target=["valid_count"])
    stacked = comp.merge_cubes(count)
    result = stacked.save_result(format="GTiff")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    job = c.create_job(result,
                       title=f"{args.district_dir} chips512 {args.season}")
    print(f"job id: {job.job_id}")
    job.start_and_wait()
    files = job.get_results().download_files(target=out_dir)
    dt = time.time() - t_start
    print(f"job {job.job_id} finished in {dt/60:.1f} min; files:")
    for f in files:
        print("  ", f)
    meta = dict(season=args.season, crs=f"EPSG:{epsg}",
                transform=dict(x0=e0, ytop=n1, pixel=10.0),
                bands=BANDS + ["valid_count"],
                scaling="raw DN 0-10000, divide by 10000 to match the chips; valid_count in observations",
                export_date=date.today().isoformat(), job_id=job.job_id,
                layout="chips512", offset=None)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1))


# --------------------------------------------------------------------------
# stage 2: cut the composite into tiles
# --------------------------------------------------------------------------
def read_tif(path):
    import tifffile
    with tifffile.TiffFile(path) as tf:
        arr = tf.series[0].asarray().astype(np.float32)  # all pages/samples
        tags = {t.name: t.value for t in tf.pages[0].tags.values()}
    scale = tags.get("ModelPixelScaleTag")          # (sx, sy, sz)
    tie = tags.get("ModelTiepointTag")              # (i, j, k, x, y, z)
    if scale and tie:
        x0 = tie[3] - tie[0] * scale[0]
        y0 = tie[4] + tie[1] * scale[1]
        dx, dy = scale[0], scale[1]
    else:
        raise SystemExit("no georeferencing tags in the GeoTIFF; export with GTiff+geo")
    # band order: (bands, H, W) or (H, W, bands)
    if arr.ndim == 3 and arr.shape[-1] <= len(BANDS) and arr.shape[0] > len(BANDS):
        arr = np.moveaxis(arr, -1, 0)   # interleaved (H, W, C)
    elif arr.ndim == 2:
        arr = arr[None]
    return arr, x0, y0, dx, dy


def sample(arr, x0, y0, dx, dy, lon, lat):
    """Bilinear sample of a (C, H, W) 4326 raster at lon/lat arrays."""
    cols = (lon - x0) / dx - 0.5
    rows = (y0 - lat) / dy - 0.5
    c0 = np.floor(cols).astype(np.int64)
    r0 = np.floor(rows).astype(np.int64)
    fc = cols - c0
    fr = rows - r0
    H, W = arr.shape[1:]
    c0 = np.clip(c0, 0, W - 1); c1 = np.clip(c0 + 1, 0, W - 1)
    r0 = np.clip(r0, 0, H - 1); r1 = np.clip(r0 + 1, 0, H - 1)
    out = np.zeros((arr.shape[0],) + lon.shape, dtype=np.float32)
    for c in range(arr.shape[0]):
        a = arr[c]
        out[c] = (a[r0, c0] * (1 - fr) * (1 - fc) + a[r0, c1] * (1 - fr) * fc +
                  a[r1, c0] * fr * (1 - fc) + a[r1, c1] * fr * fc)
    return out


def cut(args):
    arr, x0, y0, dx, dy = read_tif(args.tif)
    print(f"composite {arr.shape} origin ({x0:.6f}, {y0:.6f}) px ({dx:.8f}, {dy:.8f})")
    metas = tile_metas(args.district_dir)
    written = 0
    for m in metas:
        w, s, e, n = m["bounds"]
        # mask grid: 256 px across the tile, pixel centres at +0.5 px
        dlon_t = (e - w) / 256
        dlat_t = (n - s) / 256
        lons = w + (np.arange(256) + 0.5) * dlon_t
        lats = n - (np.arange(256) + 0.5) * dlat_t
        lon2d, lat2d = np.meshgrid(lons, lats)
        img = sample(arr, x0, y0, dx, dy, lon2d, lat2d) / REF_SCALE
        img = np.clip(np.nan_to_num(img), 0, 1).astype(np.float32)
        if args.skip_mostly_empty:
            # dry-season composite fully masked -> keep only if some signal
            if (img > 0.02).mean() < 0.01:
                continue
        np.save(Path(m["dir"]) / "image.npy", img)
        written += 1
        if args.limit and written >= args.limit:
            break
    print(f"wrote {written} image.npy files")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="run the openEO composite job")
    d.add_argument("--district-dir", required=True)
    d.add_argument("--season", default="2023-11-01:2024-04-30")
    d.add_argument("--max-cloud", type=int, default=60)
    d.add_argument("--job", action="store_true", help="batch job (recommended)")
    d.add_argument("--dry-run", action="store_true")
    d.add_argument("--layout", choices=["tiles256", "chips512"], default="tiles256")
    d.add_argument("--center", default=None, help="lat,lon (chips512)")
    d.add_argument("--box-km", type=float, default=5.0, help="box side (chips512)")
    d.add_argument("--out-dir", default="outputs/export_check")
    d.set_defaults(func=download)

    c = sub.add_parser("cut", help="cut a composite into image.npy tiles")
    c.add_argument("--district-dir", required=True)
    c.add_argument("--tif", required=True)
    c.add_argument("--skip-mostly-empty", action="store_true")
    c.add_argument("--limit", type=int, default=0)
    c.set_defaults(func=cut)

    args = p.parse_args()
    if args.cmd == "download" and args.layout == "chips512":
        if not args.center:
            p.error("--center lat,lon is required with --layout chips512")
        download_chips512(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
