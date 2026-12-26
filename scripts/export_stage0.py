"""Stage 0 recipe test: 5x5 km S2 composite + SCL diagnostics per district/window.

Exports, for one 5x5 km UTM chip:
  B02 B03 B04 B08 B11 B12   median composite (SCL 0/1/3/8/9/10 masked out)
  valid_count              observations kept for the composite
  snow_count               observations with SCL 11 (snow)
  cloud_shadow_count       observations with SCL 3, 8, 9 or 10

The count bands are diagnostics only and are never model inputs.

Usage:
    .venv/bin/python scripts/export_stage0.py --district kaski --window b
    .venv/bin/python scripts/export_stage0.py --district kaski --window all
    .venv/bin/python scripts/export_stage0.py --district kaski --window b --dry-run

Outputs (one directory per district/window):
    outputs/v2/stage0/<district>/<window>/openEO.tif
    outputs/v2/stage0/<district>/<window>/metadata.json
    outputs/v2/stage0/<district>/<window>/graph.json
"""
import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrt.utm import epsg_for, lonlat_to_utm  # noqa: E402

BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
WINDOWS = {
    "a": ("2023-10-15", "2023-12-15"),
    "b": ("2023-11-01", "2024-04-30"),
    "c": ("2024-03-01", "2024-05-15"),
}
# 5x5 km valley chips with OSM roads, below the snow line (not town centres
# except as noted; chosen from 5 km OSM road-length cells).
CENTERS = {
    "kaski": (28.2825, 83.9475),    # Pokhara valley, north-west
    "bajhang": (29.5425, 81.2025),  # Chainpur valley
    "chitwan": (27.6525, 84.5325),  # eastern Chitwan valley (Ratnanagar/Tandi)
}


def layout(lat, lon, box_km):
    epsg = epsg_for(lon, lat)
    E0, N0 = lonlat_to_utm(lon, lat)
    half = box_km * 1000 / 2
    e0 = math.floor((float(E0) - half) / 10) * 10
    n0 = math.floor((float(N0) - half) / 10) * 10
    e1 = math.ceil((float(E0) + half) / 10) * 10
    n1 = math.ceil((float(N0) + half) / 10) * 10
    return epsg, e0, n0, e1, n1


def build_stack(c, e0, n0, e1, n1, epsg, t0, t1, max_cloud=60):
    """The frozen Stage 0 / v2 recipe: 6 reflectance bands + 3 count bands."""
    cube = c.load_collection(
        "SENTINEL2_L2A",
        spatial_extent=dict(west=e0, south=n0, east=e1, north=n1,
                            crs=f"EPSG:{epsg}"),
        temporal_extent=[t0, t1],
        bands=BANDS + ["SCL"],
        max_cloud_cover=max_cloud,
    )
    scl = cube.band("SCL")
    # same bad set as the production chips512 export
    cloudy = (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)
    bad = (scl == 0) | (scl == 1) | cloudy
    masked = cube.mask(bad)

    comp = masked.filter_bands(BANDS).reduce_dimension(dimension="t",
                                                      reducer="median")
    comp = comp.resample_spatial(resolution=10, projection=epsg, method="cubic")
    # mask keeps non-null values, count counts them -> number of observations
    valid = (masked.filter_bands(["B02"]).reduce_dimension(dimension="t",
                                                          reducer="count")
             .rename_labels(dimension="bands", target=["valid_count"]))
    # keep the band dimension for the count cubes so they can be renamed and
    # merged as bands (cube.band("SCL") drops it)
    scl_cube = cube.filter_bands(["SCL"])
    snow = (scl_cube.mask(scl_cube != 11)
            .reduce_dimension(dimension="t", reducer="count")
            .rename_labels(dimension="bands", target=["snow_count"]))
    cloud = (scl_cube.mask(~cloudy)
             .reduce_dimension(dimension="t", reducer="count")
             .rename_labels(dimension="bands", target=["cloud_shadow_count"]))
    valid = valid.resample_spatial(resolution=10, projection=epsg, method="near")
    snow = snow.resample_spatial(resolution=10, projection=epsg, method="near")
    cloud = cloud.resample_spatial(resolution=10, projection=epsg, method="near")
    return comp.merge_cubes(valid).merge_cubes(snow).merge_cubes(cloud)


def run_one(args, district, window):
    import openeo

    t0, t1 = WINDOWS[window]
    lat, lon = args.center if args.center else CENTERS[district]
    epsg, e0, n0, e1, n1 = layout(lat, lon, args.box_km)
    print(f"[{district}/{window}] centre {lat},{lon} -> EPSG:{epsg} "
          f"E {e0:.0f}..{e1:.0f} N {n0:.0f}..{n1:.0f} "
          f"({(e1-e0)/1000:.0f}x{(n1-n0)/1000:.0f} km), {t0}..{t1}")
    if args.dry_run:
        print("  dry run: not contacting the backend")
        return None

    c = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
    stacked = build_stack(c, e0, n0, e1, n1, epsg, t0, t1, args.max_cloud)
    result = stacked.save_result(format="GTiff")

    out_dir = Path(args.out_root) / district / window
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "graph.json").write_text(json.dumps(result.flat_graph(), indent=1))

    t_start = time.time()
    if args.job_id:
        # resume an already created job (e.g. after a 429 on start)
        job = c.job(args.job_id)
        print(f"  resuming job id: {job.job_id} (status {job.status()})")
        if job.status() == "created":
            job.start_and_wait()
        elif job.status() in ("queued", "running"):
            job.wait()
        elif job.status() != "finished":
            raise SystemExit(f"job {job.job_id} is {job.status()}, not resumable")
    else:
        job = c.create_job(result, title=f"stage0 {district}/{window} {t0}..{t1}")
        print(f"  job id: {job.job_id}")
        job.start_and_wait()
    files = job.get_results().download_files(target=out_dir)
    dt = time.time() - t_start
    print(f"  job {job.job_id} finished in {dt/60:.1f} min; files:")
    for f in files:
        print("   ", f)

    meta = dict(stage=0, district=district, window=window, season=[t0, t1],
                center_latlon=[lat, lon], box_km=args.box_km,
                crs=f"EPSG:{epsg}",
                transform=dict(x0=e0, ytop=n1, pixel=10.0),
                bands=BANDS + ["valid_count", "snow_count",
                               "cloud_shadow_count"],
                band_order_note="axis order as in the GTiff; check with analyze_stage0.py",
                scaling="reflectance DN 0-10000 (divide by 10000); counts in observations",
                max_cloud_cover=args.max_cloud,
                masked_scl=[0, 1, 3, 8, 9, 10],
                snow_scl=11, cloud_shadow_scl=[3, 8, 9, 10],
                export_date=date.today().isoformat(), job_id=job.job_id)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=1))
    return job.job_id


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--district", required=True,
                    choices=["kaski", "bajhang", "chitwan"])
    ap.add_argument("--window", default="b",
                    choices=["a", "b", "c", "all"])
    ap.add_argument("--center", nargs=2, type=float, default=None,
                    metavar=("LAT", "LON"))
    ap.add_argument("--box-km", type=float, default=5.0)
    ap.add_argument("--max-cloud", type=int, default=60)
    ap.add_argument("--out-root", default="outputs/v2/stage0")
    ap.add_argument("--job-id", default=None,
                    help="resume an existing job instead of creating one")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.job_id and args.window == "all":
        ap.error("--job-id needs a single --window")

    wins = list(WINDOWS) if args.window == "all" else [args.window]
    for w in wins:
        run_one(args, args.district, w)


if __name__ == "__main__":
    main()
