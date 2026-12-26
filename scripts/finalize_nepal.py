"""After the all-Nepal download: cut districts, verify, upload to Hugging Face.

    nohup .venv/bin/python scripts/finalize_nepal.py --wait \
        >> outputs/nepal/finalize.log 2>&1 < /dev/null &

--wait     wait until the download driver has finished every block (a paused
           download is waited for, never forced)
Steps (each resumable; rerun the same command after an interruption):
  1. district label raster per block (parallel)
  2. exact district cuts + clipped roads (scripts/build_districts.py)
  3. checks: coverage, overlap conflicts, roads, recompile round-trip
  4. stage the HF layout with hard links (no extra disk) and upload with
     huggingface_hub.upload_large_folder (resumable), then compare the repo
     listing with the staged files
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_districts as BD  # noqa: E402
import export_nepal as XN  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402
from nrt.shp_write import write_road_shapefile  # noqa: E402

NEP = ROOT / "outputs/nepal"
STAGE = NEP / "hf_staging"
REPO_NAME = "nepal-s2-2023-24-dry"
PY = sys.executable


def log(*a):
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def download_finished():
    if XN.is_running() or XN.PAUSE.exists():
        return False
    st = XN.load_state()
    for b in XN.all_blocks(XN.load_plan()):
        if b.get("status") == "done":
            continue
        if st["attempts"].get(b["block"], 0) < XN.MAX_ATTEMPTS:
            return False
    return not any(not j.get("consumed") for j in st["jobs"].values())


def _label(block_id):
    b = next(x for x in BD.plan_blocks() if x["block"] == block_id)
    BD.label_block(b)
    return block_id


def step_labels(workers):
    todo = [b["block"] for b in BD.plan_blocks() if b.get("status") == "done"
            and not (BD.BLOCKS / b["block"] / "district_labels.npz").exists()]
    log(f"step 1: labelling {len(todo)} blocks with {workers} workers")
    with Pool(workers) as pool:
        for i, bid in enumerate(pool.imap_unordered(_label, todo), 1):
            if i % 10 == 0:
                log(f"  labelled {i}/{len(todo)}")


def step_build():
    ready = BD.ready_districts()
    missing = [d["name"] for s, d in BD.districts().items() if s not in ready]
    log(f"step 2: building {len(ready)} districts; not buildable (blocks missing): {missing}")
    for s in ready:
        BD.build_district(s)
    return missing


def step_national_roads():
    out = NEP / "roads"; out.mkdir(exist_ok=True)
    lines, recs = [], []
    for s, d in BD.districts().items():
        shp = BD.DIST_OUT / d["belt"] / d["name"] / f"{d['name']}_roads.shp"
        if not shp.exists():
            continue
        _, shapes = read_shp(str(shp)); _, rr = read_dbf(str(shp.with_suffix(".dbf")))
        for sh, r in zip(shapes, rr):
            for part in sh or []:
                lines.append(part); recs.append(r)
    fields = [("osm_id", "C", 12, 0), ("highway", "C", 20, 0), ("rclass", "C", 6, 0),
              ("name", "C", 80, 0), ("district", "C", 24, 0), ("length_m", "N", 12, 1)]
    for r in recs:
        r["length_m"] = float(r.get("length_m") or 0)
    write_road_shapefile(str(out / "nepal_roads.shp"), lines, recs, fields=fields)
    log(f"  national roads: {len(lines)} lines, {sum(r['length_m'] for r in recs)/1000:.0f} km")


def step_index():
    rows = []
    for s, d in BD.districts().items():
        md = BD.DIST_OUT / d["belt"] / d["name"] / "metadata.json"
        if not md.exists():
            rows.append(dict(district=d["name"], belt=d["belt"], status="MISSING")); continue
        m = json.loads(md.read_text())
        px = sum(p["district_pixels"] for p in m["parts"])
        rows.append(dict(
            district=d["name"], belt=d["belt"], status="ok", osm_relation=d["relation"],
            area_km2=round(d["area_km2"], 1), pixels=px,
            utm_parts=" ".join(p["crs"] for p in m["parts"]),
            valid_share=round(sum(p["valid_share"] * p["district_pixels"] for p in m["parts"]) / max(1, px), 4),
            snow_excluded_share=round(sum(p["snow_excluded_share"] * p["district_pixels"]
                                          for p in m["parts"]) / max(1, px), 4),
            roads_km=round(m["roads"]["km_total"], 1),
            overlap_conflicts=sum(p["overlap_conflicts"] for p in m["parts"]),
            folder=f"{d['belt']}/{d['name']}"))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(NEP / "districts_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return rows


def step_recompile_test():
    """Round trip: recompile 3 districts (one crossing 84E) and compare with
    the source blocks pixel by pixel."""
    test = NEP / "_recompile_test"
    shutil.rmtree(test, ignore_errors=True)
    names = ["kaski", "chitwan", "bajhang"]
    subprocess.run([PY, str(ROOT / "scripts/recompile_nepal.py"), "--root", str(BD.DIST_OUT),
                    "--out", str(test), "--districts", *names, "--what", "refl", "--verify"],
                   check=True)
    import tifffile
    ids = {d["id"] for s, d in BD.districts().items() if d["name"] in names}
    checked = bad = 0
    for js in test.glob("nepal_*_districts.json"):
        g = json.loads(js.read_text()); epsg = int(g["crs"].split(":")[1])
        mos = tifffile.memmap(test / f"nepal_{epsg}_refl_int16.tif")
        for b in BD.plan_blocks():
            lp = BD.BLOCKS / b["block"] / "district_labels.npz"
            if int(b["crs"].split(":")[1]) != epsg or not lp.exists():
                continue
            z = np.load(lp); m = np.isin(z["labels"], list(ids))
            if not m.any():
                continue
            r, _ = BD.EB.read_tif(BD.BLOCKS / b["block"] / f"{b['block']}_refl_int16.tif")
            r0 = int((g["ytop"] - z["ytop"]) // 10); c0 = int((z["x0"] - g["x0"]) // 10)
            rr, cc = np.nonzero(m)
            vals = mos[:, rr + r0, cc + c0]
            checked += rr.size; bad += int((vals != r[:, rr, cc]).any(0).sum())
        del mos
    shutil.rmtree(test, ignore_errors=True)
    log(f"  recompile round trip: {checked} px compared, {bad} differ")
    return dict(pixels_compared=checked, pixels_differ=bad, districts=names)


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_ino == src.stat().st_ino:
            return
        dst.unlink()
    os.link(src, dst)


def step_stage(report):
    log("step 4a: staging HF layout (hard links)")
    for s, d in BD.districts().items():
        src = BD.DIST_OUT / d["belt"] / d["name"]
        if (src / "metadata.json").exists():
            for p in src.iterdir():
                link(p, STAGE / d["belt"] / d["name"] / p.name)
    for b in BD.plan_blocks():
        src = BD.BLOCKS / b["block"]
        if b.get("status") != "done":
            continue
        for rel in ("raw/openEO.tif", "raw/job-results.json", "metadata.json", "graph.json",
                    "recipe_v2.json"):
            if (src / rel).exists():
                link(src / rel, STAGE / "source_blocks" / b["block"] / rel)
    for p in (NEP / "roads").iterdir():
        link(p, STAGE / "roads" / p.name)
    link(NEP / "districts_index.csv", STAGE / "districts_index.csv")
    link(NEP / "plan/boundaries/nepal.geojson", STAGE / "nepal_boundary.geojson")
    link(NEP / "plan/blocks.json", STAGE / "plan/blocks.json")
    (STAGE / "scripts").mkdir(parents=True, exist_ok=True)
    for sc in ("recompile_nepal.py", "build_districts.py", "export_nepal.py",
               "nepal_boundaries.py", "finalize_nepal.py"):
        shutil.copy2(ROOT / "scripts" / sc, STAGE / "scripts" / sc)
    (STAGE / "verification.json").write_text(json.dumps(report, indent=1, default=str))
    (STAGE / "README.md").write_text(readme(report))


def readme(rep):
    v = rep.get("verify", {})
    rt = rep.get("recompile", {})
    return f"""---
license: other
license_name: copernicus-sentinel-data-and-odbl
license_link: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
pretty_name: Nepal Sentinel-2 dry-season composite 2023-24, cut by district
---
# Nepal Sentinel-2 dry-season composite (2023-11-01 .. 2024-04-30), cut by district

Contains modified Copernicus Sentinel data [2023-2024], processed with the CDSE openEO backend.
Roads and boundaries: (c) OpenStreetMap contributors, ODbL 1.0 (OSM extract 2026-12-19).

## Layout
```
himal/<district>/   pahad/<district>/   terai/<district>/     (census ecological belts, 16/40/21)
    <district>_<epsg>_refl_int16.tif    B02,B03,B04,B08,B11,B12, DN 0-10000 (/10000), nodata -32768
    <district>_<epsg>_counts_uint16.tif valid_count, snow_count, cloud_shadow_count, nodata 0
    <district>_<epsg>_mask_uint8.tif    1 = pixel belongs to this district
    <district>_<epsg>_preview.png       RGB quick look (1/4 resolution)
    <district>_roads.shp (+dbf/shx/prj/cpg)  OSM roads clipped exactly to the district
    boundary.geojson, metadata.json     (sha256 of every file, source blocks, stats)
roads/nepal_roads.shp                   all district road files merged (field `district`)
source_blocks/<block>/raw/openEO.tif    int32 files exactly as returned by openEO (+ graph, metadata)
districts_index.csv, nepal_boundary.geojson, plan/blocks.json, verification.json
scripts/recompile_nepal.py              stitch districts back into seamless mosaics
```
`<epsg>` is 32644 (west of 84E) or 32645 (east of it). Districts crossing 84E
(Kaski, Chitwan, Manang, Mustang, Nawalpur, Palpa, Syangja, Tanahun) have one file
set per zone. Nothing is resampled: every pixel is copied verbatim from the openEO
output on the zone's 10 m grid, and a pixel belongs to the district containing its
centre, so the districts tile Nepal with no gaps or overlaps.

## Recompile mosaics
```
pip install numpy tifffile
python scripts/recompile_nepal.py --root . --out mosaic                  # all Nepal, one file set per UTM zone
python scripts/recompile_nepal.py --root . --out terai --belt terai --verify
python scripts/recompile_nepal.py --root . --out kaski --districts kaski syangja
```

## Recipe
Sentinel-2 L2A, scenes with <= 60 % cloud, SCL classes 0,1,3,8,9,10 masked, median over
the window, 10 m. Recommended validity rule: exclude pixels with
snow_count > 0.30 * valid_count or valid_count < 5 (snow kept in the composite).

## Verification
- districts built: {v.get('districts_built')} / 77; missing: {v.get('missing')}
- Nepal pixel centres without a district (sampled every 7th row/col): {v.get('gaps_px')}
- district pixel area / geodesic area: {v.get('pixel_area_over_geodesic')}
- roads: {v.get('roads_km_sum', 0):.0f} km in district files vs {v.get('roads_km_nepal', 0):.0f} km inside Nepal
- recompile round trip: {rt.get('pixels_compared')} px compared, {rt.get('pixels_differ')} differ
"""


def step_upload():
    from huggingface_hub import HfApi
    api = HfApi()
    repo = f"{api.whoami()['name']}/{REPO_NAME}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    files = {f.path for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True)}
    if any(p.startswith("blocks/") for p in files):
        api.delete_folder("blocks", repo_id=repo, repo_type="dataset",
                          commit_message="remove interim per-block layout")
        log("  removed interim blocks/ folder from the repo")
    log(f"step 4b: upload_folder -> {repo} (multi-commit, resumable: rerun to continue)")
    # huggingface_hub 2.x: upload_folder splits big folders into several
    # commits and resumes when re-run (upload_large_folder no longer exists).
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(STAGE),
                      commit_message="Nepal S2 2023-24 dry composite, cut by district",
                      ignore_patterns=[".cache/**", "**/.cache/**"])
    remote = {f.path: getattr(f, "size", None)
              for f in api.list_repo_tree(repo, repo_type="dataset", recursive=True)}
    local = {str(p.relative_to(STAGE)): p.stat().st_size for p in STAGE.rglob("*")
             if p.is_file() and ".cache" not in p.parts}
    missing = [k for k in local if k not in remote]
    size_bad = [k for k in local if k in remote and remote[k] not in (None, local[k])]
    log(f"  repo check: {len(local)} local files, missing {len(missing)}, size mismatch {len(size_bad)}")
    (NEP / "upload_check.json").write_text(json.dumps(dict(repo=repo, local=len(local),
                                                           missing=missing, size_mismatch=size_bad), indent=1))
    return repo, missing, size_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--upload-only", action="store_true",
                    help="skip cutting/checks (finalize_report.json must say no problems); stage + upload")
    args = ap.parse_args()
    if args.wait:
        log("waiting for the download to finish")
        while not download_finished():
            time.sleep(300)
    if args.upload_only:
        rep = json.loads((NEP / "finalize_report.json").read_text())
        if rep.get("problems"):
            raise SystemExit(f"last checks reported problems: {rep['problems']}")
        log("=== finalize upload-only (checks from finalize_report.json passed) ===")
        step_stage(rep)
        repo, miss, bad = step_upload()
        log(f"=== finalize done: {repo}; missing {len(miss)}, size mismatch {len(bad)} ===")
        return
    log("=== finalize start ===")
    step_labels(args.workers)
    missing = step_build()
    step_national_roads()
    rep = dict(verify=BD.verify(), not_buildable=missing)
    rep["index"] = step_index()
    rep["recompile"] = step_recompile_test()
    problems = []
    if rep["verify"]["missing"]:
        problems.append(f"districts missing: {rep['verify']['missing']}")
    if rep["recompile"]["pixels_differ"]:
        problems.append("recompile round trip differs")
    if any(r.get("overlap_conflicts") for r in rep["index"]):
        problems.append("overlap conflicts between blocks")
    rep["problems"] = problems
    (NEP / "finalize_report.json").write_text(json.dumps(rep, indent=1, default=str))
    log(f"checks done; problems: {problems or 'none'}")
    step_stage(rep)
    if not args.no_upload:
        repo, miss, bad = step_upload()
        log(f"=== finalize done: {repo}; missing {len(miss)}, size mismatch {len(bad)} ===")


if __name__ == "__main__":
    main()
