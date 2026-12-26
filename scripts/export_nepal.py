"""All-Nepal Sentinel-2 export (same v2 recipe) + private Hugging Face upload.

Resumable and pausable. Reuses scripts/export_blocks.py unchanged (imported,
with its plan path and road-mask function swapped for national ones).

    start / continue:
        nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/export_nepal.py \
            >> outputs/nepal/export.log 2>&1 < /dev/null &
    pause (after the current block, uploads finish first):
        touch outputs/nepal/PAUSE
    continue after a pause:
        rm outputs/nepal/PAUSE   and run the start command again
    stop immediately (safe):
        pkill -f "[e]xport_nepal.py"
        The openEO job id is saved the moment the job is created, so the next
        run reattaches to it (waits / downloads) instead of paying for it again.
    progress:
        .venv/bin/python scripts/export_nepal.py --status

State: outputs/nepal/plan/blocks.json (per-block status, as export_blocks.py
writes it) and outputs/nepal/state.json (job ids, attempts, uploads, errors).
A failed block is retried once, after all pending blocks.

Network outages: before each job and on any network error the driver waits
for the openEO backend (backoff 30 s -> 10 min, PAUSE honoured). A network
error before a job exists does not count as an attempt; after the job exists,
the job stays open and is reattached. Every HTTP request has a timeout
(30 s connect / 300 s read). Four quick non-network failures in a row stop
the driver.
"""
import argparse
import fcntl
import json
import os
import queue
import shutil
import socket
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import export_blocks as EB  # noqa: E402
from nrt.shp import read_dbf, read_shp  # noqa: E402
from prepare_tiles import DEFAULT_CLASSES  # noqa: E402

NEP = ROOT / "outputs/nepal"
PLAN = NEP / "plan/blocks.json"
STATE = NEP / "state.json"
PAUSE = NEP / "PAUSE"
BLOCKS = NEP / "blocks"
ROADS = ROOT / "data/raw/osm/nepal_roads.shp"
BACKEND = "openeo.dataspace.copernicus.eu"
HF_NAME = "nepal-s2-2023-24-dry"
WORST_RATE = 0.026  # credits/km2, highest measured on the v2 blocks
MAX_ATTEMPTS = 2    # first try + one retry
MIN_FREE_GB = 25

EB.PLAN = PLAN
CURRENT = {"block": None}
QUICK_FAIL_S = 120      # a failure faster than this counts towards the churn guard
MAX_QUICK_FAILS = 4

# ------------------------------------------------------------------ network
# Every HTTP request without an explicit timeout gets one (connect 30 s, each
# read 300 s), so a dead connection can never hang the driver.
import requests  # noqa: E402

_orig_request = requests.Session.request


def _request_with_timeout(self, method, url, **kw):
    # Cap reads at 300 s even when a library passes a longer timeout (openeo
    # passes 20 min explicitly, which let a stalled download sit for 20 min).
    t = kw.get("timeout")
    if t is None:
        kw["timeout"] = (30, 300)
    elif isinstance(t, (int, float)):
        kw["timeout"] = (min(t, 30), min(t, 300))
    elif isinstance(t, tuple) and len(t) == 2:
        kw["timeout"] = (min(t[0] or 30, 30), min(t[1] or 300, 300))
    return _orig_request(self, method, url, **kw)


requests.Session.request = _request_with_timeout

NET_MARKERS = ("ConnectionError", "NameResolution", "name resolution", "Max retries exceeded",
               "Connection aborted", "Connection reset", "Connection refused",
               "RemoteDisconnected", "ChunkedEncodingError", "IncompleteRead", "ReadTimeout",
               "ConnectTimeout", "timed out", "JSONDecodeError", "SSLError", "ProxyError",
               "[502]", "[503]", "[504]", "Bad Gateway", "Service Unavailable", "Gateway Time")


def is_network_error(msg):
    return any(k in (msg or "") for k in NET_MARKERS)


def network_up(tries=3):
    """Backend answers with JSON within (20 s connect, 60 s read) on one of `tries` probes.
    (The CDSE capabilities endpoint sometimes takes >10 s; one slow probe is not an outage.)"""
    for i in range(tries):
        try:
            socket.getaddrinfo(BACKEND, 443)
            r = requests.get(f"https://{BACKEND}/openeo/1.2/", timeout=(20, 60))
            if r.status_code < 500 and "json" in r.headers.get("content-type", ""):
                return True
        except Exception:  # noqa: BLE001
            pass
        if i + 1 < tries:
            time.sleep(10)
    return False


def wait_for_network():
    """Block until the backend answers (backoff 30 s -> 10 min). False if paused meanwhile."""
    if network_up():
        return True
    log("network / openEO backend unreachable: waiting")
    t0, delay = time.time(), 30
    while not network_up():
        if PAUSE.exists():
            log("  PAUSE file seen while waiting for the network")
            return False
        time.sleep(delay)
        delay = min(delay * 2, 600)
    log(f"network back after {(time.time() - t0) / 60:.1f} min")
    return True


def note_network_event(st, block_id, msg):
    st.setdefault("network_events", []).append(
        dict(block=block_id, when=datetime.now().isoformat(), msg=(msg or "")[:200]))


def log(*a):
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ state
def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return dict(jobs={}, attempts={}, uploaded=[], errors={}, hf_repo=None)


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def load_plan():
    return json.loads(PLAN.read_text())


def all_blocks(plan):
    return [b for d in plan["districts"].values() for b in d["blocks"]]


def set_block(block_id, **kw):
    plan = load_plan()
    for b in all_blocks(plan):
        if b["block"] == block_id:
            b.update(kw)
    EB.save_plan(plan)


# ------------------------------------------------------------------ road mask
_ROADS = None


def national_road_mask(district, crs, x0, ytop, W, H):
    """Same drawing as export_blocks.road_mask, from the national shapefile,
    with a lon/lat bbox prefilter (the national file has ~10^5 ways)."""
    global _ROADS
    if _ROADS is None:
        _, shapes = read_shp(str(ROADS))
        _, recs = read_dbf(str(ROADS.with_suffix(".dbf")))
        keep = set(DEFAULT_CLASSES)
        _ROADS = []
        for s, r in zip(shapes, recs):
            if not s or not r or r.get("highway") not in keep:
                continue
            for ring in s:
                a = np.asarray(ring, float)
                _ROADS.append((a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max(), a))
        log(f"  loaded {len(_ROADS)} national road parts")
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    ex = [x0 - 100, x0 + W * 10 + 100]; ny = [ytop - H * 10 - 100, ytop + 100]
    lon, lat = inv.transform([ex[0], ex[1], ex[0], ex[1]], [ny[0], ny[0], ny[1], ny[1]])
    lo0, lo1, la0, la1 = min(lon), max(lon), min(lat), max(lat)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    n = 0
    for x_lo, y_lo, x_hi, y_hi, a in _ROADS:
        if x_hi < lo0 or x_lo > lo1 or y_hi < la0 or y_lo > la1:
            continue
        E, N = tr.transform(a[:, 0], a[:, 1])
        cols, rows = (np.asarray(E) - x0) / 10.0, (ytop - np.asarray(N)) / 10.0
        if cols.max() < -5 or cols.min() > W + 5 or rows.max() < -5 or rows.min() > H + 5:
            continue
        draw.line(list(zip(cols.tolist(), rows.tolist())), fill=255, width=3, joint="curve")
        n += 1
    return np.asarray(canvas) > 0, n


EB.road_mask = national_road_mask


# ------------------------------------------------------------------ openEO
def connect():
    import openeo
    return openeo.connect(BACKEND).authenticate_oidc()


def patch_create_job():
    """Record the job id the moment openEO creates it (for reattach)."""
    import openeo.rest.connection as oc
    orig = oc.Connection.create_job

    def create_job(self, *a, **k):
        job = orig(self, *a, **k)
        st = load_state()
        st["jobs"][CURRENT["block"]] = dict(job_id=job.job_id, consumed=False,
                                            created=datetime.now().isoformat())
        save_state(st)
        log(f"  [{CURRENT['block']}] job {job.job_id} recorded")
        return job

    oc.Connection.create_job = create_job


# ------------------------------------------------------------------ fully empty pixels
# openEO occasionally returns a small patch where every observation was cloud or
# shadow (cloud_shadow_count > 0, valid_count = sentinel = zero valid obs), so
# the median of all 6 reflectance bands is the int32 nodata sentinel.
# export_blocks.check_raw refuses any sentinel in reflectance. These pixels are
# the valid_count == 0 case, which the pipeline already writes as nodata, so
# here they are marked invalid (reflectance set out of range, which
# export_blocks treats as an anomaly -> nodata -32768; valid_count stays
# sentinel -> 0). Only when ALL 6 reflectance bands are sentinel AND
# valid_count is sentinel, and the patch is < 1 % of the block; any other
# sentinel (e.g. a single band) still fails the original check.
FULL_EMPTY_MAX_SHARE = 0.01
EMPTY_SEEN = {}
_orig_check_raw = EB.check_raw


def _check_raw_allow_empty(a, tags, b, out_dir):
    empty = (a[:6] == EB.MD).all(0) & (a[6] == EB.MD)
    n = int(empty.sum())
    if n and n / empty.size < FULL_EMPTY_MAX_SHARE:
        a[:6][:, empty] = -30000
        EMPTY_SEEN[b["block"]] = n
        print(f"  {n} px with zero valid observations and empty reflectance "
              f"({n / empty.size * 100:.4f}% of block) -> nodata")
    return _orig_check_raw(a, tags, b, out_dir)


EB.check_raw = _check_raw_allow_empty


def note_empty_in_metadata(block_id, extra=None):
    mp = BLOCKS / block_id / "metadata.json"
    if not mp.exists():
        return
    m = json.loads(mp.read_text())
    n = EMPTY_SEEN.get(block_id, 0)
    m["full_empty_pixels"] = n
    if n:
        m["full_empty_handling"] = ("pixels with zero valid observations (all cloud/shadow) whose 6 "
                                    "reflectance bands came back as the nodata sentinel; written as "
                                    "nodata like any valid_count == 0 pixel (export_nepal.py)")
    if extra:
        m.update(extra)
    mp.write_text(json.dumps(m, indent=1))


def run_eb(argv):
    """Run export_blocks.main with argv; return (ok, message)."""
    old = sys.argv
    sys.argv = ["export_blocks.py"] + argv
    try:
        EB.main()
        return True, ""
    except SystemExit as e:
        msg = str(e.code) if e.code not in (None, 0) else ""
        return (not msg or "COST > 50" in msg), msg
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return False, f"{type(e).__name__}: {e}"
    finally:
        sys.argv = old


def finish(block_id, ok, msg):
    st = load_state()
    if block_id in st["jobs"]:
        st["jobs"][block_id]["consumed"] = True
    b = next(x for x in all_blocks(load_plan()) if x["block"] == block_id)
    if b.get("status") == "done":
        st["errors"].pop(block_id, None)
        note_empty_in_metadata(block_id)
        if msg:
            log(f"  [{block_id}] note: {msg}")
    else:
        st["errors"][block_id] = msg or f"status {b.get('status')}"
        if b.get("status") not in ("failed",):
            set_block(block_id, status="failed", fail_reason=msg)
        log(f"  [{block_id}] FAILED: {msg}")
    save_state(st)
    return b.get("status") == "done"


def reattach(block_id, job_id):
    """Wait for / download a job created by an earlier run, then process it.
    Network errors wait for the network and continue; PAUSE returns False with
    the job left open (the next run reattaches again)."""
    log(f"[{block_id}] reattaching to job {job_id}")
    while True:
        if not wait_for_network():
            return False
        try:
            c = connect()
            job = c.job(job_id)
            while True:
                s = job.status()
                if s == "created":
                    log("  job was created but never started: starting it")
                    job.start()
                if s in ("created", "queued", "running"):
                    if PAUSE.exists():
                        log(f"  [{block_id}] PAUSE: leaving job {job_id} open for the next run")
                        return False
                    time.sleep(60)
                    continue
                break
            desc = job.describe()
            if s == "finished":
                raw_dir = BLOCKS / block_id / "raw"
                shutil.rmtree(raw_dir, ignore_errors=True)  # no partial files from a broken download
                job.get_results().download_files(target=raw_dir)
            break
        except Exception as e:  # noqa: BLE001
            m = f"{type(e).__name__}: {e}"
            if "JobNotFound" in m or "[404]" in m:
                return job_vanished(block_id, job_id, m)
            if is_network_error(m):
                st = load_state(); note_network_event(st, block_id, m); save_state(st)
                log(f"  [{block_id}] network error while attached ({m[:120]}): waiting, then retrying")
                time.sleep(30)
                continue
            raise
    if s != "finished":
        out_dir = BLOCKS / block_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "failure.json").write_text(json.dumps(desc, indent=1, default=str))
        set_block(block_id, status="failed", job_id=job_id, real_credits=desc.get("costs"))
        return finish(block_id, False, f"job {job_id} ended {s}")
    raw = sorted((BLOCKS / block_id / "raw").glob("*.tif"))[0]
    set_block(block_id, status="pending", job_id=job_id, real_credits=desc.get("costs"))
    ok, msg = run_eb(["--block", block_id, "--raw", str(raw), "--out-root", str(BLOCKS)])
    return finish(block_id, ok, msg)


def export_fresh(block_id):
    if not wait_for_network():
        return False
    st = load_state()
    prev_job = st["jobs"].get(block_id, {}).get("job_id")
    st["attempts"][block_id] = st["attempts"].get(block_id, 0) + 1
    save_state(st)
    set_block(block_id, status="pending")
    log(f"[{block_id}] export attempt {st['attempts'][block_id]}")
    ok, msg = run_eb(["--block", block_id, "--out-root", str(BLOCKS)])
    if not ok and is_network_error(msg):
        return network_abort(block_id, prev_job, msg)
    done = finish(block_id, ok, msg)
    if not done:
        j = load_state()["jobs"].get(block_id)
        if j and not j.get("redownload_tried") and job_finished(j["job_id"]):
            log(f"  [{block_id}] job finished on the backend: re-downloading (no new credits)")
            done = redownload(block_id, j["job_id"])
    return done


def network_abort(block_id, prev_job, msg):
    """A network error during a fresh export: never a real failure."""
    st = load_state()
    j = st["jobs"].get(block_id)
    if j and j["job_id"] != prev_job:  # the job exists on the backend: reattach to it later
        j["consumed"] = False
        j.pop("redownload_tried", None)
        set_block(block_id, status="running")
        log(f"  [{block_id}] network error after job {j['job_id']} was created: "
            f"will reattach when the network is back ({msg[:120]})")
    else:  # nothing was submitted: the attempt does not count
        st["attempts"][block_id] = max(0, st["attempts"].get(block_id, 1) - 1)
        set_block(block_id, status="pending")
        log(f"  [{block_id}] network error before any job was created: attempt not counted "
            f"({msg[:120]})")
    st["errors"].pop(block_id, None)
    note_network_event(st, block_id, msg)
    save_state(st)
    return False


def job_vanished(block_id, job_id, msg):
    """The recorded job no longer exists (e.g. deleted before it started)."""
    st = load_state()
    st["jobs"].pop(block_id, None)
    st["attempts"][block_id] = max(0, st["attempts"].get(block_id, 1) - 1)
    st["errors"].pop(block_id, None)
    save_state(st)
    set_block(block_id, status="pending")
    log(f"  [{block_id}] job {job_id} not found on the backend ({msg[:100]}): block back to pending")
    return False


def job_finished(job_id):
    for _ in range(2):
        try:
            return connect().job(job_id).status() == "finished"
        except Exception as e:  # noqa: BLE001
            m = f"{type(e).__name__}: {e}"
            log(f"  could not query job {job_id}: {m[:150]}")
            if not (is_network_error(m) and wait_for_network()):
                return False
    return False


def redownload(block_id, job_id):
    st = load_state()
    st["jobs"][block_id]["redownload_tried"] = True
    st["jobs"][block_id]["consumed"] = False
    save_state(st)
    shutil.rmtree(BLOCKS / block_id / "raw", ignore_errors=True)
    for attempt in (1, 2, 3):
        try:
            return reattach(block_id, job_id)
        except Exception as e:  # noqa: BLE001
            log(f"  [{block_id}] re-download attempt {attempt} failed: {type(e).__name__}: {e}")
            time.sleep(60)
    return finish(block_id, False, "re-download failed 3 times")


# ------------------------------------------------------------------ HF upload
def hf_setup(st):
    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/{HF_NAME}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not st.get("readme_uploaded"):
        api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md",
                        repo_id=repo, repo_type="dataset",
                        commit_message="dataset card")
        st["readme_uploaded"] = True
    st["hf_repo"] = repo
    save_state(st)
    return api, repo


def uploader(api, repo, q, lock):
    while True:
        block_id = q.get()
        if block_id is None:
            q.task_done()
            return
        try:
            api.upload_folder(repo_id=repo, repo_type="dataset",
                              folder_path=str(BLOCKS / block_id),
                              path_in_repo=f"blocks/{block_id}",
                              commit_message=f"block {block_id}")
            with lock:
                st = load_state()
                if block_id not in st["uploaded"]:
                    st["uploaded"].append(block_id)
                st.get("upload_errors", {}).pop(block_id, None)
                save_state(st)
            log(f"  [{block_id}] uploaded to HF")
        except Exception as e:  # noqa: BLE001
            with lock:
                st = load_state()
                st.setdefault("upload_errors", {})[block_id] = f"{type(e).__name__}: {e}"[:300]
                save_state(st)
            log(f"  [{block_id}] HF upload failed (retried next run): {type(e).__name__}: {e}")
        q.task_done()


def upload_plan(api, repo):
    try:
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(NEP / "plan"),
                          path_in_repo="plan", commit_message="plan + boundaries")
    except Exception as e:  # noqa: BLE001
        log(f"plan upload failed: {type(e).__name__}: {e}")


README = """---
license: other
license_name: copernicus-sentinel-data
license_link: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
pretty_name: Nepal Sentinel-2 dry-season composite 2023-24
---
# Nepal Sentinel-2 dry-season composite (2023-11-01 .. 2024-04-30)

Contains modified Copernicus Sentinel data [2023-2024], processed with the CDSE openEO backend.

Whole-country Sentinel-2 L2A median composite after SCL masking (classes 0,1,3,8,9,10 masked,
max scene cloud cover 60%), bands B02,B03,B04,B08,B11,B12 at 10 m, plus per-pixel
valid_count, snow_count and cloud_shadow_count. Blocks on a 40 km grid per UTM zone
(EPSG:32644 west of 84E, EPSG:32645 east of it); the backend grid is kept as returned and
never resampled (actual transform in each metadata.json).

Per block `blocks/<block>/`:
- `raw/openEO.tif` - int32 as returned by openEO (9 bands)
- `<block>_refl_int16.tif` - 6 reflectance bands, DN 0-10000, nodata -32768
- `<block>_counts_uint16.tif` - valid/snow/cloud-shadow counts, nodata 0
- `metadata.json`, `graph.json` (openEO process graph), `recipe_v2.json`, `preview_rgb.png`

`plan/` holds the block plan and the national/district boundaries (from OpenStreetMap,
(c) OpenStreetMap contributors, ODbL).
"""


# ------------------------------------------------------------------ status
def status():
    plan, st = load_plan(), load_state()
    bl = all_blocks(plan)
    by = {}
    for b in bl:
        by.setdefault(b.get("status") or "pending", []).append(b["block"])
    spent = sum(float(b.get("real_credits") or 0) for b in bl)
    done = [b for b in bl if b.get("status") == "done"]
    left_km2 = sum(b["billed_km2"] for b in bl if b.get("status") != "done")
    rate = (sum(float(b.get("real_credits") or 0) for b in done) /
            max(1e-9, sum(b["billed_km2"] for b in done))) if done else None
    print(f"blocks: {len(bl)} total; " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by.items())))
    print(f"credits spent: {spent:.0f}; measured rate "
          f"{rate if rate is None else round(rate, 4)} cr/km2; remaining "
          f"{left_km2:.0f} km2 (~{left_km2 * (rate or 0.017):.0f} credits)")
    jt = [b for b in done if b.get("completed")]
    print(f"uploaded to HF: {len(st['uploaded'])}/{len(done)} done blocks "
          f"(repo {st.get('hf_repo')}); upload errors: {len(st.get('upload_errors', {}))}")
    open_jobs = {k: v["job_id"] for k, v in st["jobs"].items() if not v.get("consumed")}
    print(f"open (reattachable) jobs: {open_jobs or 'none'}")
    if st["errors"]:
        print("errors:")
        for k, v in st["errors"].items():
            print(f"  {k} (attempts {st['attempts'].get(k)}): {v}")
    print(f"paused: {PAUSE.exists()}; running: {is_running()}")
    del jt


def is_running():
    lockf = NEP / "export.lock"
    if not lockf.exists():
        return False
    with open(lockf) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True


# ------------------------------------------------------------------ main
def process_raw(block_ids):
    """Re-run conversion/checks on blocks whose raw download already exists."""
    lockf = open(NEP / "export.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("export_nepal.py is running; stop it first")
    import openeo
    c = openeo.connect(BACKEND).authenticate_oidc_refresh_token()
    for bid in block_ids:
        raw = BLOCKS / bid / "raw" / "openEO.tif"
        st = load_state()
        j = st["jobs"].get(bid, {})
        if not raw.exists():
            log(f"[{bid}] no raw file - skipped"); continue
        costs = None
        if j.get("job_id"):
            try:
                costs = c.job(j["job_id"]).describe().get("costs")
            except Exception as e:  # noqa: BLE001
                log(f"  could not read costs of {j['job_id']}: {e}")
        set_block(bid, status="pending", job_id=j.get("job_id"), real_credits=costs)
        log(f"[{bid}] processing existing raw file (job {j.get('job_id')}, credits {costs})")
        CURRENT["block"] = bid
        ok, msg = run_eb(["--block", bid, "--raw", str(raw), "--out-root", str(BLOCKS)])
        CURRENT["block"] = None
        done = finish(bid, ok, msg)
        log(f"[{bid}] {'done' if done else 'FAILED: ' + msg}")
    status()


def next_action(plan, st):
    for bid, j in st["jobs"].items():
        if not j.get("consumed"):
            return "reattach", bid, j["job_id"]
    bl = all_blocks(plan)
    for b in sorted(bl, key=lambda x: x["block"]):  # finished-but-not-downloaded jobs first
        j = st["jobs"].get(b["block"])
        if b.get("status") != "done" and j and not j.get("redownload_tried"):
            return "redownload", b["block"], j["job_id"]
    for b in sorted(bl, key=lambda x: x["block"]):
        if b.get("status") in (None, "pending", "running") and st["attempts"].get(b["block"], 0) == 0:
            return "fresh", b["block"], None
    for b in sorted(bl, key=lambda x: x["block"]):
        if b.get("status") != "done" and st["attempts"].get(b["block"], 0) < MAX_ATTEMPTS:
            return "fresh", b["block"], None
    return None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--budget", type=float, default=9500,
                    help="stop before total real credits of this plan would exceed this")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--process-raw", nargs="+", metavar="BLOCK",
                    help="process the already-downloaded raw file of these blocks (no new job)")
    args = ap.parse_args()
    if args.status:
        return status()
    if args.process_raw:
        return process_raw(args.process_raw)

    NEP.mkdir(parents=True, exist_ok=True)
    lockf = open(NEP / "export.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another export_nepal.py is running")
    log(f"=== export_nepal start (pid {os.getpid()}) ===")
    if PAUSE.exists():
        log(f"{PAUSE} exists: remove it to continue"); return

    import openeo
    while True:
        if not wait_for_network():
            log("paused while waiting for the network"); return
        try:
            openeo.connect(BACKEND).authenticate_oidc_refresh_token()
            break
        except Exception as e:  # noqa: BLE001
            if is_network_error(f"{type(e).__name__}: {e}"):
                time.sleep(30); continue
            raise SystemExit(f"openEO login needed (refresh token not usable: {type(e).__name__}). "
                             "Log in interactively once, then rerun.")
    patch_create_job()

    st = load_state()
    api = repo = None
    q, lock = queue.Queue(), threading.Lock()
    if not args.no_upload:
        api, repo = hf_setup(st)
        threading.Thread(target=uploader, args=(api, repo, q, lock), daemon=True).start()
        st = load_state()
        for b in all_blocks(load_plan()):
            if b.get("status") == "done" and b["block"] not in st["uploaded"]:
                q.put(b["block"])
        log(f"HF repo {repo} (private); {q.qsize()} blocks queued for upload")

    reason = "all blocks handled"
    quick_fails = 0
    while True:
        if PAUSE.exists():
            reason = "paused (PAUSE file)"; break
        free = shutil.disk_usage(str(ROOT)).free / 1e9
        if free < MIN_FREE_GB:
            reason = f"disk free {free:.0f} GB < {MIN_FREE_GB} GB"; break
        plan, st = load_plan(), load_state()
        kind, bid, job_id = next_action(plan, st)
        if kind is None:
            break
        spent = sum(float(b.get("real_credits") or 0) for b in all_blocks(plan))
        b = next(x for x in all_blocks(plan) if x["block"] == bid)
        if kind == "fresh" and spent + b["billed_km2"] * WORST_RATE > args.budget:
            reason = f"budget: spent {spent:.0f} + worst-case {b['billed_km2'] * WORST_RATE:.0f} > {args.budget:.0f}"
            break
        CURRENT["block"] = bid
        t_act = time.time()
        if kind == "redownload":
            ok = job_finished(job_id) and redownload(bid, job_id)
            if not ok:  # results expired / job not finished: fall back to a fresh export
                st = load_state(); st["jobs"][bid]["redownload_tried"] = True; save_state(st)
        else:
            ok = reattach(bid, job_id) if kind == "reattach" else export_fresh(bid)
        CURRENT["block"] = None
        st_now = load_state()
        real_fail = (not ok and not PAUSE.exists() and bid in st_now["errors"])
        if real_fail and time.time() - t_act < QUICK_FAIL_S:
            quick_fails += 1
            if quick_fails >= MAX_QUICK_FAILS:
                reason = (f"{quick_fails} blocks in a row failed within {QUICK_FAIL_S} s "
                          f"(last: {st_now['errors'][bid][:150]}) - check the backend")
                break
        elif ok:
            quick_fails = 0
        if ok and api:
            q.put(bid)
        log(f"  progress: {sum(1 for x in all_blocks(load_plan()) if x.get('status') == 'done')}"
            f"/{len(all_blocks(load_plan()))} done, credits spent "
            f"{sum(float(x.get('real_credits') or 0) for x in all_blocks(load_plan())):.0f}")
    log(f"stopping: {reason}")
    if api:
        log(f"waiting for {q.qsize()} queued uploads")
        q.put(None); q.join()
        upload_plan(api, repo)
    status()


if __name__ == "__main__":
    main()
