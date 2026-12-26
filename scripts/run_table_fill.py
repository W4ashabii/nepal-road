"""Fill the empty cells of the results table (user request, 2026-12-24).

Runs, 3 seeds, with chain 2's own training/eval code and ledger
(outputs/v2/runs2/runs.csv):
  unetpp_pre on split c              (same recipe as Phase 3 'pre')
4a and fm_unet on split f are already in chain 2 (Phase 6). The 4d (c/e/f)
and 4a (split c) cells were cancelled by the user on 2026-12-24.

    nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/run_table_fill.py --wait \
        >> outputs/v2/runs2/table_fill.log 2>&1 < /dev/null &

--wait: start only after chain 2 has exited AND all its Phase 6 runs are in the
ledger (a paused chain is waited for, never raced). Resumable: finished runs
are skipped. Failed runs are not resubmitted (same rule as the chain).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_all_v2b as C  # noqa: E402

PHASE6 = [f"{m}_split{s}_s{sd}" for s in ("e", "f") for sd in (0, 1, 2)
          for m in ("fm_unet", "fmv2_4a")]


def chain_running():
    return subprocess.run(["pgrep", "-f", "run_all_v2b.py --phases"],
                          capture_output=True).returncode == 0


def phase6_done():
    rows = C.R.load_runs(C.WORK)
    return all(rows.get(r, {}).get("status") in C.R.TERMINAL for r in PHASE6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()
    if args.wait:
        C.log("table fill: waiting for chain 2 to finish Phase 6")
        while chain_running() or not phase6_done():
            time.sleep(300)
    C.log("##### TABLE FILL #####")
    C.check_split("c")
    for sd in (0, 1, 2):
        rid = f"unetpp_pre_splitc_s{sd}"
        if C._status(rid) not in C.R.TERMINAL:
            C.run_base(dict(run_id=rid, model="unetpp", split="c", seed=sd,
                            variant="unetpp_pre"), w_cldice=0.0, variant="pre")
    C.phase_report("table_fill")
    C.log("##### TABLE FILL done #####")


if __name__ == "__main__":
    main()
