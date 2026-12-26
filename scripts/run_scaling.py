"""All-Nepal data-scaling experiment: pretrained UNet++ (chain-2 'unetpp_pre').

Models (splits from scripts/make_tiles_nepal.py):
  nall          all 74 training districts (100 %)
  n4_0..n4_3    all but one of 4 longitude groups (75 %; out-of-fold for that group)
  n2_0, n2_1    all but one half (50 %; out-of-fold for that half)
Test for every model: every valid tile of the held-out Kaski, Chitwan, Bajhang.

Same recipe as chain 2 (batch 4 x accum 4, AdamW 1e-3, cosine, BCE+Dice,
pretrained UNet++ encoder) with a FIXED TILE-PASS BUDGET per model instead of
30 epochs: epochs = max(3, round(BUDGET / n_train)), so every model sees about
the same number of training tiles. Val (<= 3000 tiles from the training
districts) picks the checkpoint and the threshold; the threshold grid is
0.3-0.9 (chain 2 used 0.3-0.7 and nearly always picked 0.7).

    nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/run_scaling.py --wait \
        >> outputs/nepal/runs/scaling.log 2>&1 < /dev/null &

Resumable: finished runs (outputs/nepal/runs/runs.csv) are skipped; a run still
"done" without test metrics is evaluated from its checkpoint. Failed runs are
not resubmitted.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_all_v2b as C  # noqa: E402  (patches R.build for the 'pre' variant)

R = C.R
NEP = ROOT / "outputs/nepal"
ORDER = ["nall", "n4_0", "n4_1", "n4_2", "n4_3", "n2_0", "n2_1"]
BUDGET = 150_000  # training tile passes per model (~1.5-1.8 h on the RTX 4070)

R.TILES = NEP / "tiles"
R.SPLITS = NEP / "splits"
R.SPLIT_FILES.update({n: f"split_{n}.json" for n in ORDER})
R.CFG["val_thresholds"] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
C.WORK = NEP / "runs"


def tiling_running():
    return subprocess.run(["pgrep", "-f", "python[^ ]* scripts/make_tiles_nepal.py"], capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="wait for tiling + splits to finish")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    (C.WORK / "runs").mkdir(parents=True, exist_ok=True)
    (C.WORK / "cache").mkdir(exist_ok=True)
    if args.wait:
        C.log("scaling: waiting for tiles and splits")
        while tiling_running() or not (R.SPLITS / "splits_summary.json").exists():
            time.sleep(120)
    C.log("##### DATA-SCALING EXPERIMENT #####")
    for name in args.only or ORDER:
        C.check_split(name)
        rid = f"unetpp_pre_{name}_s0"
        st = C._status(rid)
        if st in R.TERMINAL:
            row = R.load_runs(C.WORK)[rid]
            if st == "done" and not row.get("f1_test") and (C.WORK / "runs" / rid / "best.pt").exists():
                C.log(f"[{rid}] done but not evaluated: evaluating checkpoint")
                C.CURRENT["variant"] = "pre"
                try:
                    R.eval_run(dict(run_id=rid, model="unetpp", split=name, seed=0), C.WORK)
                    C.update(rid, model="unetpp_pre")
                finally:
                    C.CURRENT["variant"] = None
            continue
        sp = R.load_split(name)
        epochs = max(3, round(BUDGET / len(sp["train"])))
        C.log(f"[{rid}] train {len(sp['train'])} tiles from {len(sp['train_districts'])} districts, "
              f"val {len(sp['val'])}, test {len(sp['test'])} -> {epochs} epochs "
              f"(~{epochs * len(sp['train'])} tile passes)")
        C.run_base(dict(run_id=rid, model="unetpp", split=name, seed=0, variant="unetpp_pre"),
                   epochs=epochs, variant="pre")
    C.log("##### DATA-SCALING EXPERIMENT done #####")


if __name__ == "__main__":
    main()
