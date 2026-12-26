"""Finish chain-2 runs that were stopped between training and test evaluation.

A run whose ledger row says `done` but has no f1_test (chain stopped during
eval) would be skipped forever on resume. This evaluates its saved best.pt
with the chain's own eval code (R.eval_run), which fills in the same row -
no retraining. Run it before resuming the chain:

    .venv/bin/python scripts/eval_pending_v2b.py
    nohup systemd-inhibit --what=sleep:idle .venv/bin/python scripts/run_all_v2b.py \
        --phases 4a,5,4b,6 >> outputs/v2/runs2/chain.log 2>&1 < /dev/null &
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_all_v2b as C  # noqa: E402  (main() is guarded; import only patches R.build)


def main():
    rows = C.R.load_runs(C.WORK)
    todo = [r for r in rows.values() if r.get("status") == "done" and not r.get("f1_test")]
    if not todo:
        print("nothing to evaluate")
        return
    for r in todo:
        rid = r["run_id"]
        ck = C.WORK / "runs" / rid / "best.pt"
        if not ck.exists():
            print(f"{rid}: no best.pt - cannot evaluate, needs a rerun")
            continue
        model = r["model"]
        C.CURRENT["variant"] = model if model.startswith("fmv2") else None
        spec = dict(run_id=rid, model=model, split=r["split"], seed=int(r["seed"]))
        print(f"{rid}: evaluating {ck}", flush=True)
        try:
            C.R.eval_run(spec, C.WORK)
        finally:
            C.CURRENT["variant"] = None
        print(f"{rid}: f1_test {C.R.load_runs(C.WORK)[rid].get('f1_test')}")


if __name__ == "__main__":
    main()
