"""Run a trained checkpoint over tiles and vectorize predictions to a shapefile.

Usage:
    python scripts/predict_to_shp.py --ckpt outputs/colab_kaski_unet/best.pt \
        --tiles data/processed/kaski --out outputs/pred_kaski.shp --threshold 0.5

Writes <out>.shp/.shx/.dbf/.prj (WGS84 polylines) plus <out>.geojson for
quick viewing. Prints predicted km next to the OSM label km of the same
tiles, so the two can be compared side by side.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nrt.data import SentinelRoadTiles  # noqa: E402
from nrt.metrics import length_km  # noqa: E402
from nrt.models import build_model  # noqa: E402
from nrt.vectorize import mask_to_lonlat_lines, write_shapefile  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--out", required=True, help="output .shp path")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-len", type=int, default=8, help="min skeleton length (px)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(args.ckpt, map_location=device)
    a = ckpt["args"]
    model = build_model(a["model"], in_ch=a["in_ch"],
                        input_upsample=a["input_upsample"],
                        deep_supervision=False,
                        norm=a.get("norm", "bn")).to(device).eval()
    model.load_state_dict(ckpt["model"])

    ds = SentinelRoadTiles(args.tiles)
    lines = []
    pred_px = osm_px = 0
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    with torch.no_grad():
        for i in range(n):
            img, mask = ds[i]
            meta = ds.meta(i)
            logits = model(img[None].to(device))
            if isinstance(logits, list):
                logits = logits[-1]
            pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() > args.threshold)
            pred_px += int(pred.sum())
            osm_px += int(mask.sum())
            w, s, e, nn = meta["bounds"]
            lines += mask_to_lonlat_lines(pred, w, s, e, nn, min_len=args.min_len)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_shapefile(str(out), lines)
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": i},
         "geometry": {"type": "LineString", "coordinates": ln}}
        for i, ln in enumerate(lines)]}
    out.with_suffix(".geojson").write_text(json.dumps(gj))

    print(f"tiles: {n}")
    print(f"OSM label length : {length_km(torch.tensor(float(osm_px))):8.1f} km")
    print(f"predicted length : {length_km(torch.tensor(float(pred_px))):8.1f} km")
    print(f"{len(lines)} polylines -> {out}")


if __name__ == "__main__":
    main()
