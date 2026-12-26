"""Addendum PDF: v2 label-coverage flaw + first all-Nepal model result.

    uv run --no-project --with reportlab --with matplotlib --with numpy --with shapely \
        --with pyproj python scripts/make_addendum_report.py --out ~/Downloads/addendum.pdf
"""
import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_team_report as T  # noqa: E402  (styles and table helper)
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

HOLD = ("kaski", "chitwan", "bajhang")
RUN = ROOT / "outputs/nepal/runs/runs/unetpp_pre_nall_s0"


def dil(x):
    p = np.pad(x, 1)
    out = np.zeros_like(x)
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + x.shape[0], dc:dc + x.shape[1]]
    return out


def v2_inside_outside():
    B = ROOT / "outputs/nepal/plan/boundaries/districts"
    polys = {k: shape(json.loads((B / f"{k}.geojson").read_text())["features"][0]["geometry"]) for k in HOLD}
    for p in polys.values():
        shapely.prepare(p)
    st = defaultdict(lambda: np.zeros(6))
    for r in csv.DictReader(open(ROOT / "outputs/v2/tiles/tiles.csv")):
        d = r["district"]; e = int(r["crs"].split(":")[1])
        lon, lat = Transformer.from_crs(e, 4326, always_xy=True).transform(float(r["x0"]) + 640, float(r["ytop"]) - 640)
        k = 0 if polys[d].contains(shapely.Point(lon, lat)) else 3
        st[d][k:k + 3] += [1, int(r["road_px"]), int(r["valid_px"])]
    return st


def label_share():
    old, new = defaultdict(lambda: np.zeros(2)), defaultdict(lambda: np.zeros(2))
    for r in csv.DictReader(open(ROOT / "outputs/v2/tiles/tiles.csv")):
        old[r["district"]] += [int(r["road_px"]), int(r["valid_px"])]
    for r in csv.DictReader(open(ROOT / "outputs/nepal/tiles/tiles.csv")):
        if r["role"] == "test":
            new[r["district"]] += [int(r["road_px"]), int(r["valid_px"])]
    return old, new


def per_district(thr):
    rows = {r["tile"]: r for r in csv.DictReader(open(ROOT / "outputs/nepal/tiles/tiles.csv"))}
    acc = defaultdict(lambda: np.zeros(5))
    for f in glob.glob(str(RUN / "pred" / "*.npy")):
        tid = Path(f).stem; r = rows[tid]
        d = ROOT / "outputs/nepal/tiles" / r["block"] / f"r{int(r['row']):04d}_c{int(r['col']):04d}"
        p = np.load(f)[0]; m = np.load(d / "mask.npy")[0] > 0; v = np.load(d / "valid.npy")[0] > 0
        pr = (p > thr) & v
        acc[r["district"]] += [(pr & dil(m)).sum(), pr.sum(), (m & dil(pr)).sum(), m.sum(), v.sum()]
    return acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
    m = json.loads((RUN / "metrics.json").read_text())
    thr = m["chosen_threshold"]; tall = m["test_all"][str(thr)]
    io = v2_inside_outside(); old, new = label_share(); pdist = per_district(thr)
    sp = json.loads((ROOT / "outputs/nepal/splits/split_nall.json").read_text())
    P, H1, H2, SM, table, bullets = T.P, T.H1, T.H2, T.SM, T.table, T.bullets
    st = [Paragraph("Addendum: evaluation flaw in chains 1\u20132 and first all-Nepal result",
                    T.ParagraphStyle("T", parent=H1, fontSize=17, leading=21, spaceAfter=2)),
          Paragraph(f"Follow-up to the report of 24 December 2026 \u00b7 {date.today():%d %B %Y}", SM),
          Spacer(1, 8), Paragraph("Summary", H1)]
    st += bullets([
        "<b>The chain 1\u20132 test sets contained large areas with no road labels.</b> Tiles covered "
        "rectangular export blocks extending beyond each district, while the OSM road labels covered only "
        "the district (Chitwan: a 50 km box). Correct predictions there counted as false positives, so the "
        "reported precision and F1 (0.39\u20130.51) are <b>understated</b>.",
        "The same unlabelled areas were in training, where they taught the models that roads are background. "
        "The \u201cthreshold always 0.7\u201d finding is partly this artifact.",
        "Comparisons between models in chains 1\u20132 were all made under the same flaw, so their ranking is "
        "probably still indicative, but it is not confirmed.",
        f"<b>First all-Nepal model</b> (pretrained UNet++ trained on 74 districts, tested on the held-out "
        f"Kaski, Chitwan and Bajhang with correct label coverage): <b>F1 {tall['f1']:.3f}</b>, precision "
        f"{tall['precision']:.3f}, recall {tall['recall']:.3f} (F1 {tall['f1_tol2']:.3f} at 2 px). This is "
        "<b>not directly comparable</b> with the earlier numbers, because both the training data and the "
        "evaluation changed.",
    ])
    st += [Paragraph("What was wrong", H1),
           Paragraph("For every chain 1\u20132 tile, we checked whether its centre lies inside the district "
                     "its labels came from:", P)]
    rows = [["District", "Tiles inside", "OSM road share inside", "Tiles outside", "OSM road share outside"]]
    for d in HOLD:
        a = io[d]; n = a[0] + a[3]
        rows.append([d.capitalize(), f"{int(a[0])}", f"{100 * a[1] / a[2]:.2f}%",
                     f"{int(a[3])} ({100 * a[3] / n:.0f}%)", f"{100 * a[4] / max(1, a[5]):.2f}%"])
    st += [table(rows, [2.8 * cm, 2.6 * cm, 3.6 * cm, 3.4 * cm, 3.8 * cm]), Spacer(1, 4),
           Paragraph("Between 30% and 48% of the old tiles lay outside the labelled area, where the road share is "
                     "essentially zero. These tiles were in the test sets of every split and in the training "
                     "and validation sets of the splits that trained on these districts.", P)]
    st += [Paragraph("The fix", H1),
           Paragraph("The all-Nepal tiles are cut from exact district polygons: only pixels inside the district "
                     "are valid, and labels come from the national OSM file, so every valid pixel has label "
                     "coverage. Tiles within one tile of a held-out district are excluded from training. Effect on "
                     "the label density of the three test districts:", P)]
    rows = [["District", "OSM road share, old test tiles", "OSM road share, new test tiles"]]
    for d in HOLD:
        rows.append([d.capitalize(), f"{100 * old[d][0] / old[d][1]:.2f}%", f"{100 * new[d][0] / new[d][1]:.2f}%"])
    st.append(table(rows, [3.5 * cm, 6 * cm, 6 * cm]))
    st += [Paragraph("First all-Nepal result", H1),
           Paragraph(f"Model: ImageNet-pretrained UNet++, chain 2 recipe, trained on {len(sp['train'])} tiles "
                     f"from {len(sp['train_districts'])} districts (5 epochs, fixed tile budget); validation "
                     f"{len(sp['val'])} tiles from the training districts; test {len(sp['test'])} tiles "
                     f"(every valid tile of Kaski, Chitwan and Bajhang). Threshold {thr} chosen on validation.", P)]
    rows = [["District", "Precision", "Recall", "F1 (1 px)", "Predicted / OSM road px"]]
    for d in HOLD:
        a = pdist[d]; Pp = a[0] / a[1]; Rr = a[2] / a[3]
        rows.append([d.capitalize(), f"{Pp:.3f}", f"{Rr:.3f}", f"{2 * Pp * Rr / (Pp + Rr):.3f}", f"{a[1] / a[3]:.2f}"])
    rows.append(["<b>All three</b>", f"<b>{tall['precision']:.3f}</b>", f"<b>{tall['recall']:.3f}</b>",
                 f"<b>{tall['f1']:.3f}</b>", "\u2013"])
    st.append(table(rows, [3.5 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 4.2 * cm]))
    st += [Paragraph("By threshold (all three districts)", H2)]
    rows = [["Threshold", "Precision", "Recall", "F1 (1 px)", "F1 (2 px)", "Predicted / OSM length",
             "MAJOR rec.", "MINOR rec.", "TRACK rec."]]
    for t, x in m["test_all"].items():
        cr = x["class_recall"]
        rows.append([("<b>%s</b>" % t) if float(t) == thr else t, f"{x['precision']:.3f}", f"{x['recall']:.3f}",
                     f"{x['f1']:.3f}", f"{x['f1_tol2']:.3f}", f"{x['km_pred'] / x['km_osm']:.2f}",
                     f"{cr['major']:.2f}", f"{cr['minor']:.2f}", f"{cr['track']:.2f}"])
    st.append(table(rows, [1.6 * cm, 1.7 * cm, 1.5 * cm, 1.6 * cm, 1.6 * cm, 2.4 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm]))
    st += [Spacer(1, 4)]
    st += bullets([
        "Predicted road length is now close to OSM (0.91\u00d7 at the chosen threshold), against a median "
        "2.4\u00d7 in chains 1\u20132.",
        "Precision is lowest in Bajhang, where OSM is sparse; part of its \u201cfalse positives\u201d is likely "
        "real unmapped roads. Only a manual check of a sample can separate the two.",
        f"Validation again picked the top of the threshold grid ({thr}); test F1 is flat between 0.8 and 0.9, so "
        "little is lost, but the grid should be extended further.",
        "Validation tiles come from the training districts, so checkpoint and threshold choice remain optimistic; "
        "this is one seed.",
    ])
    st += [Paragraph("Next", H1)]
    st += bullets([
        "Six more models of the data-scaling experiment are running (75% and 50% of the districts, each also "
        "producing out-of-fold predictions for the districts it did not see).",
        "Re-testing the chain 2 checkpoints on the new test tiles would separate how much of the improvement comes "
        "from more training data and how much from the corrected labels.",
        "The all-Nepal imagery (77 districts, cut exactly by district, with clipped OSM roads) is on a private "
        "Hugging Face dataset.",
    ])
    doc = SimpleDocTemplate(str(Path(args.out).expanduser()), pagesize=A4, leftMargin=1.8 * cm,
                            rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.7 * cm,
                            title="Addendum: evaluation flaw and first all-Nepal result")
    doc.build(st, onFirstPage=T.footer, onLaterPages=T.footer)
    print("wrote", Path(args.out).expanduser())


if __name__ == "__main__":
    main()
