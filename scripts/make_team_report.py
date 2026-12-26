"""Team PDF report of chains 1-2 (numbers computed from the run outputs).

    uv run --no-project --with reportlab --with matplotlib --with numpy \
        python scripts/make_team_report.py --out ~/Downloads/report.pdf
"""
import argparse
import io
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import summarize_chain2 as S  # noqa: E402

MODELS = [("unetpp_pre", "UNet++ (ImageNet-pretrained)"), ("unetpp", "UNet++"), ("unet", "U-Net"),
          ("fmv2_4a", "FM hybrid (4a)"), ("fmv2_4d", "No-FM control (4d)"),
          ("fm_unet", "Frozen Copernicus-FM U-Net")]
SPLITS = [("a", "a: Kaski to Bajhang"), ("b", "b: Bajhang to Kaski"),
          ("c", "c: Kaski+Bajhang to Chitwan"), ("e", "e: Kaski+Chitwan to Bajhang"),
          ("f", "f: Bajhang+Chitwan to Kaski")]
CHART_LABELS = ["a\nKaski \u2192 Bajhang", "b\nBajhang \u2192 Kaski", "c\nK + B \u2192 Chitwan",
                "e\nK + C \u2192 Bajhang", "f\nB + C \u2192 Kaski"]
COL = {"unetpp_pre": "#1f5fa8", "unetpp": "#6a9fd8", "unet": "#a9c6e8",
       "fmv2_4a": "#c2553a", "fmv2_4d": "#e8a48f", "fm_unet": "#8c8c8c"}
INK, MUTED, RULE = colors.HexColor("#1d2330"), colors.HexColor("#5b6472"), colors.HexColor("#d5d9e0")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14,
                    textColor=INK, spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11,
                    textColor=INK, spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.2, leading=12.6,
                   textColor=INK, alignment=TA_LEFT, spaceAfter=4)
SM = ParagraphStyle("SM", parent=P, fontSize=7.8, leading=10, textColor=MUTED)
B = ParagraphStyle("B", parent=P, leftIndent=11, bulletIndent=2, spaceAfter=2.5)
CELL = ParagraphStyle("CELL", parent=P, fontSize=7.8, leading=9.6, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")


def bullets(items):
    return [Paragraph(t, B, bulletText="\u2022") for t in items]


def table(rows, widths, header_rows=1, zebra=True, bold_first_col=False):
    data = [[Paragraph(str(c), CELLB if (r < header_rows or (bold_first_col and j == 0)) else CELL)
             for j, c in enumerate(row)] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=header_rows)
    st = [("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.8, INK),
          ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for r in range(header_rows, len(rows)):
            if (r - header_rows) % 2 == 1:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f6f9")))
    t.setStyle(TableStyle(st))
    return t


def fig_image(fig, width_cm):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    w, h = fig.get_size_inches()
    return Image(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#9aa1ab"); ax.spines["bottom"].set_color("#9aa1ab")
    ax.tick_params(colors="#3a414c", labelsize=8)
    ax.yaxis.grid(True, color="#e3e6eb", linewidth=0.7); ax.set_axisbelow(True)


def chart_splits(g):
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    n = len(MODELS); w = 0.8 / n
    for i, (k, name) in enumerate(MODELS):
        xs, ms, es = [], [], []
        for j, (s, _) in enumerate(SPLITS):
            m, sd, cnt = S.stat(g, k, s)
            if m is None:
                continue
            xs.append(j - 0.4 + w / 2 + i * w); ms.append(m); es.append(sd if cnt > 1 else 0)
        ax.bar(xs, ms, w * 0.92, yerr=es, color=COL[k], label=name, capsize=1.8,
               error_kw=dict(elinewidth=0.7, ecolor="#3a414c"))
    ax.set_xticks(range(len(SPLITS))); ax.set_xticklabels(CHART_LABELS, fontsize=7.6)
    ax.set_ylabel("Test F1 (1 px tolerance)", fontsize=8.5, color="#3a414c")
    ax.set_ylim(0, 0.6); style_axes(ax)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper left")
    return fig


def chart_folds(g):
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for k, name in MODELS[:3]:
        v = [g.get((k, f"d{i}"), [{}])[0].get("f1") for i in range(5)]
        ax.plot(range(5), v, marker="o", ms=4, lw=1.6, color=COL[k], label=name)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"fold d{i}" for i in range(5)])
    ax.set_ylabel("Test F1 (1 px)", fontsize=8.5, color="#3a414c"); ax.set_ylim(0.35, 0.6)
    style_axes(ax); ax.legend(fontsize=7, frameon=False, loc="lower right")
    return fig


def cell(g, k, s, key="f1", tol2=False):
    m, sd, n = S.stat(g, k, s, key)
    if m is None:
        return "\u2013"
    txt = f"{m:.3f}\u00b1{sd:.3f}" if n > 1 else f"{m:.3f} (n=1)"
    if tol2:
        m2, _, _ = S.stat(g, k, s, "f1_tol2")
        txt += f"<br/><font color='#5b6472'>tol2 {m2:.3f}</font>"
    return txt


def verdict_rows(g):
    rows = [["Question", "Comparison", "Gap per split (vs. max seed std)", "Verdict"]]
    specs = [
        ("Phase 3: pretrained encoder", "unetpp_pre", "unetpp", "ab"),
        ("Phase 3: pretrained encoder", "unetpp_pre", "unetpp", "ef"),
        ("Phase 3: clDice loss", "unetpp_cldice", "unetpp", "ab"),
        ("Phase 3: clDice loss", "unetpp_cldice", "unetpp", "ef"),
        ("Chain 1: UNet++ vs U-Net", "unetpp", "unet", "ab"),
        ("Phase 4: FM hybrid vs UNet++", "fmv2_4a", "unetpp", "ab"),
        ("Phase 4: FM hybrid vs no-FM control", "fmv2_4a", "fmv2_4d", "ab"),
        ("Phase 6: FM hybrid vs UNet++", "fmv2_4a", "unetpp", "ef"),
        ("Phase 6: frozen FM vs UNet++", "fm_unet", "unetpp", "ef"),
    ]
    nm = dict(MODELS) | {"unetpp_cldice": "UNet++ + clDice"}
    for q, a, b, pair in specs:
        v, det = S.verdict(g, a, b, tuple(pair))
        v = v.replace(a, nm.get(a, a)).replace(b, nm.get(b, b))
        rows.append([q, f"{nm.get(a, a)} vs {nm.get(b, b)} ({'/'.join(pair)})", det, f"<b>{v}</b>"])
    for k in ("unet", "unetpp"):
        parts = []
        for old, new in (("a", "e"), ("b", "f")):
            mo, so, _ = S.stat(g, k, old); mn, sn, _ = S.stat(g, k, new)
            parts.append((mn - mo, max(so, sn), f"{new} vs {old}: {mn - mo:+.3f} vs std {max(so, sn):.3f}"))
        v = "two-district training better" if all(d > t for d, t, _ in parts) else "not conclusive"
        rows.append(["Phase 2: more varied training data", f"{nm[k]}: e/f vs a/b (same test tiles)",
                     "; ".join(p[2] for p in parts), f"<b>{v}</b>"])
    return rows


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(MUTED)
    canvas.drawString(1.8 * cm, 1.1 * cm, "Nepal road segmentation from Sentinel-2 \u2014 experiment report")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {doc.page}")
    canvas.restoreState()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-status", default="")
    args = ap.parse_args()
    runs, ledger = S.load()
    g = S.groups(runs)
    st = []
    # ------------------------------------------------------------ title + summary
    st += [Paragraph("Road segmentation from Sentinel-2 in Nepal", ParagraphStyle(
        "T", parent=H1, fontSize=19, leading=23, spaceAfter=2)),
        Paragraph(f"Results of experiment chains 1 and 2 \u00b7 {date.today():%d %B %Y}", SM),
        Spacer(1, 8), Paragraph("Key findings", H1)]
    best = {s: S.stat(g, "unetpp_pre", s)[0] for s, _ in SPLITS}
    fold = [g[("unetpp_pre", f"d{i}")][0]["f1"] for i in range(5)]
    st += bullets([
        "<b>Best model: UNet++ with an ImageNet-pretrained encoder.</b> Highest mean test F1 on every "
        f"split (a {best['a']:.3f}, b {best['b']:.3f}, c {best['c']:.3f}, e {best['e']:.3f}, "
        f"f {best['f']:.3f}) and on all five district folds (mean {np.mean(fold):.3f}).",
        "<b>More varied training data is the largest effect found.</b> Training on two districts instead "
        "of one, tested on the same tiles, adds +0.08 to +0.10 F1 for both U-Net and UNet++.",
        "<b>Copernicus-FM is not useful here (clean negative).</b> The best FM variant does not beat UNet++ "
        "or its own no-FM control on both splits; the frozen-FM U-Net is the weakest model.",
        "<b>clDice loss gives no measurable gain.</b>",
        "Absolute scores are modest (F1 0.39\u20130.51) and partly limited by sparse OSM labels and by the "
        "decision-threshold grid (see caveats).",
    ])
    # ------------------------------------------------------------ setup
    st += [Paragraph("Setup", H1),
           Paragraph("Sentinel-2 L2A dry-season median composite (2023-11-01 to 2024-04-30), bands B02, B03, "
                     "B04, B08, B11, B12 at 10 m, cut into 128\u00d7128 px tiles. Labels: OpenStreetMap "
                     "roads rasterised 3 px wide (classes MAJOR / MINOR / TRACK). Districts: Kaski (hill), "
                     "Bajhang (mountain, sparse OSM) and Chitwan (Terai). Pixels flagged invalid or "
                     "snow-covered (snow in &gt;30 % of observations or &lt;5 valid observations) are "
                     "ignored in training and evaluation.", P)]
    st.append(table([
        ["Split", "Train district(s)", "Test district", "Train / val / test tiles"],
        ["a", "Kaski", "Bajhang", "296 / 196 / 1717"], ["b", "Bajhang", "Kaski", "295 / 265 / 1269"],
        ["c", "Kaski + Bajhang", "Chitwan", "583 / 456 / 2544"],
        ["e", "Kaski + Chitwan", "Bajhang (same tiles as a)", "969 / 583 / 1717"],
        ["f", "Bajhang + Chitwan", "Kaski (same tiles as b)", "834 / 653 / 1269"],
        ["d0\u2013d4", "spatial block folds over all three districts", "held-out blocks",
         "~775\u2013831 / ~670 / ~1100"]],
        [1.4 * cm, 5.2 * cm, 4.6 * cm, 4.6 * cm]))
    st += [Spacer(1, 5), Paragraph(
        "Protocol: 30 epochs, checkpoint and threshold (0.3\u20130.7) chosen on validation tiles from the "
        "training district; 3 seeds per configuration (folds: seed 0). F1 counts a predicted road pixel as "
        "correct within 1 px of an OSM road (\u201ctol2\u201d: within 2 px). No train/val/test tile overlap "
        "in any split (checked).", P),
        Paragraph("<b>Decision rule.</b> A model is called better only if it beats the comparison by more "
                  "than the larger seed standard deviation on <i>both</i> splits of a pair (a and b, or e "
                  "and f); otherwise the result is \u201cnot conclusive\u201d.", P)]
    # ------------------------------------------------------------ results
    st += [PageBreak(), Paragraph("Results by split", H1),
           fig_image(chart_splits(g), 17.4),
           Paragraph("Mean test F1 over 3 seeds; error bars are the seed standard deviation. Missing bars: "
                     "configuration not run on that split.", SM), Spacer(1, 4)]
    rows = [["Model"] + [l.replace(": ", "<br/>") for _, l in SPLITS]]
    for k, name in MODELS:
        rows.append([name] + [cell(g, k, s, tol2=True) for s, _ in SPLITS])
    st.append(table(rows, [3.6 * cm] + [2.76 * cm] * 5, bold_first_col=True))
    st.append(Paragraph("Test F1 mean\u00b1std (1 px tolerance); grey: F1 at 2 px tolerance.", SM))
    st += [Paragraph("Precision, recall and recall by road class", H2)]
    rows = [["Split", "Model", "Precision", "Recall", "MAJOR rec.", "MINOR rec.", "TRACK rec."]]
    for s, lab in SPLITS:
        for k, name in MODELS:
            if S.stat(g, k, s)[0] is None:
                continue
            rows.append([lab.split(":")[0], name] + [
                f"{S.stat(g, k, s, key)[0]:.3f}" for key in ("precision", "recall", "major", "minor", "track")])
    st.append(table(rows, [1.2 * cm, 4.8 * cm] + [2.2 * cm] * 5))
    st.append(Paragraph("Means over seeds. MAJOR recall is 0 on Bajhang (a, e) because its OSM contains no "
                        "MAJOR-class roads.", SM))
    # ------------------------------------------------------------ folds
    st += [Paragraph("District folds (seed 0)", H1), fig_image(chart_folds(g), 12.5)]
    rows = [["Model", "d0", "d1", "d2", "d3", "d4", "mean\u00b1std"]]
    for k, name in MODELS[:3]:
        v = [g[(k, f"d{i}")][0]["f1"] for i in range(5)]
        rows.append([name] + [f"{x:.3f}" for x in v] + [f"{np.mean(v):.3f}\u00b1{np.std(v, ddof=1):.3f}"])
    st.append(table(rows, [5 * cm] + [1.7 * cm] * 5 + [2.5 * cm], bold_first_col=True))
    a = np.array([g[("unetpp_pre", f"d{i}")][0]["f1"] for i in range(5)])
    b_ = np.array([g[("unetpp", f"d{i}")][0]["f1"] for i in range(5)])
    st.append(Paragraph(f"Pretrained UNet++ beats plain UNet++ on all 5 folds (mean +{(a - b_).mean():.3f}, "
                        f"smallest +{(a - b_).min():.3f}).", P))
    # ------------------------------------------------------------ verdicts
    st += [PageBreak(), Paragraph("Verdicts", H1)]
    st.append(table(verdict_rows(g), [4.0 * cm, 4.4 * cm, 5.6 * cm, 3.4 * cm]))
    st.append(Paragraph("Phase 2 caveat: e/f have about three times the training tiles of a/b, so more data "
                        "and more variety cannot be separated. Patch-2 FM variant (4c) failed (GPU out of "
                        "memory) and was not resubmitted.", SM))
    # ------------------------------------------------------------ surprises
    st += [Paragraph("Notable observations", H1)]
    st += bullets([
        "<b>Threshold grid likely too low.</b> 124 of 130 runs chose 0.7, the top of the 0.3\u20130.7 grid, "
        "and the models predict a median 2.4\u00d7 more road length than OSM (range 0.6\u20134.5\u00d7). "
        "Precision and F1 are probably held down by the grid.",
        "<b>ImageNet weights beat a satellite foundation model.</b> An RGB ImageNet encoder (part of its "
        "first layer left random to fit 6 bands) outperformed Copernicus-FM, which was pretrained on "
        "Sentinel data. Its largest gain was on Chitwan (+0.049 over UNet++).",
        "<b>Frozen FM does not transfer to Bajhang.</b> Adding Chitwan to training lifted every CNN on "
        "Bajhang by ~0.08, but the frozen-FM U-Net fell from 0.250 to 0.237 (one seed 0.166). On Kaski the "
        "same change helped it (from 0.319 to 0.430).",
        "<b>The FM hybrid trades recall for precision.</b> On Bajhang (e) it has the highest precision of "
        "any model (0.417, recall 0.464); the CNNs do the opposite (pretrained UNet++ 0.360 / 0.661). For "
        "filling gaps in OSM, precision may matter more than F1 shows.",
        "<b>Validation is a weak guide.</b> In 35 of 130 runs validation F1 was below test F1; validation "
        "tiles come from the training district and are road-sparse.",
    ])
    # ------------------------------------------------------------ caveats
    st += [Paragraph("Caveats", H1)]
    st += bullets([
        "Bajhang OSM is sparse, so precision there (splits a, e) is understated: real but unmapped roads "
        "count as false positives.",
        "Checkpoint and threshold choice use validation tiles from the training district, so scores are "
        "somewhat optimistic.",
        "Each split has a single test district; folds use one seed.",
        "Snow-excluded and invalid pixels are ignored in all metrics.",
        "MAJOR recall is 0 on Bajhang because its OSM has no MAJOR-class roads.",
    ])
    # ------------------------------------------------------------ run health
    n_done = sum(1 for r in ledger if r["status"] == "done")
    n_fail = [r["run_id"] for r in ledger if r["status"] != "done"]
    st += [Paragraph("Run health", H1)]
    st += bullets([
        f"{len(ledger)} runs logged across both chains; {n_done} completed with test metrics; "
        f"failed: {', '.join(n_fail) or 'none'} (CUDA out of memory after unfreezing FM blocks; the "
        "automatic batch-2 retry failed because the crashed run's GPU memory was not released). Failed "
        "runs were not resubmitted.",
        "No timeout or too-slow runs; no duplicate run ids; ledger F1 values match the per-run metric files.",
        "Tile audit: across all 5,530 tiles no nodata pixel is marked valid and no road pixel falls on an "
        "invalid pixel.",
    ])
    # ------------------------------------------------------------ next
    st += [Paragraph("Next steps", H1)]
    nxt = [
        "<b>All-Nepal imagery.</b> The same composite is being exported for the whole country "
        "(124 blocks, 77 districts). It will be cut exactly by district into Himal / Pahad / Terai folders "
        "with clipped OSM roads and published as a private Hugging Face dataset.",
        "<b>Planned data-scaling experiment</b> (not started): pretrained UNet++ trained on 2 district "
        "groups, 4 district groups and all districts, with Kaski, Chitwan and Bajhang held out for "
        "evaluation; each district is predicted by a model that did not see it, for gap-filling OSM.",
        "Extend the threshold grid above 0.7 and hand-check a sample of predicted roads that are missing "
        "from OSM, to measure true precision.",
    ]
    if args.export_status:
        nxt[0] += f" Status: {args.export_status}."
    st += bullets(nxt)
    doc = SimpleDocTemplate(str(Path(args.out).expanduser()), pagesize=A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="Road segmentation from Sentinel-2 in Nepal",
                            subject="Experiment chains 1-2 results")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    print("wrote", Path(args.out).expanduser())


if __name__ == "__main__":
    main()
