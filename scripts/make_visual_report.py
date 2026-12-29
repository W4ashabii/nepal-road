"""Visual review report (landscape PDF, mostly figures).

    uv run --no-project --with reportlab --with pillow python scripts/make_visual_report.py \
        --shots img1.png img2.png --out ~/Downloads/nepal_roads_visual_review.pdf
Figures come from scripts/render_report_figs.py (outputs/nepal/report_figs/).
"""
import argparse
from datetime import date
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs/nepal/report_figs"
PAGE = landscape(A4); W = PAGE[0] - 2.4 * cm
INK = colors.HexColor("#1d2330"); MUTED = colors.HexColor("#5b6472")
T = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=24, leading=28, textColor=INK)
H = ParagraphStyle("H", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=4)
C = ParagraphStyle("C", fontName="Helvetica", fontSize=10.5, leading=13, textColor=MUTED, spaceAfter=6)
B = ParagraphStyle("B", fontName="Helvetica", fontSize=13, leading=18, textColor=INK, leftIndent=14, bulletIndent=2)
KEY = ("<font color='#3d8bff'><b>&#9644; OSM road</b></font> &nbsp;&nbsp; "
       "<font color='#1fb84a'><b>&#9644; model road on OSM</b></font> &nbsp;&nbsp; "
       "<font color='#e01f1f'><b>&#9644; model road NOT in OSM</b></font> &nbsp;&nbsp; "
       "<font color='#f0920a'><b>&#9644; OSM road the model missed</b></font>")


def img(path, width, max_h=None, cache=FIG / "_pdf"):
    cache.mkdir(exist_ok=True)
    im = PILImage.open(path).convert("RGB")
    if im.width > 2200:
        im = im.resize((2200, int(im.height * 2200 / im.width)))
    out = cache / (Path(path).stem + ".jpg"); im.save(out, quality=88)
    h = width * im.height / im.width
    if max_h and h > max_h:
        width, h = width * max_h / h, max_h
    return Image(str(out), width=width, height=h)


def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica", 8); canvas.setFillColor(MUTED)
    canvas.drawString(1.2 * cm, 0.7 * cm, "Nepal roads from Sentinel-2 · visual review · imagery: Esri World Imagery; roads: © OpenStreetMap contributors")
    canvas.drawRightString(PAGE[0] - 1.2 * cm, 0.7 * cm, str(doc.page)); canvas.restoreState()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shots", nargs=2, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = [Paragraph("How well does the all-Nepal road model work?", T),
         Paragraph(f"Visual review of the model trained on 74 districts, on three districts it never saw · {date.today():%d %B %Y}", C),
         Spacer(1, 6)]
    s += [Paragraph(t, B, bulletText="•") for t in (
        "<b>Finds most roads:</b> 86–90% of OSM roads, after joining broken lines",
        "<b>Finds roads OSM is missing</b>, especially in remote Bajhang",
        "<b>Lines were broken</b>, so we joined them, but <b>joining adds false roads</b> (field edges, rivers, towns)",
        "<b>More training districts help little</b> beyond half of Nepal")]
    s += [Spacer(1, 8), img(FIG / "chart_scaling.png", W * 0.62)]
    # your screenshots
    s += [PageBreak(), Paragraph("What it looks like", H), Paragraph(KEY, C)]
    s += [Table([[img(a.shots[0], W / 2 - 0.2 * cm), img(a.shots[1], W / 2 - 0.2 * cm)],
                 [Paragraph("<b>Chitwan (plains):</b> green follows the visible roads almost everywhere — but in pieces", C),
                  Paragraph("<b>Bajhang (mountains):</b> red = real switchback roads that OSM does not have", C)]],
                colWidths=[W / 2, W / 2], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))]
    # four categories
    for d, cap in (("chitwan", "Chitwan: nearly everything found; extras are short field tracks; very few misses"),
                   ("bajhang", "Bajhang: switchback roads matched; extras along the riverbank (errors) and a village loop"),
                   ("kaski", "Kaski town: dense streets become a mesh across rooftops; misses are short hillside tracks")):
        s += [PageBreak(), Paragraph(f"{d.capitalize()}: side by side", H), Paragraph(cap, C),
              img(FIG / f"cats_{d}.png", W), Spacer(1, 4), Paragraph(KEY, C)]
    # breaks -> joined
    for f, title, cap in (
            ("cand_unmapped_bajhang_0.png", "Problem 1: broken lines, joined (Bajhang)",
             "Before: only very confident pixels, one 1.28 km tile at a time. After: overlapping windows, lines grown "
             "through weaker pixels, short gaps bridged. These unmapped mountain roads become continuous."),
            ("cand_breaks_chitwan_0.png", "Problem 1: broken lines, joined (Chitwan hills)",
             "Dashed green roads become continuous; but new red lines also appear through forest."),
            ("cand_join_errors_kaski_0.png", "Problem 2: joining adds false roads (Kaski)",
             "Growing lines through weaker pixels follows terraces and field edges: a mesh of roads that do not exist."),
            ("cand_join_errors_chitwan_0.png", "Problem 2: joining adds false roads (Chitwan plains)",
             "Gaps close, but field boundaries and canals are also turned into roads.")):
        s += [PageBreak(), Paragraph(title, H), Paragraph(cap, C), img(FIG / f, W, max_h=15.2 * cm)]
    # trade-off
    s += [PageBreak(), Paragraph("The trade-off", H),
          Paragraph("Joining finds more of the OSM roads (recall up) but adds lines OSM does not have (precision down). "
                    "Some of those are real unmapped roads, so true precision is higher than shown.", C),
          img(FIG / "chart_before_after.png", W * 0.8)]
    s += [Spacer(1, 10), Paragraph("Next", H)]
    s += [Paragraph(t, B, bulletText="•") for t in (
        "<b>Clean the training labels:</b> real roads missing from OSM currently teach the model “no road”",
        "<b>Smarter joining:</b> stricter in towns and farmland, bridge only along the line direction",
        "<b>Hand-check a sample</b> of red lines to measure how many are real roads")]
    SimpleDocTemplate(str(Path(a.out).expanduser()), pagesize=PAGE, leftMargin=1.2 * cm, rightMargin=1.2 * cm,
                      topMargin=1.0 * cm, bottomMargin=1.2 * cm, title="Nepal roads visual review").build(
        s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", Path(a.out).expanduser())


if __name__ == "__main__":
    main()
