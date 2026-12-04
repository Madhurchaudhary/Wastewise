"""Build the WasteWise project presentation (docs/presentation/WasteWise_Presentation.pptx).

Every number comes from the repository (docs/final_report.md, ml/reports/, e2e/results/latest/results.json).
Images are real artefacts: production E2E screenshots, evaluation plots and detector examples.

    python docs/presentation/build_deck.py          # needs python-pptx and Pillow
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "presentation" / "WasteWise_Presentation.pptx"
TMP = Path(tempfile.mkdtemp(prefix="ww-deck-"))

# ---------------------------------------------------------------- palette & type
DARK = RGBColor(0x14, 0x53, 0x2D)      # deep green (titles)
GREEN = RGBColor(0x16, 0xA3, 0x4A)     # brand green
MINT = RGBColor(0xDC, 0xFC, 0xE7)      # light green fill
PAPER = RGBColor(0xF7, 0xFB, 0xF8)     # slide background
INK = RGBColor(0x1F, 0x29, 0x37)       # body text
MUTED = RGBColor(0x6B, 0x72, 0x80)     # captions
LINE = RGBColor(0xD1, 0xD5, 0xDB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xD9, 0x77, 0x06)
BLUE = RGBColor(0x25, 0x63, 0xEB)
RED = RGBColor(0xDC, 0x26, 0x26)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
TOTAL_SLIDES = 17  # updated by assertion at the end


# ---------------------------------------------------------------- helpers
def _font(run, size, bold=False, color=INK, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def text(slide, x, y, w, h, content, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.05):
    """content: str or list of str / (str, dict) for per-paragraph overrides."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, p in enumerate(paras):
        opts = {}
        if isinstance(p, tuple):
            p, opts = p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = opts.get("align", align)
        para.line_spacing = spacing
        if opts.get("space_before"):
            para.space_before = Pt(opts["space_before"])
        r = para.add_run()
        r.text = p
        _font(r, opts.get("size", size), opts.get("bold", bold), opts.get("color", color), opts.get("italic", italic))
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=6, bullet_color=GREEN):
    """Real PowerPoint bullets. items: str or (str, level)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, it in enumerate(items):
        level = 0
        if isinstance(it, tuple):
            it, level = it
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.space_before = Pt(gap if i else 0)
        para.line_spacing = 1.05
        pPr = para._p.get_or_add_pPr()
        indent = 0.28 + 0.3 * level
        pPr.set("marL", str(Emu(Inches(indent))))
        pPr.set("indent", str(-Emu(Inches(0.24))))
        buClr = pPr.makeelement(qn("a:buClr"), {})
        clr = buClr.makeelement(qn("a:srgbClr"), {"val": str(bullet_color if level == 0 else MUTED)})
        buClr.append(clr)
        pPr.append(buClr)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"}))
        r = para.add_run()
        r.text = it
        _font(r, size - 2 * level, False, color if level == 0 else MUTED)
    return tb


def rect(slide, x, y, w, h, fill=WHITE, line=None, radius=True, shadow=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    if not shadow:
        sp = shp._element.spPr
        sp.append(sp.makeelement(qn("a:effectLst"), {}))
    shp.text_frame.text = ""
    return shp


def card(slide, x, y, w, h, title, body, accent=GREEN, title_size=17, body_size=13.5, fill=WHITE):
    rect(slide, x, y, w, h, fill=fill, line=LINE)
    bar = rect(slide, x, y + 0.18, 0.07, 0.42, fill=accent, radius=False)
    text(slide, x + 0.22, y + 0.12, w - 0.35, 0.5, title, size=title_size, bold=True, color=DARK)
    if body:
        text(slide, x + 0.22, y + 0.62, w - 0.35, h - 0.72, body, size=body_size, color=INK)
    return bar


def kpi(slide, x, y, w, h, value, label, color=GREEN, value_size=30, label_size=12.5):
    rect(slide, x, y, w, h, fill=WHITE, line=LINE)
    text(slide, x, y + 0.06, w, h * 0.56, value, size=value_size, bold=True, color=color, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.1, y + h * 0.6, w - 0.2, h * 0.38, label, size=label_size, color=MUTED, align=PP_ALIGN.CENTER)


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def picture(slide, path, x, y, w, h, border=True, align="center", valign="middle"):
    """Fit an image inside the box, keeping aspect ratio."""
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2 if valign == "middle" else y
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    if border:
        pic.line.color.rgb = LINE
        pic.line.width = Pt(0.75)
    return pic, (px, py, pw, ph)


def crop(src, box, name, max_w=1600):
    im = Image.open(ROOT / src).convert("RGB").crop(box)
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    out = TMP / name
    im.save(out, quality=90)
    return out


def caption(slide, x, y, w, s, align=PP_ALIGN.CENTER):
    text(slide, x, y, w, 0.35, s, size=11.5, color=MUTED, align=align, italic=True)


def new_slide(title, kicker=None, notes=""):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = PAPER
    rect(s, 0.6, 0.55, 0.09, 0.62, fill=GREEN, radius=False)
    if kicker:
        text(s, 0.82, 0.38, 10, 0.32, kicker.upper(), size=11.5, bold=True, color=GREEN)
    text(s, 0.82, 0.62, 11.6, 0.7, title, size=30, bold=True, color=DARK)
    n = len(prs.slides)
    text(s, 0.6, 7.03, 8, 0.3, "WasteWise  ·  Samsung Innovation Campus capstone", size=10, color=MUTED)
    text(s, 11.9, 7.03, 0.85, 0.3, f"{n} / {TOTAL_SLIDES}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def style_chart(chart, legend=True, size=12):
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)


# ---------------------------------------------------------------- data from the repo
e2e = json.loads((ROOT / "e2e/results/latest/results.json").read_text())
assert e2e["passed"] == e2e["total"] == 18, "deck states 18/18 production E2E steps"
multi = next(s for s in e2e["steps"] if s["name"].startswith("multi-object"))["detail"]

overlay = ROOT / "e2e/results/latest/objects-overlay.png"
shot_result = crop("e2e/results/latest/09-multi-object-bottle-paper-and-can-each-detected-and-labelled.png",
                   (0, 0, 1280, 760), "result.jpg")
shot_gradcam = crop("e2e/results/latest/10-grad-cam-heatmap-rendered.png", (40, 132, 560, 760), "gradcam.jpg")
shot_history = crop("e2e/results/latest/12-scan-appears-in-history-ui-api-.png", (0, 0, 1280, 600), "history.jpg")
shot_analytics = crop("e2e/results/latest/13-analytics-reflect-the-scan.png", (0, 0, 1280, 690), "analytics.jpg")
cm = crop("ml/reports/exp04_mobilenet_v3_large_v11/confusion_matrix.png", (905, 36, 1800, 744), "cm.jpg")
selective = ROOT / "ml/reports/exp04_mobilenet_v3_large_v11/selective_curve.png"
det_desk = ROOT / "ml/reports/detector_eval/desk_ewaste.jpg"
det_user = ROOT / "ml/reports/detector_eval/bottle_can_paper.jpg"

# ================================================================= 1. Title
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = DARK
rect(s, 0, 0, 0.28, SH, fill=GREEN, radius=False)
text(s, 0.9, 1.05, 7, 0.4, "SAMSUNG INNOVATION CAMPUS  ·  AI CAPSTONE PROJECT", size=13, bold=True,
     color=RGBColor(0x86, 0xEF, 0xAC))
text(s, 0.9, 1.6, 7, 1.2, "WasteWise", size=60, bold=True, color=WHITE)
text(s, 0.9, 2.75, 6.6, 1.3, "AI that recognises household waste in a photo and tells you exactly how to "
     "dispose of it, the Indian way", size=22, color=RGBColor(0xD1, 0xFA, 0xE5), spacing=1.1)
text(s, 0.9, 4.55, 6.5, 1.0, ["Madhur Chaudhary", ("December 2026", {"size": 15, "color": RGBColor(0xA7, 0xF3, 0xD0)})],
     size=19, bold=True, color=WHITE)
text(s, 0.9, 6.2, 7, 0.4, "wastewise-three-lilac.vercel.app   ·   github.com/Madhurchaudhary/Wastewise", size=13,
     color=RGBColor(0xA7, 0xF3, 0xD0))
rect(s, 7.85, 1.45, 4.85, 3.55, fill=WHITE, radius=True)
picture(s, overlay, 7.97, 1.57, 4.61, 3.31, border=False)
text(s, 7.85, 5.12, 4.85, 0.6, "Live result: one photo, three objects, three disposal answers", size=12.5,
     color=RGBColor(0xA7, 0xF3, 0xD0), align=PP_ALIGN.CENTER, italic=True)
s.notes_slide.notes_text_frame.text = (
    "Introduce WasteWise: upload or snap a photo of waste; the app finds each item, classifies it into one of "
    "7 categories, explains its decision and gives Indian disposal guidance in English and Hindi. "
    "The picture is a real screenshot from the production end-to-end test.")

# ================================================================= 2. Problem
s = new_slide("Why waste segregation needs help", "The problem", notes=(
    "Segregation at source is required by the Solid Waste Management Rules 2016, but most people are unsure "
    "which bin an item belongs in, especially for e-waste and hazardous items. Mixed waste is what ends up in "
    "landfills and makes recycling hard."))
card(s, 0.8, 1.75, 3.75, 2.25, "Rules exist", body_size=15, body=(
     "India's Solid Waste Management Rules 2016 require households to separate wet, dry and domestic-hazardous "
     "waste at source."))
card(s, 4.79, 1.75, 3.75, 2.25, "People are unsure", "Is a paper cup paper? Does a battery go in dry waste? "
     "Everyday items are confusing, so waste is still mostly mixed.", accent=AMBER, body_size=15)
card(s, 8.78, 1.75, 3.75, 2.25, "Special items get missed",
     "E-waste, aerosol cans and other hazardous items need special handling but often go into the normal bin.",
     accent=RED, body_size=15)
rect(s, 0.8, 4.35, 11.73, 2.25, fill=MINT)
text(s, 1.15, 4.6, 11.1, 0.5, "Our goal", size=18, bold=True, color=DARK)
text(s, 1.15, 5.1, 11.1, 1.4, "Point a phone at your waste and get, in seconds: what each item is, which bin it "
     "goes in, how to prepare it, and why it matters, in English or Hindi. If the AI is not sure, it says so "
     "instead of guessing.", size=18, color=INK, spacing=1.1)

# ================================================================= 3. Solution
s = new_slide("What WasteWise does", "Our solution", notes=(
    "Six capabilities. Highlight multi-object detection (new), honest uncertainty, and the bilingual guidance."))
feats = [
    ("Multi-object detection", "Finds every item in one photo (e.g. bottle, can, paper) and labels each one "
     "separately with its own score.", GREEN),
    ("7 waste categories", "Organic, paper & cardboard, plastic, metal, glass, e-waste and hazardous, plus "
     "27 specific item types.", BLUE),
    ("Honest confidence", "Calibrated scores. Low-confidence results are flagged and the user is asked for a "
     "better photo.", AMBER),
    ("Explainable AI", "A Grad-CAM heat-map shows which part of the photo drove the decision.", RGBColor(0x7C, 0x3A, 0xED)),
    ("Indian disposal guide", "Bin colour, step-by-step disposal, safety tips, common mistakes and why it "
     "matters, in English and Hindi.", GREEN),
    ("History & analytics", "Every scan is saved privately. Charts show your waste mix and scanning trend "
     "over time.", BLUE),
]
for i, (t, b, c) in enumerate(feats):
    col, row = i % 3, i // 3
    card(s, 0.8 + col * 3.99, 1.7 + row * 2.6, 3.75, 2.35, t, b, accent=c, body_size=15)

# ================================================================= 4. User flow
s = new_slide("From photo to disposal advice", "How it works", notes=(
    "Walk through the pipeline. The detector proposes boxes; each crop is re-checked by the classifier; results "
    "are fused; guidance is looked up from a curated Indian knowledge base; the scan is stored in Supabase."))
steps = [("1", "Snap or upload", "Camera or gallery,\nup to 4 MB"),
         ("2", "Find objects", "OWLv2 detector\nlocates each item"),
         ("3", "Classify", "MobileNetV3 labels\nphoto and each crop"),
         ("4", "Explain", "Grad-CAM heat-map\n+ calibrated score"),
         ("5", "Guide", "Bin, steps, safety,\nEN / HI"),
         ("6", "Save", "Private history\nand analytics")]
bw, gap, y0 = 1.78, 0.21, 2.0
for i, (n, t, b) in enumerate(steps):
    x = 0.8 + i * (bw + gap)
    rect(s, x, y0, bw, 2.35, fill=WHITE, line=LINE)
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + bw / 2 - 0.32), Inches(y0 + 0.22), Inches(0.64), Inches(0.64))
    circ.fill.solid()
    circ.fill.fore_color.rgb = GREEN
    circ.line.fill.background()
    tf = circ.text_frame
    tf.text = n
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    _font(tf.paragraphs[0].runs[0], 20, True, WHITE)
    text(s, x + 0.05, y0 + 0.98, bw - 0.1, 0.45, t, size=16, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    text(s, x + 0.05, y0 + 1.42, bw - 0.1, 0.85, b, size=12.5, color=MUTED, align=PP_ALIGN.CENTER)
    if i < len(steps) - 1:
        arrow(s, x + bw + 0.02, y0 + 1.17, x + bw + gap - 0.02, y0 + 1.17, color=GREEN)
rect(s, 0.8, 4.75, 11.73, 1.85, fill=MINT)
text(s, 1.15, 4.95, 11.1, 0.45, "Safety rule built in", size=17, bold=True, color=DARK)
bullets(s, 1.15, 5.4, 11.1, 1.2, [
    "A label is accepted only if calibrated confidence ≥ 0.65 and the top-2 gap ≥ 0.15; otherwise the app says "
    "it is unsure.",
    "Each detected object is double-checked: the detector's guess is fused with the classifier's opinion on the crop."],
    size=15)

# ================================================================= 5. Architecture
s = new_slide("System architecture", "Engineering", notes=(
    "Three tiers, all on free plans. The browser only talks to the Next.js app; /api/v1 is proxied server-side "
    "to FastAPI, so there are no CORS issues. Every database call uses the user's own JWT, so Postgres Row Level "
    "Security protects each user's data."))
cols = [
    (0.8, "Web app", "Next.js 15 · TypeScript\nTailwind · shadcn/ui", ["EN / HI, dark mode", "9 pages",
                                                                     "Proxies /api/v1 to API"], BLUE, "Vercel"),
    (4.79, "AI API", "FastAPI · Python 3.12\nONNX Runtime", ["Classifier 13.9 MB", "OWLv2 detector 98.4 MB",
                                                            "Rate limits, 4 MB cap"], GREEN, "Vercel (serverless)"),
    (8.78, "Data", "Supabase", ["Auth (email confirm)", "Postgres + Row Level Security",
                                "Private image storage"], AMBER, "Supabase cloud"),
]
for x, t, sub, items, c, host in cols:
    rect(s, x, 1.75, 3.75, 3.45, fill=WHITE, line=LINE)
    rect(s, x, 1.75, 3.75, 0.12, fill=c, radius=False)
    text(s, x + 0.25, 1.98, 3.3, 0.45, t, size=20, bold=True, color=DARK)
    text(s, x + 0.25, 2.45, 3.3, 0.7, sub, size=13, color=MUTED)
    bullets(s, x + 0.2, 3.25, 3.4, 1.6, items, size=14, gap=4, bullet_color=c)
    text(s, x + 0.25, 4.75, 3.3, 0.35, "Hosted on " + host, size=11.5, color=MUTED, italic=True)
arrow(s, 4.57, 3.45, 4.77, 3.45, color=INK, width=2.25)
arrow(s, 8.56, 3.45, 8.76, 3.45, color=INK, width=2.25)
rect(s, 0.8, 5.5, 11.73, 1.15, fill=MINT)
text(s, 1.1, 5.62, 11.2, 0.95, [
    ("Automation:", {"bold": True, "color": DARK}),
    "GitHub Actions run the production end-to-end test and export the detector. Linear, Notion and Google Sheets "
    "track tasks, docs and experiments."], size=14)

# ================================================================= 6. Dataset
s = new_slide("Dataset: 24,284 raw images → clean, leak-free splits", "Data", notes=(
    "Public datasets were remapped to an Indian 7-category, 27-item taxonomy. Exact and near duplicates were "
    "removed and the split is grouped so near-duplicates never cross train/test. Version 1.1 doubled the "
    "training set while keeping validation and test byte-identical."))
cd = CategoryChartData()
cd.categories = ["Train (v1.0)", "Train (v1.1)", "Validation", "Test", "OOD probes"]
cd.add_series("Images", (4804, 10174, 1037, 1044, 600))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.8), Inches(1.65), Inches(6.6), Inches(4.95), cd)
ch = gf.chart
style_chart(ch, legend=False)
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.number_format = "#,##0"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(13)
plot.data_labels.font.bold = True
ser = plot.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = GREEN
pt = ser.points[1]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = DARK
ch.value_axis.has_major_gridlines = True
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
ch.value_axis.tick_labels.font.size = Pt(11)
ch.value_axis.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(12)
bullets(s, 7.75, 1.75, 4.8, 4.9, [
    "7 categories, 27 item types mapped to Indian bins",
    "Exact and near-duplicates removed; grouped split so look-alikes never leak into the test set",
    "v1.1 more than doubled training data (+5,370); 259 near-duplicates of test images dropped",
    "Validation and test kept byte-identical (MD5-checked), so models are compared fairly",
    "600 non-waste images test whether the model knows when to say \"I'm not sure\"",
], size=15, gap=9)

# ================================================================= 7. Experiments
s = new_slide("Four models trained and compared", "Experiments", notes=(
    "All training ran on a 2-core CPU with about a 50-minute budget per model. The selection rule was fixed "
    "before looking at the test set: highest validation macro-F1, ties within 0.5 pp go to the faster model. "
    "Transfer learning beats training from scratch by a wide margin."))
cd = CategoryChartData()
cd.categories = ["Custom CNN\n(scratch)", "MobileNetV3-L", "EfficientNet-B0", "MobileNetV3-L\nv1.1 (deployed)"]
cd.add_series("Validation macro-F1", (0.495, 0.905, 0.908, 0.925))
cd.add_series("Test accuracy", (0.553, 0.923, 0.907, 0.926))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.8), Inches(1.6), Inches(7.6), Inches(5.1), cd)
ch = gf.chart
style_chart(ch)
plot = ch.plots[0]
plot.gap_width = 70
plot.overlap = -10
plot.has_data_labels = True
plot.data_labels.number_format = "0.000"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(11)
for ser, col in zip(plot.series, (GREEN, RGBColor(0x86, 0xEF, 0xAC))):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
ch.value_axis.maximum_scale = 1.0
ch.value_axis.minimum_scale = 0.0
ch.value_axis.has_major_gridlines = True
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE7, 0xEB)
ch.value_axis.tick_labels.font.size = Pt(11)
ch.value_axis.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(11.5)
card(s, 8.75, 1.7, 3.78, 2.3, "Selection rule",
     "Fixed before seeing the test set: best validation macro-F1; within 0.5 pp, pick the faster model on CPU.",
     body_size=13.5)
card(s, 8.75, 4.25, 3.78, 2.4, "Winner: MobileNetV3-Large",
     "Fine-tuned on dataset v1.1. Val macro-F1 0.925 (vs 0.905). 3.5 M parameters; 4.7 ms per image in ONNX "
     "Runtime on CPU.", body_size=13.5, accent=DARK)

# ================================================================= 8. Results
s = new_slide("Deployed classifier: results on 1,044 unseen test images", "Results", notes=(
    "Evaluated once on the held-out test set. Accuracy 92.6%, macro-F1 0.922. With the confidence gate, the model "
    "answers 94.4% of photos and is right 95.6% of the time on those. The confusion matrix shows the main "
    "confusions are plastic vs glass and metal vs plastic."))
k = [("92.6%", "Test accuracy"), ("0.922", "Macro-F1 (7 classes)"), ("0.994", "ROC-AUC"),
     ("95.6%", "Right when it answers (94.4% answered)"), ("4.7 ms", "Per image on CPU · 13.9 MB model")]
for i, (v, l) in enumerate(k):
    kpi(s, 0.8, 1.6 + i * 1.04, 3.3, 0.92, v, l, color=GREEN if i != 3 else DARK, value_size=26, label_size=11.5)
rect(s, 4.4, 1.6, 8.13, 5.08, fill=WHITE, line=LINE)
picture(s, cm, 4.55, 1.7, 7.83, 4.55, border=False)
caption(s, 4.4, 6.27, 8.13, "Row-normalised confusion matrix (recall per class), MobileNetV3-Large v1.1, test set")

# ================================================================= 9. Trust
s = new_slide("Knowing when not to answer", "Trustworthy AI", notes=(
    "Temperature scaling (T = 0.661) makes the scores honest: expected calibration error fell from 0.085 to "
    "0.020. The threshold of 0.65 balances answering most photos with refusing doubtful ones. We report the "
    "weakness openly: only 37.8% of non-waste images are rejected."))
rect(s, 0.8, 1.6, 6.3, 5.08, fill=WHITE, line=LINE)
picture(s, selective, 0.95, 1.72, 6.0, 4.5, border=False)
caption(s, 0.8, 6.27, 6.3, "Coverage vs accuracy as the confidence threshold rises (validation set)")
card(s, 7.4, 1.6, 5.13, 1.55, "Calibrated scores",
     "Temperature scaling (T = 0.661): calibration error 0.085 → 0.020.", body_size=14)
card(s, 7.4, 3.35, 5.13, 1.55, "Confidence gate",
     "Confidence ≥ 0.65 and margin ≥ 0.15, or the app asks for a better photo.", body_size=14, accent=DARK)
card(s, 7.4, 5.1, 5.13, 1.58, "Stated honestly",
     "Only 37.8% of non-waste photos are rejected, so a dedicated \"not waste\" detector is future work.",
     body_size=14, accent=AMBER)

# ================================================================= 10. Multi-object
s = new_slide("Multi-object detection: every item gets its own answer", "New feature", notes=(
    "OWLv2 is an open-vocabulary detector: we search each photo with 72 text queries (58 waste, 14 negatives). "
    "It is exported to ONNX and int8-quantised to fit Vercel's size limit. Each box is re-classified by our "
    "MobileNetV3 and the two opinions are fused. In production the user's photo returned exactly the three "
    "correct objects."))
picture(s, det_user, 0.8, 1.6, 4.0, 2.75)
picture(s, det_desk, 0.8, 4.48, 4.0, 2.2)
rect(s, 5.1, 1.6, 3.6, 5.08, fill=WHITE, line=LINE)
text(s, 5.35, 1.75, 3.2, 0.45, "In production", size=17, bold=True, color=DARK)
prod_rows = [("Plastic bottle", "Plastic", "63%", BLUE), ("Coca-Cola can", "Metal", "95%", MUTED),
             ("Crumpled paper", "Paper", "66%", AMBER)]
for i, (obj, cat, sc, c) in enumerate(prod_rows):
    yy = 2.3 + i * 0.82
    rect(s, 5.35, yy, 3.1, 0.68, fill=PAPER, line=LINE)
    rect(s, 5.35, yy, 0.08, 0.68, fill=c, radius=False)
    text(s, 5.55, yy + 0.05, 2.0, 0.3, obj, size=13, bold=True, color=INK)
    text(s, 5.55, yy + 0.34, 2.0, 0.3, cat, size=12, color=MUTED)
    text(s, 7.45, yy + 0.12, 0.9, 0.45, sc, size=18, bold=True, color=DARK, align=PP_ALIGN.RIGHT)
text(s, 5.35, 4.85, 3.2, 1.7, [f"{multi['cards']} cards, {multi['boxes']} boxes, saved to history",
                               ("Production E2E run, 4 Dec 2026", {"size": 11.5, "color": MUTED, "italic": True})],
     size=13.5)
bullets(s, 9.0, 1.7, 3.6, 4.95, [
    "Open-vocabulary OWLv2 detector, 72 text queries (58 waste, 14 negatives)",
    "ONNX int8 export: 98.4 MB, under the 100 MB limit",
    "Each box re-checked by our classifier, then fused",
    "Test photos: 16 / 17 objects found, 15 labelled right, 2 false alarms",
    "Overlapping parts merged, so one banana stays one box",
], size=14, gap=8)

# ================================================================= 11. Explain & guide
s = new_slide("Explainable results with Indian disposal guidance", "User experience", notes=(
    "The result page shows the heat-map (warmer = more important for the decision) and a guidance card per "
    "object: bin colour, how to dispose, recycling, safety, common mistakes and why it matters. Everything is "
    "available in Hindi as well."))
picture(s, shot_gradcam, 0.8, 1.6, 4.4, 5.08)
picture(s, shot_result, 5.45, 1.6, 7.08, 4.25)
caption(s, 0.8, 6.7, 4.4, "Grad-CAM: warmer = more influence")
bullets(s, 5.5, 6.0, 7.0, 0.8, [
    "Each object gets a card: bin colour (e.g. blue bin, dry waste), steps, safety and why it matters, in EN / HI"],
    size=13.5)

# ================================================================= 12. History & analytics
s = new_slide("History and personal analytics", "User experience", notes=(
    "History supports filters by category, confidence and date, with thumbnails and an object count. Analytics "
    "shows total scans, average confidence, most common category and a daily trend."))
_, (_, hy, _, hh) = picture(s, shot_history, 0.8, 1.6, 5.75, 3.4, valign="top")
_, (_, ay, _, ah) = picture(s, shot_analytics, 6.78, 1.6, 5.75, 3.4, valign="top")
caption(s, 0.8, hy + hh + 0.08, 5.75, "History: filter by category, confidence and date")
caption(s, 6.78, ay + ah + 0.08, 5.75, "Analytics: category mix and scans per day")
rect(s, 0.8, 5.35, 11.73, 1.33, fill=MINT)
bullets(s, 1.1, 5.5, 5.5, 1.1, ["Thumbnails, object count and confidence per scan", "Open any scan again or delete it "
                                "(image removed too)"], size=14, gap=5)
bullets(s, 6.95, 5.5, 5.4, 1.1, ["Totals, average confidence and most common category",
                                 "Private by design: each user sees only their own data"], size=14, gap=5)

# ================================================================= 13. Testing
s = new_slide("Tested end-to-end on the live site", "Quality", notes=(
    "Beyond 60 backend unit and API tests, a Playwright test runs against production: it signs up with a real "
    "inbox, confirms the email, uploads a photo and checks every feature through to deleting the account. "
    "The latest run passed all 18 steps."))
kpi(s, 0.8, 1.6, 2.6, 1.3, "18 / 18", "Production E2E steps\npassed (4 Dec 2026)")
kpi(s, 0.8, 3.05, 2.6, 1.3, "60", "Backend tests passing\n(pytest)")
kpi(s, 0.8, 4.5, 2.6, 1.3, "100%", "Real model, no mocked\npredictions")
groups = [
    ("Account", ["Sign up with a real inbox", "Login blocked until email confirmed", "Confirm link → dashboard",
                 "Log out and back in"]),
    ("AI features", ["Upload → prediction saved", "Guidance incl. \"Why it matters\"",
                     "3 objects detected and labelled", "Grad-CAM heat-map"]),
    ("Data & privacy", ["Private image via signed URL", "History and analytics update", "Hindi UI and guidance",
                        "Delete scan, image revoked", "Delete account, login refused"]),
]
for i, (g, items) in enumerate(groups):
    x = 3.7 + i * 2.98
    rect(s, x, 1.6, 2.83, 4.2, fill=WHITE, line=LINE)
    text(s, x + 0.2, 1.72, 2.5, 0.4, g, size=16, bold=True, color=DARK)
    bullets(s, x + 0.12, 2.18, 2.62, 3.55, items, size=13, gap=6)
rect(s, 0.8, 6.0, 11.73, 0.7, fill=MINT)
text(s, 1.05, 6.08, 11.3, 0.55, "Security: Row Level Security on every table, per-user rate limits, 4 MB upload "
     "cap, private storage and full account deletion.", size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================= 14. Deployment
s = new_slide("Deployment and project management", "Delivery", notes=(
    "Everything runs on free tiers. Deployments are pinned to exact Git commits and the API verifies the SHA-256 "
    "of its bundle before starting. Project work was tracked in Linear milestones M1 to M8, experiments in Google "
    "Sheets and documentation in Notion and Google Drive."))
items = [
    ("Vercel", "Web app and FastAPI, region Mumbai (bom1). Deploys pinned to a Git commit; bundle checked by SHA-256."),
    ("Supabase", "Auth with email confirmation, Postgres with RLS, private bucket and versioned SQL migrations."),
    ("GitHub Actions", "Production E2E on every test change; detector export workflow builds the ONNX model."),
    ("Linear · Notion · Sheets", "Milestones M1–M8, knowledge base, and an experiment tracker with every metric."),
]
for i, (t, b) in enumerate(items):
    col, row = i % 2, i // 2
    card(s, 0.8 + col * 5.98, 1.65 + row * 2.05, 5.75, 1.85, t, b, accent=[GREEN, AMBER, BLUE, DARK][i],
         body_size=14)
rect(s, 0.8, 5.85, 11.73, 0.85, fill=MINT)
text(s, 1.05, 5.92, 11.3, 0.7, "Live:  wastewise-three-lilac.vercel.app     API:  wastewise-api-three.vercel.app"
     "/api/v1/health", size=15, bold=True, color=DARK, anchor=MSO_ANCHOR.MIDDLE)

# ================================================================= 15. Limitations
s = new_slide("Limitations (stated honestly)", "Reflection", notes=(
    "Be upfront: these are known gaps with measured numbers, and each one maps to a future-work item."))
lims = [
    ("Non-waste photos", "Only 37.8% of non-waste images are rejected; some get a waste label anyway.", AMBER),
    ("Detection speed", "Finding objects takes about 9–10 s on Vercel's free tier (about 2.5 s on 2 cores).", AMBER),
    ("Detector mistakes", "Missed an AA battery; read a glass bottle as plastic; false metal boxes in a kitchen.",
     RED),
    ("Narrow hazardous class", "Hazardous covers aerosol cans only; other items are covered in the Waste Guide text.",
     RED),
    ("Dataset bias", "Mostly clean web/studio photos; wet, dirty Indian street scenes are under-represented.", MUTED),
    ("Email limit", "Supabase's built-in mailer sends 2 emails/hour; custom SMTP needed for a public launch.", MUTED),
]
for i, (t, b, c) in enumerate(lims):
    col, row = i % 2, i // 2
    card(s, 0.8 + col * 5.98, 1.6 + row * 1.72, 5.75, 1.55, t, b, accent=c, body_size=14)

# ================================================================= 16. Future work
s = new_slide("What's next", "Future work", notes=(
    "Prioritised roadmap. Per-object feedback creates training data for the weak spots; scrap value and the "
    "drop-off map give users a reason to come back; WhatsApp would reach far more people in India."))
fut = [
    ("Fix objects in one tap", "Per-object \"wrong? pick the right type\" feedback to retrain the weak spots."),
    ("Scrap value estimate", "\"Bottle + can + paper ≈ ₹4 at your kabadiwala\" to motivate sorting."),
    ("Nearby drop-off map", "Recycling, e-waste and scrap points from OpenStreetMap, starting with Gorakhpur."),
    ("WhatsApp bot", "Send a photo, get the bin and steps back, with no app to install."),
    ("Faster, offline app", "Smaller detector (~1–2 s) and an installable app with offline queueing."),
    ("More languages and voice", "Bhojpuri, Bengali, Marathi, and guidance read aloud."),
]
for i, (t, b) in enumerate(fut):
    col, row = i % 3, i // 3
    card(s, 0.8 + col * 3.99, 1.7 + row * 2.5, 3.75, 2.25, t, b, accent=[GREEN, AMBER, BLUE][col], body_size=15)

# ================================================================= 17. Thank you
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = DARK
rect(s, 0, 0, 0.28, SH, fill=GREEN, radius=False)
text(s, 0.9, 1.55, 11.5, 1.1, "Thank you", size=58, bold=True, color=WHITE)
text(s, 0.9, 2.7, 11.5, 0.6, "Questions are welcome. Try it live:", size=22, color=RGBColor(0xD1, 0xFA, 0xE5))
links = [("Web app", "https://wastewise-three-lilac.vercel.app"),
         ("API health", "https://wastewise-api-three.vercel.app/api/v1/health"),
         ("Source code", "https://github.com/Madhurchaudhary/Wastewise")]
for i, (label, url) in enumerate(links):
    yy = 3.65 + i * 0.75
    text(s, 0.9, yy, 2.2, 0.5, label, size=17, bold=True, color=RGBColor(0x86, 0xEF, 0xAC))
    tb = text(s, 3.1, yy, 9.2, 0.5, url, size=17, color=WHITE)
    tb.text_frame.paragraphs[0].runs[0].hyperlink.address = url
text(s, 0.9, 6.3, 11.5, 0.5, "Madhur Chaudhary  ·  Samsung Innovation Campus AI capstone  ·  December 2026",
     size=13, color=RGBColor(0xA7, 0xF3, 0xD0))
s.notes_slide.notes_text_frame.text = "Thank the audience and offer a live demo on a phone."

assert len(prs.slides) == TOTAL_SLIDES, len(prs.slides)
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB, {len(prs.slides)} slides)")
