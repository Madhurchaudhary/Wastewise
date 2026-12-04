"""Build the SIC capstone project report (Word .docx) for WasteWise.

Every figure in the report is copied from files in the repository (ml/reports, e2e/results, backend tests).

Usage (from the repository root):
    python docs/report/build_report.py [--team "Name One, Name Two"] [--out docs/report/Report_WasteWise.docx]
"""
from __future__ import annotations

import argparse
import io
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/report/figures"
SHOTS = ROOT / "e2e/results/latest"
REP = ROOT / "ml/reports"

DARK = RGBColor(0x14, 0x53, 0x2D)
GREEN = RGBColor(0x16, 0xA3, 0x4A)
GREY = RGBColor(0x4B, 0x55, 0x63)
HEADER_FILL = "DCFCE7"

WEB = "https://wastewise-three-lilac.vercel.app"
API = "https://wastewise-api-three.vercel.app/api/v1/health"
GIT = "https://github.com/Madhurchaudhary/Wastewise"

fig_no = 0
tab_no = 0


# ----------------------------------------------------------------------------- helpers
def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_field(run, instr):
    for kind, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        elif kind == "text":
            el = OxmlElement("w:t")
            el.text = text
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        run._r.append(el)


def para(doc, text="", *, bold=False, italic=False, size=None, color=None, align=None, space_after=6,
         style=None, keep=False):
    p = doc.add_paragraph(style=style)
    if text:
        add_runs(p, text, bold=bold, italic=italic, size=size, color=color)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def add_runs(p, text, bold=False, italic=False, size=None, color=None):
    """Very small markup: **bold** segments."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return p


def bullets(doc, items, style="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style)
        add_runs(p, it)
        p.paragraph_format.space_after = Pt(3)


def numbered(doc, items):
    """Numbered list that always restarts at 1 (manual numbers, hanging indent)."""
    for n, it in enumerate(items, 1):
        p = doc.add_paragraph()
        add_runs(p, f"{n}.\t{it}")
        pf = p.paragraph_format
        pf.left_indent = Cm(0.9)
        pf.first_line_indent = Cm(-0.6)
        pf.tab_stops.add_tab_stop(Cm(0.9))
        pf.space_after = Pt(3)


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    return p


def h2(doc, text):
    return doc.add_heading(text, level=2)


def table(doc, header, rows, widths=None, caption=None, font=9.5, bold_rows=()):
    global tab_no
    if caption:
        tab_no += 1
        c = para(doc, f"Table {tab_no}: {caption}", bold=True, size=9.5, color=DARK, space_after=3, keep=True)
        c.paragraph_format.space_before = Pt(6)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(font)
        r.font.color.rgb = DARK
        shade(cell, HEADER_FILL)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(font)
            r.bold = ri in bold_rows
    # repeat header row on new pages
    tr_pr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    tr_pr.append(th)
    if widths:
        t.autofit = False
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(Cm(widths[i]).twips)))
        tbl_pr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tbl_pr.append(layout)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
    para(doc, "", space_after=4)
    return t


def figure(doc, path, caption, width_cm=16.0, crop=None, max_px=1600):
    """Insert an image (optionally cropped/downscaled to keep the file small) with a numbered caption."""
    global fig_no
    fig_no += 1
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    if im.width > max_px:
        im = im.resize((max_px, round(im.height * max_px / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    buf.seek(0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(buf, width=Cm(width_cm))
    c = para(doc, f"Figure {fig_no}: {caption}", italic=True, size=9.5, color=GREY,
             align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
    return c


def gradcam_pair():
    """Put the sample input photo and its heat-map side by side (same height)."""
    a = Image.open(ROOT / "ml/reports/samples/user_photo_input.jpg").convert("RGB")
    b = Image.open(ROOT / "ml/reports/samples/user_photo_gradcam.jpg").convert("RGB")
    h = 448
    a = a.resize((round(a.width * h / a.height), h), Image.LANCZOS)
    b = b.resize((round(b.width * h / b.height), h), Image.LANCZOS)
    out = Image.new("RGB", (a.width + b.width + 24, h), "white")
    out.paste(a, (0, 0))
    out.paste(b, (a.width + 24, 0))
    path = Path(tempfile.gettempdir()) / "ww_gradcam_pair.jpg"
    out.save(path, quality=92)
    return path


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- document setup
def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.0)

    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.font.size = Pt(11)
    st.paragraph_format.line_spacing = 1.15
    st.paragraph_format.space_after = Pt(6)

    for name, size, color, before in (("Heading 1", 17, DARK, 14), ("Heading 2", 13, GREEN, 10),
                                      ("Heading 3", 11.5, DARK, 8)):
        hs = doc.styles[name]
        hs.font.name = "Calibri"
        hs.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        hs.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        hs.font.size = Pt(size)
        hs.font.bold = True
        hs.font.color.rgb = color
        hs.paragraph_format.space_before = Pt(before)
        hs.paragraph_format.space_after = Pt(5)
        hs.paragraph_format.keep_with_next = True


def footer(section, title):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{title}  ·  Page ")
    r.font.size = Pt(9)
    r.font.color.rgb = GREY
    r2 = p.add_run()
    r2.font.size = Pt(9)
    r2.font.color.rgb = GREY
    add_field(r2, "PAGE")


# ----------------------------------------------------------------------------- content
def title_page(doc, team):
    for _ in range(3):
        para(doc, "")
    para(doc, "SAMSUNG INNOVATION CAMPUS", bold=True, size=14, color=GREEN, align=WD_ALIGN_PARAGRAPH.CENTER,
         space_after=2)
    para(doc, "Artificial Intelligence Course · Capstone Project Report", size=12, color=GREY,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=40)
    para(doc, "WasteWise", bold=True, size=44, color=DARK, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    para(doc, "AI-powered household waste classification with Indian disposal guidance in English and Hindi",
         size=15, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=40)

    hero = SHOTS / "objects-overlay.png"
    if hero.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        buf = io.BytesIO()
        Image.open(hero).convert("RGB").save(buf, "JPEG", quality=90)
        buf.seek(0)
        p.add_run().add_picture(buf, width=Cm(9.5))
        para(doc, "One photo, three objects, three disposal answers (live production result)", italic=True,
             size=9.5, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)

    label = "Submitted by" if len(team) == 1 else "Submitted by (team members)"
    para(doc, label, bold=True, size=12, color=DARK, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    for name in team:
        para(doc, name, size=13, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    para(doc, "", space_after=14)
    para(doc, "December 2026", size=12, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)
    p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    add_runs(p, f"Live app: {WEB}", size=10, color=GREY)
    p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    add_runs(p, f"Source code: {GIT}", size=10, color=GREY)


def contents(doc):
    h1(doc, "Contents")
    entries = [
        "Abstract",
        "1. Introduction",
        "2. Background and related work",
        "3. Requirements and technology stack",
        "4. System design",
        "5. Dataset",
        "6. Model development",
        "7. Multi-object detection",
        "8. Explainability and disposal guidance",
        "9. Implementation of the application",
        "10. Results",
        "11. Testing",
        "12. Deployment",
        "13. Limitations",
        "14. Future work",
        "15. Conclusion",
        "References",
        "Appendix A: Project links",
        "Appendix B: How to run and reproduce",
    ]
    for e in entries:
        p = para(doc, e, space_after=2, size=11.5)
        if not e[0].isdigit():
            p.runs[0].bold = True
    page_break(doc)


def body(doc):
    # ------------------------------------------------------------------ Abstract
    h1(doc, "Abstract")
    para(doc, (
        "Most household waste in India is still thrown away mixed, even though the Solid Waste Management Rules "
        "2016 require people to separate wet, dry and domestic-hazardous waste at source. A common reason is "
        "simple uncertainty: people do not know which bin an item belongs in, or that e-waste and aerosol cans "
        "need special handling. WasteWise is a web application that answers this question from a photo."))
    para(doc, (
        "The user photographs one or several waste items. A MobileNetV3-Large convolutional neural network, "
        "fine-tuned on 10,174 training images and served with ONNX Runtime, classifies the photo into one of "
        "seven categories: organic, paper & cardboard, plastic, metal, glass, e-waste and hazardous. An "
        "open-vocabulary OWLv2 detector finds each separate object in the photo, so a bottle, a paper ball and a "
        "can come back as three objects with three bin answers. The app shows a Grad-CAM heat-map of the pixels "
        "that drove the decision and gives Indian disposal guidance (bin colour, steps, safety, common mistakes, "
        "relevant rules) in English and Hindi. Scans are saved to a private per-user history with analytics."))
    para(doc, (
        "On a held-out test set of 1,044 images the deployed model reaches **92.6% accuracy, 0.922 macro-F1 and "
        "0.994 ROC-AUC**. Its confidence is calibrated with temperature scaling (expected calibration error "
        "0.085 → 0.020), and uncertain photos are rejected instead of being force-labelled: the model answers "
        "94.4% of test photos and is right on 95.6% of those. Inference takes about 5 ms per image on a CPU. The "
        "system is deployed on Vercel with Supabase for authentication, database and storage, and an automated "
        "18-step end-to-end test against production passes 18/18."))

    # ------------------------------------------------------------------ 1
    h1(doc, "1. Introduction")
    h2(doc, "1.1 Background")
    para(doc, (
        "Segregation at source is the foundation of every recycling system. When dry waste such as paper, "
        "plastic, metal and glass is kept clean and separate, it can be sold to a kabadiwala or recycler; when it "
        "is mixed with food waste it usually ends up in a landfill or is burned. India's Solid Waste Management "
        "Rules 2016 make household segregation into wet, dry and domestic-hazardous streams mandatory, and the "
        "E-Waste (Management) Rules 2022 set out separate channels for electronic waste. In practice, however, "
        "segregation is weak, largely because everyday items are confusing: Is a paper cup paper? Does a battery "
        "go in dry waste? Is a broken bulb glass?"))
    h2(doc, "1.2 Problem statement")
    para(doc, (
        "Build a system that tells an ordinary person, from a phone photo, which category a waste item belongs "
        "to and exactly how to dispose of it under Indian rules, while being honest when it is unsure."))
    h2(doc, "1.3 Objectives")
    numbered(doc, [
        "Classify a waste photo into 7 categories (organic, paper & cardboard, plastic, metal, glass, e-waste, "
        "hazardous) with a calibrated confidence score.",
        "Reject uncertain or out-of-scope photos instead of forcing a label.",
        "Detect and label several waste objects in one photo.",
        "Explain each decision with a Grad-CAM heat-map.",
        "Give practical Indian disposal guidance in English and Hindi.",
        "Save each scan to a private history with personal analytics.",
        "Deploy the system publicly, with real authentication, and test it end to end in production.",
    ])
    h2(doc, "1.4 Scope")
    para(doc, (
        "WasteWise is an educational project. It covers household waste photographed by a user; it does not "
        "control sorting machinery or municipal collection. Some training datasets are licensed for "
        "non-commercial or academic use only, so the trained model inherits that restriction."))

    # ------------------------------------------------------------------ 2
    h1(doc, "2. Background and related work")
    bullets(doc, [
        "**Waste image datasets.** TrashNet (Thung & Yang, 2016) popularised photo-based waste classification "
        "with six classes. Later public datasets added household items, batteries, biological waste and "
        "electronic devices. These datasets mostly show single objects on clean backgrounds.",
        "**Transfer learning.** Networks pre-trained on ImageNet and fine-tuned on a small target dataset "
        "usually beat networks trained from scratch. MobileNetV3 (Howard et al., 2019) is designed for fast "
        "inference on mobile CPUs; EfficientNet (Tan & Le, 2019) scales depth, width and resolution together for "
        "high accuracy per parameter.",
        "**Calibration.** Modern neural networks are often over-confident. Temperature scaling (Guo et al., 2017) "
        "is a one-parameter fix fitted on validation data that makes confidence scores match observed accuracy.",
        "**Selective prediction.** A classifier may abstain when its confidence is low, trading coverage "
        "(fraction of inputs answered) for accuracy on the inputs it does answer.",
        "**Explainability.** Grad-CAM (Selvaraju et al., 2017) highlights the image regions that most increase "
        "the score of the predicted class, using gradients flowing into the last convolutional layer.",
        "**Open-vocabulary detection.** OWL-ViT and OWLv2 (Minderer et al., 2022, 2023) detect objects described "
        "by free-text queries, so a detector can be pointed at waste categories without training on boxes.",
        "**Existing apps** mostly offer static search lists of items. WasteWise combines recognition, "
        "confidence-aware rejection, explanation and India-specific bilingual guidance in one flow.",
    ])

    # ------------------------------------------------------------------ 3
    h1(doc, "3. Requirements and technology stack")
    h2(doc, "3.1 Functional requirements")
    bullets(doc, [
        "Sign up with email confirmation, log in, log out, reset password and delete the account.",
        "Upload a photo or take one with the camera (JPG, PNG or WebP, up to 4 MB).",
        "Show the category, confidence, top alternatives, detected objects, Grad-CAM heat-map and disposal "
        "guidance; ask for a clearer photo when the model is unsure.",
        "Keep a private history with filters, a detail view, feedback (\"was this right?\") and delete.",
        "Show analytics: total scans, average confidence, category distribution and scans per day.",
        "A waste guide that covers all categories and items, including hazardous items the model cannot see.",
        "Full English and Hindi interface.",
    ])
    h2(doc, "3.2 Non-functional requirements")
    bullets(doc, [
        "**Privacy:** each user can read only their own data (Postgres Row Level Security and per-user storage "
        "folders); images are served only through short-lived signed URLs.",
        "**Honesty:** no mocked predictions; if the model is not loaded the API returns HTTP 503.",
        "**Performance:** classification in milliseconds on a CPU; no GPU needed in production.",
        "**Abuse protection:** 10 predictions per minute and 300 per day per user; 4 MB upload limit.",
        "**Usability:** responsive layout for phones, dark theme and reduced-motion support.",
    ])
    h2(doc, "3.3 Technology stack")
    table(doc, ["Layer", "Technology", "Purpose"], [
        ["Machine learning", "Python, PyTorch 2, torchvision, scikit-learn, ONNX", "Data preparation, training, "
         "evaluation, export"],
        ["Inference", "ONNX Runtime, NumPy, Pillow", "Classifier, detector and Grad-CAM without PyTorch"],
        ["Backend API", "FastAPI, Pydantic v2, httpx, PyJWT", "REST API, validation, auth, rate limits"],
        ["Database & auth", "Supabase: Auth, Postgres with RLS, private Storage", "Users, scans, images, "
         "feedback, metrics"],
        ["Frontend", "Next.js 15, React 19, TypeScript, Tailwind CSS v4, Recharts", "Web application (9 pages, "
         "English/Hindi)"],
        ["Hosting", "Vercel (web and API)", "Public deployment"],
        ["Testing", "pytest, Vitest, Playwright, GitHub Actions", "Unit, API and production end-to-end tests"],
    ], widths=[3.3, 6.6, 6.5], caption="Technology stack")

    # ------------------------------------------------------------------ 4
    h1(doc, "4. System design")
    h2(doc, "4.1 Architecture")
    para(doc, (
        "The browser talks only to the Next.js web app. The web app proxies every /api/v1/* request on the "
        "server side to the FastAPI service, so the browser never needs the API's address. The API verifies the "
        "user's Supabase JWT and forwards that same token to Supabase, so Row Level Security applies to every "
        "database and storage request. The Supabase service key is used for one operation only: deleting an "
        "account."))
    figure(doc, FIG / "architecture.png", "System architecture", width_cm=16.2)
    h2(doc, "4.2 Prediction pipeline")
    para(doc, (
        "Figure 2 shows what happens to one photo. The image is validated and rotated according to its EXIF "
        "data, pre-processed exactly as during training, classified, calibrated and passed through the "
        "confidence gate. In parallel the detector finds individual objects. The heat-map and guidance are "
        "attached, the image is stored in a private bucket and a row is written to the predictions table."))
    figure(doc, FIG / "pipeline.png", "Prediction pipeline for one photo", width_cm=16.2)
    h2(doc, "4.3 Database design")
    table(doc, ["Table", "Contents", "Access rule (RLS)"], [
        ["profiles", "Display name, language, avatar path", "Each user reads and updates only their own row"],
        ["predictions", "Category, confidence, top-k, item, model version, image path, detected objects, time",
         "Select, insert and delete only own rows"],
        ["feedback", "User's correction for a prediction", "Only own feedback, only for own predictions"],
        ["model_metrics", "Evaluation metrics of each model version", "Readable by everyone"],
        ["storage: waste-images, avatars", "Uploaded photos in <user_id>/... folders", "Private; a user can "
         "read, upload and delete only inside their own folder"],
    ], widths=[3.3, 7.0, 6.1], caption="Database tables and security rules")
    h2(doc, "4.4 API design")
    table(doc, ["Method and path", "Purpose"], [
        ["GET /api/v1/health", "Service, classifier and detector status"],
        ["GET /api/v1/model-info", "Model card: version, metrics, threshold, licences"],
        ["POST /api/v1/predict", "Classify a photo; detect objects; save the scan"],
        ["GET /api/v1/history, GET /api/v1/history/{id}", "List scans with filters and paging; scan detail"],
        ["PUT /api/v1/history/{id}/feedback", "Record whether the prediction was right"],
        ["DELETE /api/v1/history/{id}", "Delete a scan and its image"],
        ["GET /api/v1/analytics, GET /api/v1/analytics/category-distribution", "Personal statistics"],
        ["DELETE /api/v1/account", "Delete the user's account and all their data"],
    ], widths=[8.2, 8.2], caption="REST API endpoints")

    # ------------------------------------------------------------------ 5
    h1(doc, "5. Dataset")
    para(doc, (
        "Four public datasets were combined and mapped onto a 7-category, 27-item taxonomy designed around "
        "Indian disposal streams (the single source of truth is ml/src/taxonomy.py)."))
    table(doc, ["Dataset", "Used for", "Licence / terms"], [
        ["TrashNet (Thung & Yang)", "Paper, cardboard, glass, metal, plastic", "MIT"],
        ["Garbage Classification 12 (Kaggle)", "Battery, biological, glass, paper, metal, plastic",
         "ODbL 1.0; research use"],
        ["Recyclable & Household Waste (Kaggle)", "30 item classes incl. the only aerosol-can images",
         "Educational / non-commercial"],
        ["EWasteNet", "8 electronic-device classes", "Academic use with citation"],
    ], widths=[5.2, 6.6, 4.6], caption="Source datasets")
    h2(doc, "5.1 Cleaning and leakage prevention")
    bullets(doc, [
        "24,284 raw images were decoded, EXIF-rotated and converted to RGB; unreadable files were logged.",
        "Exact duplicates (MD5) were removed; identical files with conflicting labels were dropped.",
        "Near-duplicates were found with thumbnail correlation and grouped, so that near-copies never fall on "
        "both sides of the train/test boundary.",
        "Items that belong to none of the 7 categories (clothes, shoes, paper cups, mixed trash) were held out "
        "as 600 out-of-distribution (OOD) probe images, used only to measure rejection.",
    ])
    table(doc, ["Split", "Images", "Notes"], [
        ["Train (v1)", "4,804", "Used for experiments 1–3"],
        ["Train (v1.1)", "10,174", "Expanded training set for the deployed model (cap 1,800 per category)"],
        ["Validation", "1,037", "Model selection, calibration and threshold"],
        ["Test", "1,044", "Evaluated once per model after all settings were frozen"],
        ["OOD probes", "600", "Non-waste images, used to measure rejection"],
    ], widths=[3.2, 2.4, 10.8], caption="Final dataset splits")
    para(doc, (
        "For dataset v1.1 the validation, test and OOD splits were rebuilt and MD5-checked to be byte-identical "
        "to v1, so old and new models are compared on exactly the same images. 259 new images were dropped "
        "because they were near-duplicates of a validation, test or OOD image. The hazardous class could not "
        "grow beyond 199 training images (all aerosol cans), so class weights compensate for the imbalance."))
    h2(doc, "5.2 Pre-processing and augmentation")
    bullets(doc, [
        "**Inference:** resize the short side to 256, centre-crop 224×224, ImageNet mean/std normalisation. The "
        "API re-implements this in NumPy and a parity test checks it against torchvision.",
        "**Training augmentation:** random resized crop (scale 0.6–1.0), horizontal flip, ±15° rotation and mild "
        "colour jitter (hue ±0.02, so green and brown glass keep their colour).",
    ])

    # ------------------------------------------------------------------ 6
    h1(doc, "6. Model development")
    h2(doc, "6.1 Models compared")
    para(doc, (
        "Three architectures were trained on a CPU-only machine (2 cores, about 3.8 GB RAM) with a budget of "
        "about 50 minutes per model. All share the same head: global pooling → Linear → Hardswish → Dropout → "
        "a 7-way category head and a 27-way item head."))
    table(doc, ["Experiment", "Architecture", "Init", "Params", "Epochs", "Train min", "Val macro-F1"], [
        ["exp01", "Custom 5-block CNN", "Random", "1.96 M", "12", "47", "0.495"],
        ["exp02", "MobileNetV3-Large", "ImageNet", "3.48 M", "15", "48", "0.905"],
        ["exp03", "EfficientNet-B0", "ImageNet", "4.68 M", "10", "52", "0.908"],
        ["exp04", "MobileNetV3-Large, dataset v1.1 (warm start from exp02)", "exp02", "3.48 M", "6", "30",
         "0.925"],
    ], widths=[2.1, 5.2, 1.8, 1.6, 1.5, 1.8, 2.4], caption="Experiments", bold_rows=(3,))
    h2(doc, "6.2 Training procedure")
    bullets(doc, [
        "AdamW optimiser with weight decay; batch size 32; fixed random seeds.",
        "Class-weighted cross-entropy for categories plus an item loss with weight 0.3.",
        "Pre-trained networks: frozen-backbone warm-up (learning rate 1e-3), then partial unfreezing (3e-4) "
        "with a cosine schedule.",
        "Early stopping on validation macro-F1, keeping the best epoch.",
    ])
    figure(doc, REP / "training_curves.png", "Training curves", width_cm=16.2)
    h2(doc, "6.3 Model selection rule")
    para(doc, (
        "The rule was fixed before looking at the test set: choose the highest validation macro-F1; if two "
        "models are within 0.5 percentage points, choose the one with lower CPU latency. In the first round "
        "exp02 and exp03 were within 0.3 pp, so MobileNetV3-Large won on speed (18 ms vs 30 ms per image in "
        "PyTorch). After the training set was expanded, exp04 won clearly (0.925 vs 0.905) and was deployed as "
        "model version 1.1.0."))
    h2(doc, "6.4 Calibration and rejection")
    bullets(doc, [
        "**Temperature scaling** with T = 0.661, fitted on validation logits, lowers the expected calibration "
        "error on the test set from 0.085 to 0.020.",
        "**Confidence gate:** a prediction is accepted only if the calibrated top probability is at least 0.65 "
        "and the gap to the second class is at least 0.15. Otherwise the user sees \"Unable to confidently "
        "identify this waste item. Please upload a clearer image.\"",
        "The validation rule suggested a threshold of 0.52, but that would have lowered OOD rejection compared "
        "with the previous model. Upgrades must not loosen rejection, so the documented default of 0.65 was "
        "kept.",
        "**Export:** the selected model is exported to a 13.9 MB ONNX file. Because the head is small, the "
        "gradient needed for Grad-CAM has a closed form, so the API computes exact Grad-CAM in NumPy without "
        "PyTorch.",
    ])

    # ------------------------------------------------------------------ 7
    h1(doc, "7. Multi-object detection")
    para(doc, (
        "The classifier gives one label per photo. A photo of a plastic bottle, a crumpled paper ball and a "
        "soda can used to come back as just \"plastic\". Multi-object detection finds each object, draws a "
        "numbered box around it and gives it its own category and disposal answer."))
    numbered(doc, [
        "**Localise:** OWLv2 B/16 (Apache-2.0), exported to int8 ONNX at 768 px (98.4 MB), scores every image "
        "patch against 72 fixed text queries: 58 waste queries (e.g. \"crumpled paper\", \"a crushed drink can\") "
        "and 14 negative queries (\"a potted plant\", \"a table\", \"a human hand\"…).",
        "**Filter:** keep boxes whose best waste query scores at least 0.2 and beats every negative query, then "
        "non-maximum suppression; at most 8 objects.",
        "**Label:** fuse 0.8 × detector category scores with 0.2 × the classifier run on the cropped object.",
        "**Merge:** same-category boxes that overlap strongly become one object.",
    ])
    table(doc, ["Option tried", "Result", "Decision"], [
        ["YOLOX (COCO classes)", "Found the bottle; the can only as \"vase\"; missed the paper", "Rejected"],
        ["Classifier on crops alone", "9/17 objects correct", "Used only as a minor vote"],
        ["OWL-ViT B/32 int8", "Fast (0.24 s) but 6/17 correct", "Rejected"],
        ["OWLv2 @960 int8", "15/17 correct but 102.5 MB (over GitHub's 100 MB limit)", "Rejected"],
        ["OWLv2 @768 int8", "16/17 found, 15/17 correct, 2 false positives", "Shipped"],
    ], widths=[4.4, 8.4, 3.6], caption="Detector options evaluated on 17 hand-boxed objects", bold_rows=(4,))
    para(doc, (
        "The 17-object fixture set (one real photo, three synthetic) is a smoke test, not a benchmark, because "
        "the thresholds were tuned on it. Detection takes about 2.5 s on a 2-core CPU and 8.7–10.5 s on the "
        "Vercel free tier. If detection fails, the normal single-label prediction is still returned."))
    figure(doc, REP / "detector_eval/bottle_can_paper.jpg",
           "Multi-object detection on a real photo: plastic bottle, aluminium can and paper", width_cm=12.5)

    # ------------------------------------------------------------------ 8
    h1(doc, "8. Explainability and disposal guidance")
    h2(doc, "8.1 Grad-CAM")
    para(doc, (
        "For every accepted prediction the API returns a Grad-CAM heat-map of the last convolutional feature "
        "map. Warmer colours show the regions that most increased the score of the predicted category, which "
        "lets the user see whether the model looked at the object or at the background."))
    figure(doc, gradcam_pair(), "A real photo (left) and the Grad-CAM heat-map of its prediction (right)",
           width_cm=13.0)
    h2(doc, "8.2 Disposal knowledge base")
    para(doc, (
        "A shared bilingual knowledge base (shared/waste_knowledge.json) is generated into both the backend and "
        "the frontend. For each category and item it gives the bin colour, segregation steps, disposal "
        "channels (for example kabadiwala, municipal dry-waste collection, authorised e-waste recyclers), "
        "recycling facts, safety precautions, common mistakes, environmental impact and the relevant rules (SWM "
        "Rules 2016, E-Waste Rules 2022, Bio-Medical Waste rules). Every text exists in English and Hindi."))

    # ------------------------------------------------------------------ 9
    h1(doc, "9. Implementation of the application")
    h2(doc, "9.1 Backend")
    bullets(doc, [
        "FastAPI application with Pydantic v2 schemas and OpenAPI documentation.",
        "Models load lazily on the first request and stay in memory; inference runs in a thread pool.",
        "Image validation: content type, size limit, decodability, minimum size and EXIF rotation.",
        "If saving the database row fails, the uploaded image is deleted, so storage never holds orphans.",
        "Structured JSON errors and per-user rate limiting.",
    ])
    h2(doc, "9.2 Frontend")
    para(doc, (
        "Nine pages: landing, authentication (sign-up, login, forgot password), dashboard, analyze, result, "
        "history, analytics, waste guide and settings. The interface is fully translated into Hindi, supports a "
        "dark theme and reduced motion, and the analyze page can capture a photo directly from the camera."))
    figure(doc, SHOTS / "09-multi-object-bottle-paper-and-can-each-detected-and-labelled.png",
           "Result page: three detected objects, each with its own category and bin", crop=(0, 0, 1280, 820))
    figure(doc, SHOTS / "10-grad-cam-heatmap-rendered.png", "Result page: Grad-CAM heat-map tab",
           crop=(0, 0, 1280, 820))
    figure(doc, SHOTS / "12-scan-appears-in-history-ui-api-.png", "History page with filters",
           crop=(0, 0, 1280, 720), width_cm=14.5)
    figure(doc, SHOTS / "13-analytics-reflect-the-scan.png", "Analytics page", crop=(0, 0, 1280, 740),
           width_cm=14.5)
    h2(doc, "9.3 Security and privacy")
    bullets(doc, [
        "Row Level Security on every table and per-user storage folders; the API acts with the user's own JWT.",
        "Email confirmation is required before the first login.",
        "Images are private and served only through signed URLs that expire after one hour.",
        "Users can delete single scans or their whole account; deleting removes rows and images.",
        "User feedback is stored for review but never used automatically as training labels.",
    ])

    # ------------------------------------------------------------------ 10
    h1(doc, "10. Results")
    h2(doc, "10.1 Test-set comparison")
    para(doc, "All models were evaluated once on the same held-out test set of 1,044 images.")
    table(doc, ["Model", "Test acc", "Macro-F1", "ROC-AUC", "Hazard. recall", "Coverage", "Acc. on accepted",
                "OOD rejected"], [
        ["exp01 Custom CNN", "0.553", "0.518", "0.856", "0.395", "3.9%", "92.7%", "99.2%"],
        ["exp02 MobileNetV3-L", "0.923", "0.919", "0.994", "0.977", "94.6%", "94.6%", "35.7%"],
        ["exp03 EfficientNet-B0", "0.907", "0.900", "0.990", "0.977", "93.8%", "93.4%", "33.7%"],
        ["exp04 MobileNetV3-L v1.1 (deployed)", "0.926", "0.922", "0.994", "0.953", "94.4%", "95.6%", "37.8%"],
    ], widths=[4.4, 1.6, 1.7, 1.6, 1.8, 1.7, 1.9, 1.7], caption="Test-set results", font=9, bold_rows=(3,))
    para(doc, (
        "The custom CNN's 99% OOD rejection is not a strength: it is unsure about almost everything and answers "
        "only 3.9% of real test images. Transfer learning made the decisive difference (+37 points of "
        "accuracy), and expanding the training set improved accuracy on accepted photos from 94.6% to 95.6%."))
    h2(doc, "10.2 Per-class results of the deployed model")
    table(doc, ["Category", "Precision", "Recall", "F1", "Test images"], [
        ["Organic", "0.968", "0.915", "0.941", "165"],
        ["Paper & cardboard", "0.926", "0.964", "0.945", "168"],
        ["Plastic", "0.875", "0.917", "0.895", "168"],
        ["Metal", "0.912", "0.879", "0.895", "165"],
        ["Glass", "0.931", "0.887", "0.909", "168"],
        ["E-waste", "0.982", "0.988", "0.985", "167"],
        ["Hazardous", "0.820", "0.953", "0.882", "43"],
    ], widths=[4.6, 2.8, 2.8, 2.8, 3.0], caption="Per-class test results (exp04)")
    para(doc, (
        "The most common confusions are plastic → glass (8), organic → paper (7), metal → plastic (7), glass → "
        "plastic (7) and glass → metal (7); clear PET bottles versus glass bottles is the hardest pair."))
    figure(doc, REP / "exp04_mobilenet_v3_large_v11/confusion_matrix.png", "Confusion matrices of the deployed "
           "model on the test set", width_cm=16.2)
    figure(doc, REP / "exp04_mobilenet_v3_large_v11/selective_curve.png", "Selective prediction: accuracy versus "
           "coverage as the confidence threshold changes", width_cm=11.5)
    h2(doc, "10.3 Deployed model summary")
    table(doc, ["Property", "Value"], [
        ["Model", "MobileNetV3-Large, version 1.1.0"],
        ["Test accuracy / macro-F1 / ROC-AUC", "0.926 / 0.922 / 0.994"],
        ["Calibration", "T = 0.661; ECE 0.085 → 0.020"],
        ["Rejection rule", "confidence ≥ 0.65 and top-2 margin ≥ 0.15"],
        ["Coverage and accuracy on answered photos", "94.4% answered, 95.6% correct"],
        ["Model size and speed", "13.9 MB ONNX; about 5 ms per image on a CPU"],
        ["Detector", "OWLv2 int8, 98.4 MB; 16/17 fixture objects found, 15 correct"],
    ], widths=[7.0, 9.4], caption="Deployed model summary")

    # ------------------------------------------------------------------ 11
    h1(doc, "11. Testing")
    h2(doc, "11.1 Automated tests")
    bullets(doc, [
        "**Backend (pytest):** 60 tests pass. They cover pre-processing parity, the confidence gate, image "
        "validation, the API contract (auth, rate limits, errors, history, feedback, analytics, account "
        "deletion), the detector pipeline and the real ONNX model. (5 further tests compare against torchvision "
        "and run only where PyTorch is installed.)",
        "**ML (pytest):** metric and threshold-selection tests in ml/tests.",
        "**Frontend (Vitest):** 15 tests for input validation, auth error messages, the result view-model and "
        "completeness of the Hindi dictionary.",
        "**CI:** GitHub Actions runs the production end-to-end test and the detector export.",
    ])
    h2(doc, "11.2 End-to-end test against production")
    para(doc, (
        "A Playwright script drives a real browser against the live site with a real email inbox: it signs "
        "up, confirms the email from the actual confirmation message, uploads photos, checks the results in "
        "English and Hindi, deletes data and finally deletes the account. The latest run passed all 18 steps."))
    steps = [
        "Health check through the web proxy (classifier and detector loaded)",
        "Sign up through the UI",
        "Login is blocked before email confirmation",
        "Real confirmation email is received",
        "Confirmation link → auth callback → dashboard",
        "Log out and log back in with the login form",
        "Upload a photo → real prediction saved (plastic, 0.995)",
        "Guidance lists render whole sentences",
        "Multi-object photo: bottle, paper and can each detected and labelled",
        "Grad-CAM heat-map rendered",
        "Stored image reachable through a signed URL",
        "Scan appears in History (UI and API)",
        "Analytics reflect the scan",
        "Switch to Hindi: navigation, result and guidance in Hindi",
        "Delete the scan (in Hindi): row and image removed",
        "Switch back to English",
        "Delete the account from Settings",
        "Deleted account can no longer log in",
    ]
    table(doc, ["#", "Step", "Result"], [[str(i + 1), s, "Pass"] for i, s in enumerate(steps)],
          widths=[1.0, 13.0, 2.4], caption="Production end-to-end test (18/18 passed)", font=9)

    # ------------------------------------------------------------------ 12
    h1(doc, "12. Deployment")
    bullets(doc, [
        f"**Web app:** Next.js on Vercel – {WEB}",
        f"**API:** FastAPI on Vercel (Python serverless) – {API}",
        "**Database, auth and storage:** Supabase (Postgres with RLS, private buckets, email auth); schema "
        "created by SQL migrations in supabase/migrations.",
        "**Model artefacts:** the 13.9 MB classifier and the 98.4 MB detector are committed as ONNX files; the "
        "detector is exported by a GitHub Actions workflow because its weights cannot be downloaded in the "
        "development sandbox.",
        "**Cold starts:** on the free tier the first request after idle loads the models; later requests reuse "
        "them.",
    ])

    # ------------------------------------------------------------------ 13
    h1(doc, "13. Limitations")
    numbered(doc, [
        "**Out-of-distribution photos.** The confidence gate rejects only 37.8% of non-waste probe images, so a "
        "photo of something that is not waste can still receive a label.",
        "**Narrow hazardous class.** It covers aerosol cans only, because no public dataset of paint, medicines "
        "or CFLs was found. The app shows a notice, and the waste guide covers these items in text.",
        "**Dataset bias.** Most images are clean web or studio photos; wet, dirty or partly hidden items as "
        "seen on Indian streets are under-represented.",
        "**Multi-object detection is lightly validated** (17 objects) and slow on the free hosting tier "
        "(8.7–10.5 s); small items can be missed.",
        "**Licensing.** Some training data is non-commercial, so the model is for academic use only.",
        "**Email limits.** Supabase's built-in mailer is rate-limited; custom SMTP is needed before a public "
        "launch.",
    ])

    # ------------------------------------------------------------------ 14
    h1(doc, "14. Future work")
    bullets(doc, [
        "Collect photos taken in Indian homes and fine-tune with reviewed user feedback.",
        "Let users correct the category of each detected object.",
        "Show an estimated scrap value (₹) for recyclables and a map of nearby drop-off points.",
        "Add a dedicated out-of-distribution detector or a \"not waste\" class.",
        "Broaden the hazardous class: batteries, paint, medicines, CFL and tube lights.",
        "Make the app an installable PWA with on-device inference (the classifier is only 14 MB).",
        "Add more Indian languages and a voice read-out of the guidance.",
    ])

    # ------------------------------------------------------------------ 15
    h1(doc, "15. Conclusion")
    para(doc, (
        "WasteWise shows that a compact, transfer-learned CNN can recognise household waste with 92.6% "
        "accuracy on unseen images and run in milliseconds on an ordinary CPU. Calibrated confidence and a "
        "rejection rule make the system honest about uncertainty, Grad-CAM makes its decisions inspectable, and "
        "open-vocabulary detection extends it to photos with several items. Wrapped in a secure, bilingual web "
        "application with India-specific guidance, and verified by an automated end-to-end test in production, "
        "it turns a confusing everyday decision – which bin? – into a single photo."))

    # ------------------------------------------------------------------ references
    h1(doc, "References")
    refs = [
        "Ministry of Environment, Forest and Climate Change. Solid Waste Management Rules, 2016. Government of "
        "India.",
        "Ministry of Environment, Forest and Climate Change. E-Waste (Management) Rules, 2022. Government of "
        "India.",
        "Thung, G., & Yang, M. (2016). Classification of Trash for Recyclability Status. Stanford CS229 project "
        "report (TrashNet dataset).",
        "Howard, A., et al. (2019). Searching for MobileNetV3. Proceedings of ICCV.",
        "Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. "
        "Proceedings of ICML.",
        "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. (2017). On Calibration of Modern Neural Networks. "
        "Proceedings of ICML.",
        "Selvaraju, R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based "
        "Localization. Proceedings of ICCV.",
        "Minderer, M., Gritsenko, A., & Houlsby, N. (2023). Scaling Open-Vocabulary Object Detection (OWLv2). "
        "NeurIPS.",
        "ONNX Runtime, FastAPI, Next.js and Supabase official documentation.",
    ]
    for i, r in enumerate(refs, 1):
        p = para(doc, f"[{i}] {r}", size=10, space_after=3)
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)

    # ------------------------------------------------------------------ appendices
    h1(doc, "Appendix A: Project links")
    table(doc, ["Item", "Link"], [
        ["Live web application", WEB],
        ["Live API health check", API],
        ["GitHub repository", GIT],
    ], widths=[4.5, 11.9])
    h1(doc, "Appendix B: How to run and reproduce")
    para(doc, "API:", bold=True, space_after=2)
    code(doc, "cd backend\npip install -r requirements-dev.txt\ncp .env.example .env   # Supabase URL and keys\n"
              "uvicorn app.main:app --reload --port 8000\npytest")
    para(doc, "Web app:", bold=True, space_after=2)
    code(doc, "cd frontend\nnpm install\ncp .env.example .env.local\nnpm run dev")
    para(doc, "Re-train and re-evaluate the models:", bold=True, space_after=2)
    code(doc, "python -m ml.src.prepare_data --raw-dir <raw> --out-dir <processed>\n"
              "python -m ml.src.train --config ml/configs/mobilenet_v3.json\n"
              "python -m ml.src.evaluate --experiment exp02_mobilenet_v3_large\n"
              "python -m ml.src.select_model --version 1.1.0")
    para(doc, "Every metric in this report is regenerated by these scripts into ml/reports/.", italic=True,
         size=10, color=GREY)


def code(doc, text):
    for line in text.split("\n"):
        p = doc.add_paragraph()
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(9.5)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.6)
    para(doc, "", space_after=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="Madhur Chaudhary", help="Comma-separated full names")
    ap.add_argument("--title", default="WasteWise")
    ap.add_argument("--out", default=str(ROOT / "docs/report/Report_WasteWise.docx"))
    a = ap.parse_args()
    team = [t.strip() for t in a.team.split(",") if t.strip()]

    doc = Document()
    setup(doc)
    title_page(doc, team)
    # second section so the title page has no footer
    new = doc.add_section(WD_SECTION.NEW_PAGE)
    footer(new, f"{a.title} · SIC Capstone Report")
    doc.sections[0].footer.is_linked_to_previous = False
    contents(doc)
    body(doc)
    doc.core_properties.title = f"Report_{a.title}"
    doc.core_properties.author = ", ".join(team)
    doc.core_properties.subject = "Samsung Innovation Campus capstone project report"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(a.out)
    print("saved", a.out, f"{Path(a.out).stat().st_size / 1024:.0f} KB", f"figures={fig_no} tables={tab_no}")


if __name__ == "__main__":
    main()
