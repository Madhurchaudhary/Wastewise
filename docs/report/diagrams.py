"""Draw the two report diagrams (system architecture, prediction pipeline) with Pillow.

Usage: python docs/report/diagrams.py <outdir>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DARK = (20, 83, 45)
GREEN = (22, 163, 74)
MINT = (220, 252, 231)
GREY = (75, 85, 99)
BLUE = (219, 234, 254)
BLUE_D = (30, 64, 175)
AMBER = (254, 243, 199)
AMBER_D = (146, 64, 14)
WHITE = (255, 255, 255)


def f(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def box(d, xy, title, lines, fill, edge, title_size=30, line_size=23):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=22, fill=fill, outline=edge, width=4)
    tw = d.textlength(title, font=f(title_size, True))
    d.text(((x0 + x1 - tw) / 2, y0 + 18), title, font=f(title_size, True), fill=edge)
    y = y0 + 18 + title_size + 16
    for ln in lines:
        lw = d.textlength(ln, font=f(line_size))
        d.text(((x0 + x1 - lw) / 2, y), ln, font=f(line_size), fill=GREY)
        y += line_size + 10


def arrow(d, p0, p1, label=None, color=DARK, both=False, label_dy=-36):
    d.line([p0, p1], fill=color, width=5)
    import math

    def head(a, b):
        ang = math.atan2(b[1] - a[1], b[0] - a[0])
        L = 20
        pts = [b, (b[0] - L * math.cos(ang - 0.45), b[1] - L * math.sin(ang - 0.45)),
               (b[0] - L * math.cos(ang + 0.45), b[1] - L * math.sin(ang + 0.45))]
        d.polygon(pts, fill=color)

    head(p0, p1)
    if both:
        head(p1, p0)
    if label:
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        lw = d.textlength(label, font=f(21))
        d.rectangle([mx - lw / 2 - 6, my + label_dy - 2, mx + lw / 2 + 6, my + label_dy + 26], fill=WHITE)
        d.text((mx - lw / 2, my + label_dy), label, font=f(21), fill=color)


def architecture(path):
    W, H = 2000, 900
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    d.text((60, 36), "WasteWise system architecture", font=f(40, True), fill=DARK)

    box(d, (60, 300, 420, 560), "User", ["Browser (desktop /", "mobile), camera or", "file upload", "English / Hindi"],
        MINT, DARK)
    box(d, (620, 230, 1080, 640), "Web app", ["Next.js 15 · React 19", "TypeScript · Tailwind", "9 pages, EN/HI,",
                                             "dark theme", "Server-side proxy", "/api/v1/* → API", "(Vercel)"],
        MINT, DARK)
    box(d, (1280, 150, 1940, 500), "API", ["FastAPI · Python · Vercel", "Classifier: MobileNetV3-L ONNX",
                                         "Detector: OWLv2 int8 ONNX", "Exact Grad-CAM in NumPy",
                                         "EN/HI disposal knowledge base", "Rate limits · 4 MB upload cap"],
        BLUE, BLUE_D)
    box(d, (1280, 650, 1940, 860), "Supabase", ["Auth (email confirmation, JWT)", "Postgres + Row Level Security",
                                              "Private Storage (signed URLs)"], AMBER, AMBER_D)

    arrow(d, (420, 430), (620, 430), "HTTPS", both=True)
    arrow(d, (1080, 360), (1280, 360), "/api/v1 proxy", both=True)
    arrow(d, (1610, 500), (1610, 650), "user JWT → RLS", color=AMBER_D, both=True, label_dy=-16)
    d.line([(850, 640), (850, 760), (1280, 760)], fill=AMBER_D, width=5)
    arrow(d, (1200, 760), (1280, 760), color=AMBER_D)
    lw = d.textlength("supabase-js (login session)", font=f(21))
    d.text((850 + (430 - lw) / 2, 772), "supabase-js (login session)", font=f(21), fill=AMBER_D)
    im.save(path)


def pipeline(path):
    W, H = 2000, 680
    im = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(im)
    d.text((60, 36), "What happens to one photo (POST /api/v1/predict)", font=f(40, True), fill=DARK)
    bw, gap, y0, y1 = 270, 44, 140, 340
    steps = [
        ("1. Upload", ["JPEG/PNG/WebP", "≤ 4 MB, EXIF", "rotated, checked"], MINT, DARK),
        ("2. Classify", ["Resize 256 →", "crop 224, ImageNet", "norm · ONNX 5 ms"], BLUE, BLUE_D),
        ("3. Calibrate", ["Temperature", "T = 0.661", "softmax"], BLUE, BLUE_D),
        ("4. Gate", ["Accept only if", "p ≥ 0.65 and", "margin ≥ 0.15"], AMBER, AMBER_D),
        ("5. Explain", ["Grad-CAM", "heat-map +", "EN/HI guidance"], MINT, DARK),
        ("6. Save", ["Image → private", "Storage; row →", "predictions (RLS)"], AMBER, AMBER_D),
    ]
    x = 60
    centers = []
    for title, lines, fill, edge in steps:
        box(d, (x, y0, x + bw, y1), title, lines, fill, edge, title_size=28, line_size=22)
        centers.append(x + bw / 2)
        if x > 60:
            arrow(d, (x - gap, (y0 + y1) / 2), (x, (y0 + y1) / 2))
        x += bw + gap
    # detector branch
    box(d, (60 + bw + gap, 450, 60 + 3 * bw + 2 * gap, 640), "Multi-object branch",
        ["OWLv2 finds up to 8 boxes (72 queries)", "label = 0.8 × detector + 0.2 × classifier",
         "each object gets its own bin advice"], BLUE, BLUE_D, title_size=26, line_size=21)
    arrow(d, (centers[0], y1), (centers[0], 560))
    d.line([(centers[0], 560), (60 + bw + gap, 560)], fill=DARK, width=5)
    arrow(d, (60 + bw + gap - 30, 560), (60 + bw + gap, 560))
    arrow(d, (60 + 3 * bw + 2 * gap, 560), (centers[5], 560))
    arrow(d, (centers[5], 560), (centers[5], y1))
    d.text((60 + 3 * bw + 2 * gap + 40, 580), "objects[] stored with the scan", font=f(21), fill=BLUE_D)
    d.text((centers[3] - 140, y1 + 18), "else: \"please upload a clearer image\"", font=f(20), fill=AMBER_D)
    im.save(path)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    architecture(out / "architecture.png")
    pipeline(out / "pipeline.png")
    print("ok", out)
