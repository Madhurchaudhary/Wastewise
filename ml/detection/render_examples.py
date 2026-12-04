"""Draw the live multi-object results on the fixture photos (ml/reports/detector_eval/*.jpg + results.json).

    python -m ml.detection.render_examples
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.detector import DetectorRegistry, detect  # noqa: E402
from app.ml.model_loader import ModelRegistry  # noqa: E402

COLORS = {"organic": "#2E7D32", "paper_cardboard": "#8D6E63", "plastic": "#1E88E5", "metal": "#607D8B",
          "glass": "#00897B", "e_waste": "#6A1B9A", "hazardous": "#C62828"}
LABEL = {"organic": "Organic", "paper_cardboard": "Paper", "plastic": "Plastic", "metal": "Metal",
         "glass": "Glass", "e_waste": "E-waste", "hazardous": "Hazardous"}


def main() -> None:
    out = ROOT / "ml/reports/detector_eval"
    out.mkdir(parents=True, exist_ok=True)
    model = ModelRegistry().load(str(ROOT / "backend/model_artifacts"))
    det = DetectorRegistry().load(str(ROOT / "backend/model_artifacts"))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    results = {}
    for p in sorted((ROOT / "ml/detection/fixtures").glob("*.jpg")):
        img = Image.open(p).convert("RGB")
        t0 = time.perf_counter()
        objs, _ = detect(det, model, img)
        ms = (time.perf_counter() - t0) * 1000
        W, H = img.size
        d = ImageDraw.Draw(img)
        for i, o in enumerate(objs, 1):
            x0, y0, x1, y1 = o.box[0] * W, o.box[1] * H, o.box[2] * W, o.box[3] * H
            c = COLORS[o.category] if o.is_confident else "#B45309"
            d.rectangle([x0, y0, x1, y1], outline=c, width=5)
            txt = f"{i} {LABEL[o.category]}{'' if o.is_confident else '?'} {o.confidence:.0%}"
            tw = d.textlength(txt, font=font)
            d.rectangle([x0, y0, x0 + tw + 12, y0 + 30], fill=c)
            d.text((x0 + 6, y0 + 3), txt, fill="white", font=font)
        img.thumbnail((1000, 1000))
        img.save(out / p.name, quality=85)
        results[p.name] = {"ms_total": round(ms), "objects": [o.to_dict() for o in objs]}
        print(p.name, f"{ms:.0f} ms", [(o.category, round(o.confidence, 2)) for o in objs])
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
