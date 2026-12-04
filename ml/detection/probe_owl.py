"""Probe open-vocabulary detectors (OWL-ViT / OWLv2, Apache-2.0) on waste photos.

Runs on a GitHub Actions runner (needs Hugging Face access). Writes detections, timings and
annotated images to ml/reports/detector_probe/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection

QUERIES = [
    "a plastic bottle", "a plastic bag", "a plastic container", "a food wrapper",
    "an aluminium can", "a metal tin can", "crumpled paper", "a sheet of paper", "a newspaper",
    "a cardboard box", "a paper cup", "a glass bottle", "a glass jar",
    "food waste", "a fruit peel", "vegetable scraps",
    "a battery", "a mobile phone", "an electronic device", "a light bulb", "a spray can",
    "a potted plant", "a table", "a wall",
]
MODELS = [
    ("google/owlvit-base-patch32", OwlViTForObjectDetection),
    ("google/owlvit-base-patch16", OwlViTForObjectDetection),
    ("google/owlv2-base-patch16-ensemble", Owlv2ForObjectDetection),
]

out_dir = Path("ml/reports/detector_probe")
out_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
report = {"threads": 2, "queries": QUERIES, "results": []}
images = sorted(Path(sys.argv[1]).glob("*.jpg"))

for model_id, cls in MODELS:
    proc = AutoProcessor.from_pretrained(model_id)
    model = cls.from_pretrained(model_id).eval()
    n_params = sum(p.numel() for p in model.parameters())
    for path in images:
        img = Image.open(path).convert("RGB")
        inputs = proc(text=[QUERIES], images=img, return_tensors="pt")
        with torch.no_grad():
            model(**inputs)  # warm-up
            t0 = time.perf_counter()
            outputs = model(**inputs)
            ms = (time.perf_counter() - t0) * 1000
        # OWLv2 pads to a square; post-process against the padded size.
        side = max(img.size)
        target = torch.tensor([[side, side]]) if "owlv2" in model_id else torch.tensor([img.size[::-1]])
        res = proc.post_process_object_detection(outputs, threshold=0.05, target_sizes=target)[0]
        dets = sorted(
            ({"label": QUERIES[int(l)], "score": round(float(s), 3), "box": [round(float(v)) for v in b]}
             for s, l, b in zip(res["scores"], res["labels"], res["boxes"])),
            key=lambda d: -d["score"])[:25]
        obj = None
        if hasattr(outputs, "objectness_logits") and outputs.objectness_logits is not None:
            o = torch.sigmoid(outputs.objectness_logits[0])
            top = torch.topk(o, 8)
            boxes = outputs.pred_boxes[0][top.indices]  # cx, cy, w, h normalised to the padded square
            obj = [{"objectness": round(float(s), 3),
                    "box": [round(float((b[0] - b[2] / 2) * side)), round(float((b[1] - b[3] / 2) * side)),
                            round(float((b[0] + b[2] / 2) * side)), round(float((b[1] + b[3] / 2) * side))]}
                   for s, b in zip(top.values, boxes)]
        report["results"].append({"model": model_id, "params_m": round(n_params / 1e6, 1), "image": path.name,
                                  "image_size": img.size, "cpu_ms": round(ms), "detections": dets,
                                  "objectness_top": obj})
        vis = img.copy()
        d = ImageDraw.Draw(vis)
        for det in dets[:10]:
            d.rectangle(det["box"], outline=(255, 0, 0), width=4)
            d.text((det["box"][0] + 4, det["box"][1] + 4), f'{det["label"]} {det["score"]:.2f}', fill=(255, 0, 0))
        vis.thumbnail((900, 900))
        vis.save(out_dir / f'{model_id.split("/")[-1]}__{path.stem}.jpg', quality=80)
        print(model_id, path.name, f"{ms:.0f} ms", [(x["label"], x["score"]) for x in dets[:8]], flush=True)

(out_dir / "results.json").write_text(json.dumps(report, indent=1))
