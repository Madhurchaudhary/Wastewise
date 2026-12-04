"""Score the multi-object pipeline on the annotated fixture photos.

    python -m ml.detection.evaluate_fixtures                       # live: backend/model_artifacts/detector
    python -m ml.detection.evaluate_fixtures --raw owlv2_640       # offline: raw dumps from the export job
    python -m ml.detection.evaluate_fixtures --sweep               # fusion-weight sweep (with --raw or live)

A ground-truth object is *found* when a detection overlaps it with IoU >= 0.3 (greedy, by score);
it is *correct* when that detection's category is in its `accept` list. Unmatched detections are
false positives. Four photos / 17 objects (3 photos synthetic): a smoke test, not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml import detector as D  # noqa: E402
from app.ml.model_loader import ModelRegistry  # noqa: E402

FIX = ROOT / "ml/detection/fixtures"


def run(det, model, raw: str | None, which: str) -> dict[str, list]:
    out = {}
    for name in json.loads((FIX / "annotations.json").read_text()):
        if name == "comment":
            continue
        img = Image.open(FIX / name).convert("RGB")
        if raw:
            z = np.load(ROOT / f"ml/reports/detector_export/{raw}/raw_{Path(name).stem}.npz")
            W, H = img.size
            side = max(W, H)
            sx, sy = (side / W, side / H) if det.card["preprocessing"]["resize"] == "pad" else (1.0, 1.0)
            b = z["boxes"] if which == "int8" else z["boxes_fp32"]
            p = (z["probs"] if which == "int8" else z["probs_fp32"]).astype(np.float32)
            obj = 1 / (1 + np.exp(-z["objectness"]))
            out[name] = D.postprocess(det, model, img, D.to_xyxy(b, sx, sy), p, obj)
        else:
            out[name] = D.detect(det, model, img)[0]
    return out


def score(results: dict[str, list], verbose: bool = False) -> dict:
    gt_all = json.loads((FIX / "annotations.json").read_text())
    n_gt = found = correct = fp = 0
    for name, objs in results.items():
        gts = gt_all[name]
        n_gt += len(gts)
        used = set()
        for o in sorted(objs, key=lambda o: -o.detection_score):
            ious = [D.iou(np.array(o.box), np.array([g["box"]]))[0] if i not in used else -1 for i, g in enumerate(gts)]
            j = int(np.argmax(ious)) if ious else -1
            if j >= 0 and ious[j] >= 0.3:
                used.add(j)
                found += 1
                ok = o.category in gts[j]["accept"]
                correct += ok
                if verbose:
                    print(f"  {name[:14]:14s} {gts[j]['name']:20s} -> {o.category:16s} {o.confidence:.2f} "
                          f"{'OK ' if ok else 'BAD'} ({o.matched_query})")
            else:
                fp += 1
                if verbose:
                    print(f"  {name[:14]:14s} {'(false positive)':20s} -> {o.category:16s} {o.confidence:.2f} ({o.matched_query})")
        if verbose:
            for i, g in enumerate(gts):
                if i not in used:
                    print(f"  {name[:14]:14s} {g['name']:20s} -> MISSED")
    return {"objects": n_gt, "found": found, "correct": correct, "false_positives": fp,
            "recall": round(found / n_gt, 3), "end_to_end_accuracy": round(correct / n_gt, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="variant name under ml/reports/detector_export/ (offline mode)")
    ap.add_argument("--which", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--set", default="{}", help="JSON overrides of the postprocess config")
    a = ap.parse_args()
    model = ModelRegistry().load(str(ROOT / "backend/model_artifacts"))
    if a.raw:
        sys.path.insert(0, str(ROOT))
        from ml.detection.queries import QUERIES
        rep = json.loads((ROOT / f"ml/reports/detector_export/{a.raw}/report.json").read_text())
        card = {"name": a.raw, "preprocessing": {"resize": rep["resize"]}, "postprocess": {}}
        det = D.LoadedDetector(None, card, None, [q[0] for q in QUERIES], [q[1] for q in QUERIES],
                               [q[2] for q in QUERIES])
    else:
        det = D.DetectorRegistry().load(str(ROOT / "backend/model_artifacts"))
    det.card["postprocess"] = {**det.card.get("postprocess", {}), **json.loads(a.set)}
    if a.sweep:
        for w in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            det.card["postprocess"]["fusion_weight"] = w
            print(f"fusion_weight={w}", score(run(det, model, a.raw, a.which)))
        return
    print(json.dumps(score(run(det, model, a.raw, a.which), verbose=True), indent=1))


if __name__ == "__main__":
    main()
