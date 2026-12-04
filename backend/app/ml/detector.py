"""Multi-object waste detection (pure NumPy + ONNX Runtime, no PyTorch).

Pipeline
1. **Localise** - OWLv2 B/16 (open-vocabulary detector, Apache-2.0) exported to int8 ONNX at 768 px
   (ml/detection/export_owlvit.py). Each of the 48x48 image patches predicts a box and an embedding;
   the embedding is scored against fixed text queries ("a plastic bottle", "crumpled paper", ... and
   *negatives* such as "a table" or "a potted plant"). Text embeddings are precomputed, so no text
   model ships.
2. **Filter** - keep boxes whose best *waste* query beats every negative query and a score
   threshold; class-agnostic NMS; drop tiny or whole-image boxes; at most ``max_objects``.
3. **Label** - each box is classified twice: by its query scores (collapsed to the 7 categories)
   (max per category, sharpened with ``detector_sharpness``) and by the WasteWise classifier on the
   crop. The two distributions are averaged with weight ``fusion_weight`` on the detector, because
   the classifier was trained on single-object photos and is over-confident on tight crops
   (see ml/reports/detector_eval.md). Same-category boxes that overlap a lot are merged.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .inference import predict
from .model_loader import LoadedModel
from .runtime import inference_threads

log = logging.getLogger("wastewise.detector")

CATEGORIES = ["organic", "paper_cardboard", "plastic", "metal", "glass", "e_waste", "hazardous"]


@dataclass
class LoadedDetector:
    session: object
    card: dict
    embeds: np.ndarray            # (Q, D) L2-normalised
    prompts: list[str]
    q_category: list[str | None]
    q_item: list[str | None]

    @property
    def name(self) -> str:
        return self.card["name"]

    @property
    def version(self) -> str:
        return self.card.get("version", "1.0.0")


@dataclass
class DetectedObject:
    box: tuple[float, float, float, float]    # x0, y0, x1, y1 normalised to [0, 1]
    category: str
    confidence: float
    is_confident: bool
    top_predictions: list[dict]
    item: str | None
    item_confidence: float | None
    detection_score: float
    matched_query: str
    source_agreement: bool                    # detector and classifier agree on the category

    def to_dict(self) -> dict:
        return {
            "box": [round(v, 4) for v in self.box],
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "is_confident": self.is_confident,
            "top_predictions": [{"category": t["category"], "probability": round(t["probability"], 4)}
                                for t in self.top_predictions],
            "item": self.item,
            "item_confidence": None if self.item_confidence is None else round(self.item_confidence, 4),
            "detection_score": round(self.detection_score, 4),
            "matched_query": self.matched_query,
            "source_agreement": self.source_agreement,
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box ``a`` (4,) against boxes ``b`` (K, 4), xyxy."""
    x0 = np.maximum(a[0], b[:, 0])
    y0 = np.maximum(a[1], b[:, 1])
    x1 = np.minimum(a[2], b[:, 2])
    y1 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def containment(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of box ``a`` that lies inside each box of ``b``."""
    x0 = np.maximum(a[0], b[:, 0])
    y0 = np.maximum(a[1], b[:, 1])
    x1 = np.minimum(a[2], b[:, 2])
    y1 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / max(float((a[2] - a[0]) * (a[3] - a[1])), 1e-9)


def preprocess(det: LoadedDetector, img: Image.Image) -> tuple[np.ndarray, float, float]:
    """Model input + the factors that map model-normalised boxes back to image-normalised ones."""
    pp = det.card["preprocessing"]
    s = int(pp["size"])
    img = img.convert("RGB")
    sx = sy = 1.0
    if pp.get("resize") == "pad":          # OWLv2: pad bottom/right to a square with mid-grey
        side = max(img.size)
        sx, sy = side / img.size[0], side / img.size[1]
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(img, (0, 0))
        img = canvas
    x = np.asarray(img.resize((s, s), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.asarray(pp["mean"], np.float32)) / np.asarray(pp["std"], np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32), sx, sy


def to_xyxy(boxes_cxcywh: np.ndarray, sx: float = 1.0, sy: float = 1.0) -> np.ndarray:
    cx, cy, w, h = boxes_cxcywh.T
    xyxy = np.stack([(cx - w / 2) * sx, (cy - h / 2) * sy, (cx + w / 2) * sx, (cy + h / 2) * sy], axis=1)
    return np.clip(xyxy, 0.0, 1.0)


def raw_scores(det: LoadedDetector, img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the detector: (boxes xyxy image-normalised (N,4), query probabilities (N,Q), objectness (N,), ms)."""
    x, sx, sy = preprocess(det, img)
    t0 = time.perf_counter()
    out = det.session.run(None, {"pixel_values": x})
    ms = (time.perf_counter() - t0) * 1000
    boxes, ce, shift, scale = out[:4]
    obj = _sigmoid(out[4][0]) if len(out) > 4 else np.ones(boxes.shape[1], np.float32)
    logits = (ce[0] @ det.embeds.T + shift[0]) * scale[0]
    return to_xyxy(boxes[0], sx, sy), _sigmoid(logits), obj, ms


def _category_distribution(det: LoadedDetector, probs: np.ndarray, sharpness: float = 4.0) -> tuple[np.ndarray, list[int]]:
    """Collapse one box's query probabilities to a 7-category distribution (max per category)."""
    per_cat = np.zeros(len(CATEGORIES), np.float32)
    best_q = [-1] * len(CATEGORIES)
    for qi, cat in enumerate(det.q_category):
        if cat is None:
            continue
        ci = CATEGORIES.index(cat)
        if probs[qi] > per_cat[ci]:
            per_cat[ci] = probs[qi]
            best_q[ci] = qi
    # sharpen: query sigmoid scores are flat (e.g. 0.61 "crumpled paper" vs 0.47 "a plastic bag")
    p = per_cat ** sharpness
    return p / max(float(p.sum()), 1e-9), best_q


def detect(det: LoadedDetector, model: LoadedModel, img: Image.Image) -> tuple[list[DetectedObject], float]:
    t0 = time.perf_counter()
    boxes, probs, obj, _ = raw_scores(det, img)
    objects = postprocess(det, model, img, boxes, probs, obj)
    return objects, round((time.perf_counter() - t0) * 1000, 2)


def postprocess(det: LoadedDetector, model: LoadedModel, img: Image.Image, boxes: np.ndarray, probs: np.ndarray,
                obj: np.ndarray) -> list[DetectedObject]:
    cfg = det.card.get("postprocess", {})
    score_thr = float(cfg.get("score_threshold", 0.2))
    nms_iou = float(cfg.get("nms_iou", 0.4))
    contain_thr = float(cfg.get("containment", 0.85))
    min_area = float(cfg.get("min_area", 0.004))
    max_area = float(cfg.get("max_area", 0.9))
    max_objects = int(cfg.get("max_objects", 8))
    w_det = float(cfg.get("fusion_weight", 0.8))
    obj_thr = float(cfg.get("object_confidence_threshold", 0.55))
    pad = float(cfg.get("crop_padding", 0.08))
    obj_min = float(cfg.get("objectness_threshold", 0.0))
    sharp = float(cfg.get("detector_sharpness", 4.0))

    pos = np.array([c is not None for c in det.q_category])
    s_pos = probs[:, pos].max(axis=1)
    s_neg = probs[:, ~pos].max(axis=1) if (~pos).any() else np.zeros(len(probs))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = ((s_pos >= score_thr) & (s_pos > s_neg) & (area >= min_area) & (area <= max_area)
            & (obj >= obj_min))
    cand = np.where(keep)[0]
    cand = cand[np.argsort(-s_pos[cand])]

    chosen: list[int] = []
    for i in cand:
        if chosen:
            prev = boxes[chosen]
            if iou(boxes[i], prev).max() > nms_iou or containment(boxes[i], prev).max() > contain_thr:
                continue
            # a big box that swallows an already chosen box is usually "the whole pile"
            if any(containment(boxes[j], boxes[i][None])[0] > contain_thr for j in chosen):
                continue
        chosen.append(int(i))
        if len(chosen) >= max_objects:
            break

    W, H = img.size
    objects: list[DetectedObject] = []
    for i in chosen:
        x0, y0, x1, y1 = boxes[i]
        bw, bh = x1 - x0, y1 - y0
        crop = img.crop((int(max(0.0, x0 - pad * bw) * W), int(max(0.0, y0 - pad * bh) * H),
                         int(np.ceil(min(1.0, x1 + pad * bw) * W)), int(np.ceil(min(1.0, y1 + pad * bh) * H))))
        if crop.size[0] < 8 or crop.size[1] < 8:
            continue
        clf = predict(model, crop)
        p_clf = np.array([clf.probabilities[c] for c in CATEGORIES], np.float32)
        p_det, best_q = _category_distribution(det, probs[i], sharp)
        fused = w_det * p_det + (1 - w_det) * p_clf
        order = np.argsort(-fused)
        ci = int(order[0])
        conf = float(fused[ci])
        margin = float(fused[order[0]] - fused[order[1]])
        is_conf = conf >= obj_thr and margin >= 0.15
        cat = CATEGORIES[ci]
        # item: prefer the detector's matched item inside the chosen category, else the classifier's
        item, item_conf = None, None
        q = best_q[ci]
        if is_conf:
            if q >= 0 and det.q_item[q]:
                item, item_conf = det.q_item[q], float(probs[i, q])
            elif clf.category == cat and clf.item:
                item, item_conf = clf.item, clf.item_confidence
        objects.append(DetectedObject(
            box=(float(x0), float(y0), float(x1), float(y1)), category=cat, confidence=conf,
            is_confident=is_conf,
            top_predictions=[{"category": CATEGORIES[j], "probability": float(fused[j])} for j in order[:3]],
            item=item, item_confidence=item_conf, detection_score=float(s_pos[i]),
            matched_query=det.prompts[int(np.argmax(np.where(pos, probs[i], -1)))],
            source_agreement=int(np.argmax(p_det)) == int(np.argmax(p_clf)),
        ))
    objects = _merge_parts(objects, float(cfg.get("merge_overlap", 0.3)))
    # reading order: left to right, then top to bottom (stable numbering for the overlay)
    objects.sort(key=lambda o: (round(o.box[0] * 4), o.box[1]))
    return objects


def _merge_parts(objects: list[DetectedObject], overlap: float) -> list[DetectedObject]:
    """Merge boxes of the same category that overlap substantially (e.g. the strips of one banana peel).

    Two boxes merge when at least ``overlap`` of the smaller one lies inside the other. The merged
    object keeps the labels of the more confident part and the union of the boxes.
    """
    objs = sorted(objects, key=lambda o: -o.confidence)
    changed = True
    while changed:
        changed = False
        for a in range(len(objs)):
            for b in range(a + 1, len(objs)):
                A, B = objs[a], objs[b]
                if A.category != B.category:
                    continue
                ba, bb = np.array(A.box), np.array(B.box)
                small, big = (ba, bb) if (ba[2] - ba[0]) * (ba[3] - ba[1]) <= (bb[2] - bb[0]) * (bb[3] - bb[1]) else (bb, ba)
                if containment(small, big[None])[0] < overlap:
                    continue
                A.box = (min(A.box[0], B.box[0]), min(A.box[1], B.box[1]), max(A.box[2], B.box[2]), max(A.box[3], B.box[3]))
                A.detection_score = max(A.detection_score, B.detection_score)
                del objs[b]
                changed = True
                break
            if changed:
                break
    return objs


class DetectorRegistry:
    """Lazy, thread-safe singleton. A missing or broken detector never breaks classification."""

    def __init__(self) -> None:
        self._det: LoadedDetector | None = None
        self._error: str | None = None
        self._attempted = False
        self._lock = threading.Lock()

    def load(self, model_dir: str) -> LoadedDetector | None:
        if self._det is not None or self._attempted:
            return self._det
        with self._lock:
            if self._det is not None or self._attempted:
                return self._det
            self._attempted = True
            try:
                import onnxruntime as ort

                d = Path(model_dir) / "detector"
                card = json.loads((d / "detector_card.json").read_text())
                onnx_path, q_path = d / card["file"], d / card["queries_file"]
                if card.get("sha256") and _sha256(onnx_path) != card["sha256"]:
                    raise RuntimeError("detector checksum does not match detector_card.json")
                if card.get("queries_sha256") and _sha256(q_path) != card["queries_sha256"]:
                    raise RuntimeError("query embeddings checksum does not match detector_card.json")
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = inference_threads()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
                q = np.load(q_path)
                self._det = LoadedDetector(
                    session=sess, card=card, embeds=q["embeds"].astype(np.float32),
                    prompts=[str(p) for p in q["prompts"]],
                    q_category=[str(c) or None for c in q["categories"]],
                    q_item=[str(i) or None for i in q["items"]],
                )
                log.info("detector loaded: %s (%d queries)", card["name"], len(self._det.prompts))
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                log.exception("detector failed to load; multi-object detection disabled")
            return self._det

    @property
    def detector(self) -> LoadedDetector | None:
        return self._det

    @property
    def error(self) -> str | None:
        return self._error


detector_registry = DetectorRegistry()
