"""Multi-object detection: geometry helpers, post-processing and the API contract."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from conftest import MODEL_DIR, jpeg_bytes


def _upload(client, headers, data=None):
    return client.post("/api/v1/predict", headers=headers,
                       files={"file": ("x.jpg", data or jpeg_bytes(), "image/jpeg")})


def test_iou_and_containment():
    from app.ml.detector import containment, iou
    a = np.array([0.0, 0.0, 0.5, 0.5])
    b = np.array([[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75], [0.6, 0.6, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    assert iou(a, b) == pytest.approx([1.0, 0.0625 / 0.4375, 0.0, 0.25])
    assert containment(a, b) == pytest.approx([1.0, 0.25, 0.0, 1.0])


def test_padded_boxes_map_back_to_image_coordinates():
    from app.ml.detector import to_xyxy
    # a 400x200 image padded to 400x400: the image occupies the top half of the model input
    boxes = np.array([[0.5, 0.25, 0.5, 0.5]], np.float32)       # centred in the visible half
    xyxy = to_xyxy(boxes, sx=1.0, sy=2.0)
    assert xyxy[0] == pytest.approx([0.25, 0.0, 0.75, 1.0])
    assert to_xyxy(np.array([[0.5, 0.9, 0.2, 0.4]], np.float32), 1.0, 2.0)[0][3] == 1.0   # clipped


def test_detect_filters_negatives_dedupes_and_labels():
    from app.ml.detector import DetectorRegistry, detect
    from app.ml.model_loader import ModelRegistry
    model = ModelRegistry().load(str(MODEL_DIR))
    det = DetectorRegistry().load(str(MODEL_DIR))
    assert det is not None and det.name == "tiny-detector"
    img = Image.open(io.BytesIO(jpeg_bytes(size=(320, 240)))).convert("RGB")
    objects, ms = detect(det, model, img)
    assert ms >= 0
    # duplicate bottle removed by NMS, table box dropped (its best query is a negative)
    assert [o.category for o in objects] == ["plastic", "metal"]
    bottle, can = objects
    assert bottle.item == "plastic_bottle" and can.item == "aluminium_can"
    assert bottle.is_confident and bottle.confidence > 0.75
    assert abs(sum(p["probability"] for p in bottle.top_predictions) - 1) < 0.25
    # pad-to-square mapping: 320x240 -> y scaled by 4/3 and clipped
    assert bottle.box[0] == pytest.approx(0.15, abs=1e-4) and bottle.box[2] == pytest.approx(0.35, abs=1e-4)
    assert bottle.box[1] == pytest.approx(0.2 * 4 / 3, abs=1e-3) and bottle.box[3] == 1.0
    assert all(0 <= v <= 1 for o in objects for v in o.box)


def test_broken_detector_is_reported_not_fatal(tmp_path):
    from app.ml.detector import DetectorRegistry
    (tmp_path / "detector").mkdir()
    (tmp_path / "detector" / "detector_card.json").write_text('{"name": "x", "file": "missing.onnx", "queries_file": "q.npz"}')
    reg = DetectorRegistry()
    assert reg.load(str(tmp_path)) is None
    assert "missing.onnx" in (reg.error or "") or "No such file" in (reg.error or "")


def test_detector_checksum_mismatch_refuses_to_load(tmp_path):
    import json
    import shutil

    from app.ml.detector import DetectorRegistry
    shutil.copytree(MODEL_DIR / "detector", tmp_path / "detector")
    card = json.loads((tmp_path / "detector" / "detector_card.json").read_text())
    card["sha256"] = "0" * 64
    (tmp_path / "detector" / "detector_card.json").write_text(json.dumps(card))
    reg = DetectorRegistry()
    assert reg.load(str(tmp_path)) is None and "checksum" in reg.error


def test_predict_returns_objects_and_persists_them(app_client, fake, user_a):
    uid, h = user_a
    r = _upload(app_client, h)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["detection"]["available"] is True and body["detection"]["object_count"] == 2
    assert body["detection"]["model_name"] == "tiny-detector"
    objs = body["objects"]
    assert [o["index"] for o in objs] == [1, 2]
    assert [o["category"] for o in objs] == ["plastic", "metal"]
    for o in objs:
        assert len(o["box"]) == 4 and 0 <= o["box"][0] < o["box"][2] <= 1 and 0 <= o["box"][1] < o["box"][3] <= 1
        assert 0 <= o["confidence"] <= 1 and o["top_predictions"][0]["category"] == o["category"]
        assert o["guidance"]["bin_label"]["en"] and o["guidance"]["disposal"]["hi"]
    assert objs[0]["item_label"]["en"] == "Plastic bottle"
    # whole-image prediction is unchanged (backward compatible)
    assert body["predicted_category"] and body["top_predictions"]
    # stored compactly (no guidance) and returned again by the history detail
    row = fake.tables["predictions"][0]
    assert len(row["detections"]) == 2 and "guidance" not in row["detections"][0]
    assert row["detection_meta"]["available"] is True
    d = app_client.get(f"/api/v1/history/{body['id']}", headers=h).json()
    assert [o["category"] for o in d["objects"]] == ["plastic", "metal"]
    assert d["objects"][1]["guidance"]["name"]["en"] and d["detection"]["object_count"] == 2


def test_predict_without_detector_still_works(app_client, fake, user_a, monkeypatch):
    from app.services import prediction_service
    monkeypatch.setattr(prediction_service.detector_registry, "load", lambda *_: None)
    r = _upload(app_client, user_a[1])
    assert r.status_code == 201
    assert r.json()["objects"] == [] and r.json()["detection"]["available"] is False


def test_detection_crash_never_fails_prediction(app_client, user_a, monkeypatch):
    from app.services import prediction_service

    def boom(*_a, **_k):
        raise RuntimeError("onnx exploded")
    monkeypatch.setattr(prediction_service, "detect", boom)
    r = _upload(app_client, user_a[1])
    assert r.status_code == 201 and r.json()["objects"] == []


def test_old_rows_without_detections_still_render(app_client, fake, user_a):
    uid, h = user_a
    body = _upload(app_client, h).json()
    row = fake.tables["predictions"][0]
    row.pop("detections"), row.pop("detection_meta")          # a row written before the migration
    d = app_client.get(f"/api/v1/history/{body['id']}", headers=h)
    assert d.status_code == 200 and d.json()["objects"] == [] and d.json()["detection"]["available"] is False


def test_health_reports_detector(app_client):
    body = app_client.get("/api/v1/health").json()
    assert body["detector_loaded"] is True and body["detector_name"] == "tiny-detector"
    assert body["detector_error"] is None
