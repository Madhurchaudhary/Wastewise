"""Export the OWL-ViT B/32 open-vocabulary detector (Apache-2.0) for NumPy/ONNX Runtime serving.

Runs on a GitHub Actions runner: the development sandbox cannot reach Hugging Face and the
API must not depend on PyTorch.

Outputs (backend/model_artifacts/detector/):
  owlvit_b32_int8.onnx   vision tower + box head + class-embedding head, int8 dynamic quantisation
                         input  pixel_values (1,3,S,S) float32, CLIP-normalised
                         output boxes (1,N,4) cx,cy,w,h in [0,1]; class_embeds (1,N,512) L2-normalised;
                                logit_shift (1,N,1); logit_scale (1,N,1)
  queries.npz            L2-normalised text embeddings of ml/detection/queries.py (+ labels)
  detector_card.json     preprocessing, query map, hashes, timings, parity checks
The text tower is not shipped: the queries are fixed, so their embeddings are precomputed here.

It also verifies that the ONNX graph + NumPy post-processing reproduce the PyTorch logits and
measures CPU latency, and writes the parity report to ml/reports/detector_export/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from transformers import OwlViTForObjectDetection, OwlViTProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.detection.queries import QUERIES  # noqa: E402

MODEL_ID = "google/owlvit-base-patch32"
SIZE = 768
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
OUT = Path("backend/model_artifacts/detector")
REP = Path("ml/reports/detector_export")
OUT.mkdir(parents=True, exist_ok=True)
REP.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)


class VisionHeads(torch.nn.Module):
    def __init__(self, m: OwlViTForObjectDetection):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        feature_map = self.m.image_embedder(pixel_values=pixel_values)[0]      # (B,h,w,D)
        b, h, w, d = feature_map.shape
        feats = feature_map.reshape(b, h * w, d)
        boxes = self.m.box_predictor(feats, feature_map)                       # (B,N,4) cxcywh
        head = self.m.class_head
        ce = head.dense0(feats)
        ce = ce / (torch.linalg.norm(ce, dim=-1, keepdim=True) + 1e-6)
        shift = head.logit_shift(feats)
        scale = head.elu(head.logit_scale(feats)) + 1
        return boxes, ce, shift, scale


def preprocess(img: Image.Image) -> np.ndarray:
    """Same as backend/app/ml/detector.py: stretch to SxS (bicubic), CLIP normalisation."""
    x = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def np_logits(ce, shift, scale, q):
    return (ce[0] @ q.T + shift[0]) * scale[0]                                 # (N,Q)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    proc = OwlViTProcessor.from_pretrained(MODEL_ID)
    model = OwlViTForObjectDetection.from_pretrained(MODEL_ID).eval()
    prompts = [q[0] for q in QUERIES]

    with torch.no_grad():
        tok = proc(text=prompts, return_tensors="pt", padding=True)
        temb = model.owlvit.get_text_features(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        temb = temb / (torch.linalg.norm(temb, dim=-1, keepdim=True) + 1e-6)
    qemb = temb.numpy().astype(np.float32)
    np.savez_compressed(OUT / "queries.npz", embeds=qemb, prompts=np.array(prompts),
                        categories=np.array([q[1] or "" for q in QUERIES]),
                        items=np.array([q[2] or "" for q in QUERIES]))

    wrapper = VisionHeads(model).eval()
    dummy = torch.zeros(1, 3, SIZE, SIZE)
    fp32 = Path("/tmp/owlvit_b32_fp32.onnx")      # not committed (≈350 MB)
    torch.onnx.export(wrapper, (dummy,), str(fp32), input_names=["pixel_values"],
                      output_names=["boxes", "class_embeds", "logit_shift", "logit_scale"],
                      opset_version=17, do_constant_folding=True)
    int8 = OUT / "owlvit_b32_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    s32 = ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])

    report = {"model": MODEL_ID, "size": SIZE, "n_queries": len(prompts), "images": []}
    for path in sorted(Path("ml/detection/fixtures").glob("*.jpg")):
        img = Image.open(path).convert("RGB")
        x = preprocess(img)
        # reference: the HF model on the identical tensor, with the same text queries
        with torch.no_grad():
            ref = model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"],
                        pixel_values=torch.from_numpy(x))
        ref_logits = ref.logits[0].numpy()
        ref_boxes = ref.pred_boxes[0].numpy()
        o32 = s32.run(None, {"pixel_values": x})
        t0 = time.perf_counter()
        o8 = s8.run(None, {"pixel_values": x})
        ms8 = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        s32.run(None, {"pixel_values": x})
        ms32 = (time.perf_counter() - t0) * 1000
        l32 = np_logits(o32[1], o32[2], o32[3], qemb)
        l8 = np_logits(o8[1], o8[2], o8[3], qemb)
        top = np.argsort(-ref_logits.max(1))[:10]
        report["images"].append({
            "image": path.name,
            "ms_fp32": round(ms32), "ms_int8": round(ms8),
            "max_abs_logit_diff_fp32": float(np.abs(l32 - ref_logits).max()),
            "max_abs_box_diff_fp32": float(np.abs(o32[0][0] - ref_boxes).max()),
            "top10_logit_diff_int8": float(np.abs(l8[top] - ref_logits[top]).max()),
            "top10_box_diff_int8": float(np.abs(o8[0][0][top] - ref_boxes[top]).max()),
            "top10_same_query_int8": int((l8[top].argmax(1) == ref_logits[top].argmax(1)).sum()),
        })
        print(report["images"][-1], flush=True)

    card = {
        "name": "owlvit-b32-waste", "source": MODEL_ID, "license": "Apache-2.0",
        "file": int8.name, "sha256": sha256(int8), "queries_file": "queries.npz",
        "queries_sha256": sha256(OUT / "queries.npz"),
        "preprocessing": {"size": SIZE, "resize": "stretch", "interpolation": "bicubic", "mean": MEAN, "std": STD},
        "quantization": "onnxruntime dynamic int8 (weights)",
        "export_report": "ml/reports/detector_export/report.json",
    }
    (OUT / "detector_card.json").write_text(json.dumps(card, indent=1))
    report["onnx_int8_mb"] = round(int8.stat().st_size / 1e6, 1)
    (REP / "report.json").write_text(json.dumps(report, indent=1))
    fp32.unlink()
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
