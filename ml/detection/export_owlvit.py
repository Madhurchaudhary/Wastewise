"""Export an OWL-ViT / OWLv2 open-vocabulary detector (Apache-2.0) for NumPy + ONNX Runtime serving.

Runs on a GitHub Actions runner: the development sandbox cannot reach Hugging Face and the API
must not depend on PyTorch.

    python ml/detection/export_owlvit.py --model owlv2 --size 768 [--ship]

Artifacts (only with --ship, into backend/model_artifacts/detector/):
  detector.onnx       vision tower + box head + class-embedding head (+ objectness for OWLv2),
                      int8 dynamic quantisation of MatMul/Gemm weights (per channel)
                      input  pixel_values (1,3,S,S) float32, CLIP-normalised
                      output boxes (1,N,4) cx,cy,w,h in [0,1] of the model input; class_embeds (1,N,512)
                             L2-normalised; logit_shift (1,N,1); logit_scale (1,N,1); objectness (1,N)
  queries.npz         L2-normalised text embeddings of ml/detection/queries.py (+ category/item map)
  detector_card.json  preprocessing, hashes, export report
The text tower is not shipped: the queries are fixed, so their embeddings are precomputed here.

Always (into ml/reports/detector_export/<variant>/):
  report.json         parity vs PyTorch (fp32 and int8), CPU latency, model size
  raw_<image>.npz     top patches per fixture (boxes, query probabilities, objectness) so the
                      post-processing can be tuned offline with backend/app/ml/detector.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.detection.queries import QUERIES  # noqa: E402

MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
MODELS = {
    "owlvit": ("google/owlvit-base-patch32", "stretch"),
    "owlv2": ("google/owlv2-base-patch16-ensemble", "pad"),
}
torch.set_num_threads(2)


def resize_grid(model, size: int) -> None:
    """Bicubically interpolate the position embeddings to a new input size (any multiple of the patch)."""
    vm = model.owlv2.vision_model if hasattr(model, "owlv2") else model.owlvit.vision_model
    emb = vm.embeddings
    patch = emb.patch_embedding.kernel_size[0]
    g0 = int(round(emb.num_patches ** 0.5))
    g = size // patch
    if g == g0:
        return
    w = emb.position_embedding.weight.data
    cls, grid = w[:1], w[1:].reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False)
    new = torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(g * g, -1)], dim=0)
    emb.position_embedding = torch.nn.Embedding.from_pretrained(new, freeze=True)
    emb.num_patches, emb.num_positions = g * g, g * g + 1
    emb.register_buffer("position_ids", torch.arange(g * g + 1).expand((1, -1)), persistent=False)
    model.sqrt_num_patches = g
    model.box_bias = model.compute_box_bias(g)


class VisionHeads(torch.nn.Module):
    def __init__(self, m):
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
        if hasattr(self.m, "objectness_predictor"):
            obj = self.m.objectness_predictor(feats)
        else:
            obj = torch.zeros(b, h * w)
        return boxes, ce, shift, scale, obj


def preprocess(img: Image.Image, size: int, mode: str) -> np.ndarray:
    """Identical to backend/app/ml/detector.py::preprocess."""
    img = img.convert("RGB")
    if mode == "pad":                      # OWLv2: pad bottom/right to a square with mid-grey
        side = max(img.size)
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(img, (0, 0))
        img = canvas
    x = np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def np_logits(ce, shift, scale, q):
    return (ce[0] @ q.T + shift[0]) * scale[0]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--ship", action="store_true", help="write the serving artifacts to backend/")
    a = ap.parse_args()
    model_id, mode = MODELS[a.model]
    variant = f"{a.model}_{a.size}"
    rep = Path("ml/reports/detector_export") / variant
    rep.mkdir(parents=True, exist_ok=True)
    out = Path("backend/model_artifacts/detector") if a.ship else Path("/tmp/detector") / variant
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor, Owlv2ForObjectDetection, OwlViTForObjectDetection
    cls = Owlv2ForObjectDetection if a.model == "owlv2" else OwlViTForObjectDetection
    proc = AutoProcessor.from_pretrained(model_id)
    model = cls.from_pretrained(model_id).eval()
    resize_grid(model, a.size)
    prompts = [q[0] for q in QUERIES]
    tower = model.owlv2 if a.model == "owlv2" else model.owlvit
    with torch.no_grad():
        tok = proc(text=prompts, return_tensors="pt", padding=True)
        temb = tower.get_text_features(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        temb = temb / (torch.linalg.norm(temb, dim=-1, keepdim=True) + 1e-6)
    qemb = temb.numpy().astype(np.float32)
    np.savez_compressed(out / "queries.npz", embeds=qemb, prompts=np.array(prompts),
                        categories=np.array([q[1] or "" for q in QUERIES]),
                        items=np.array([q[2] or "" for q in QUERIES]))

    wrapper = VisionHeads(model).eval()
    fp32 = Path("/tmp") / f"{variant}_fp32.onnx"                       # never committed
    torch.onnx.export(wrapper, (torch.zeros(1, 3, a.size, a.size),), str(fp32), input_names=["pixel_values"],
                      output_names=["boxes", "class_embeds", "logit_shift", "logit_scale", "objectness"],
                      opset_version=17, do_constant_folding=True)
    int8 = out / "detector.onnx"
    # Keep the class head fp32 (0.4M params): its embedding is L2-normalised and multiplied by a
    # large learned logit scale, which amplifies weight error.
    import onnx
    g = onnx.load(str(fp32), load_external_data=False).graph
    exclude = [n.name for n in g.node if n.op_type in ("MatMul", "Gemm") and "class_head" in n.name]
    # reduce_range: 7-bit weights avoid u8*s8 accumulator saturation on x86 CPUs without VNNI
    # (AVX2/AVX-512 runners and serverless hosts); without it results were erratic across sizes.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
                     op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=exclude)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    s32 = ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])
    report = {"variant": variant, "model": model_id, "size": a.size, "resize": mode, "n_queries": len(prompts),
              "onnx_int8_mb": round(int8.stat().st_size / 1e6, 1), "images": []}
    for path in sorted(Path("ml/detection/fixtures").glob("*.jpg")):
        img = Image.open(path).convert("RGB")
        x = preprocess(img, a.size, mode)
        with torch.no_grad():
            ref = model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"],
                        pixel_values=torch.from_numpy(x))
        ref_logits = ref.logits[0].numpy()
        o32 = s32.run(None, {"pixel_values": x})
        s8.run(None, {"pixel_values": x})                                  # warm-up
        t0 = time.perf_counter()
        o8 = s8.run(None, {"pixel_values": x})
        ms8 = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        s32.run(None, {"pixel_values": x})
        ms32 = (time.perf_counter() - t0) * 1000
        l32 = np_logits(o32[1], o32[2], o32[3], qemb)
        l8 = np_logits(o8[1], o8[2], o8[3], qemb)
        top = np.argsort(-ref_logits.max(1))[:10]
        p32_all, p8_all = 1 / (1 + np.exp(-l32)), 1 / (1 + np.exp(-l8))
        import platform, subprocess
        report.setdefault("cpu", subprocess.run("grep -m1 'model name' /proc/cpuinfo; grep -o -m1 'avx512_vnni\\|avx_vnni' /proc/cpuinfo || echo no-vnni", shell=True, capture_output=True, text=True).stdout.strip())
        report["images"].append({
            "image": path.name, "ms_fp32": round(ms32), "ms_int8": round(ms8),
            "max_abs_logit_diff_fp32": float(np.abs(l32 - ref_logits).max()),
            "top10_logit_diff_int8": float(np.abs(l8[top] - ref_logits[top]).max()),
            "top10_box_diff_int8": float(np.abs(o8[0][0][top] - ref.pred_boxes[0].numpy()[top]).max()),
            "top10_same_query_int8": int((l8[top].argmax(1) == ref_logits[top].argmax(1)).sum()),
            "prob_corr_int8_fp32": float(np.corrcoef(p8_all.ravel(), p32_all.ravel())[0, 1]),
            "quantized_excluded_nodes": len(exclude),
        })
        print(report["images"][-1], flush=True)
        # raw dump of the int8 outputs (top 300 patches by best query or objectness) for offline tuning
        p8 = p8_all
        keep = np.unique(np.concatenate([np.argsort(-p8.max(1))[:300], np.argsort(-p32_all.max(1))[:300],
                                         np.argsort(-o8[4][0])[:100]]))
        np.savez_compressed(rep / f"raw_{path.stem}.npz", idx=keep, boxes=o8[0][0][keep].astype(np.float32),
                            probs=p8[keep].astype(np.float16), objectness=o8[4][0][keep].astype(np.float32),
                            probs_fp32=(1 / (1 + np.exp(-l32[keep]))).astype(np.float16),
                            boxes_fp32=o32[0][0][keep].astype(np.float32))

    card = {
        "name": f"{a.model}-waste", "source": model_id, "license": "Apache-2.0", "version": "1.0.0",
        "file": int8.name, "sha256": sha256(int8), "queries_file": "queries.npz",
        "queries_sha256": sha256(out / "queries.npz"),
        "preprocessing": {"size": a.size, "resize": mode, "interpolation": "bicubic", "mean": MEAN, "std": STD},
        "quantization": "onnxruntime dynamic int8, per-channel reduce-range MatMul/Gemm weights; class head fp32",
        "export_report": f"ml/reports/detector_export/{variant}/report.json",
    }
    (out / "detector_card.json").write_text(json.dumps(card, indent=1))
    (rep / "report.json").write_text(json.dumps(report, indent=1))
    fp32.unlink()
    print(json.dumps(report | {"images": len(report["images"])}, indent=1))


if __name__ == "__main__":
    main()
