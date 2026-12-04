# Multi-object detection: design, selection and evaluation

WasteWise used to give **one label per photo**. A photo with a plastic bottle, a crumpled paper ball and a crushed
Coca-Cola can came back as just "plastic". Multi-object detection finds every waste object, draws a box around each one
and gives each its own category, score and disposal guidance.

![multi-object result on the project owner's photo](detector_eval/bottle_can_paper.jpg)

## Pipeline (`backend/app/ml/detector.py`)

1. **Localise.** **OWLv2 B/16** (Google, Apache-2.0) is an open-vocabulary detector. It is exported by
   `ml/detection/export_owlvit.py` to **int8 ONNX at 768 px**: a 98.4 MB file, with no PyTorch at serving time. Every
   one of the 48×48 patches predicts a box and an embedding. Each embedding is scored against 72 fixed text queries
   (`ml/detection/queries.py`):
   - 58 waste queries, each mapped to a category and, where there is one, a knowledge-base item (e.g. *"crumpled paper"*, *"a crushed drink can"*, *"a CFL bulb"*);
   - 14 **negative** queries for things that are not waste (*"a potted plant"*, *"a table"*, *"a human hand"*, …).

   The text embeddings are precomputed, so the text model does not ship.
2. **Filter.** A box is kept when:
   - its best waste query scores at least 0.2;
   - that score beats every negative query;
   - it covers between 0.4% and 90% of the image.

   Boxes then go through class-agnostic NMS (IoU 0.4, plus 85% containment), capped at 8 objects.
3. **Label.** Each box gets two category distributions:
   - from the detector: the max query score per category, sharpened with power 4;
   - from the WasteWise v1.1.0 classifier, run on the padded crop.

   They are fused as **0.8 × detector + 0.2 × classifier**. An object counts as *confident* when its fused probability is at least 0.55 and the top-2 margin is at least 0.15; otherwise the UI marks it with "?".
4. **Merge.** Same-category boxes are merged when at least 30% of the smaller one overlaps the other. For example, the three strips of one banana peel become one object.

The whole-photo classification, Grad-CAM and guidance are unchanged. Objects are returned in a new `objects` field and
stored in `predictions.detections`, so old clients and old rows keep working.

## Why this design (measured, not assumed)

| Tried | Result | Decision |
|---|---|---|
| YOLOX-tiny/s (COCO) | Bottle 0.81; the can only as "vase" 0.18; the paper not at all | COCO classes are not waste classes: rejected |
| Classifier on crops alone (w = 0) | 9/17 correct. The bottle → "glass" 0.93, the paper ball → "plastic" 0.97 | The classifier was trained on single, centred objects and is over-confident on crops. It is used only as a minor vote |
| OWL-ViT B/32 @768 int8 | 0.24 s, but 6/17 correct; the paper ball → "plastic bag" even in fp32 | Too weak on paper: rejected |
| OWLv2 @960 int8 | 15/17, but 2.5–4 s and 102.5 MB (over GitHub's 100 MB file limit) | Rejected |
| OWLv2 @640 int8 | 13/17 | Rejected |
| **OWLv2 @768 int8** | **16/17 found, 15/17 correct, 2 false positives**, 2.4–2.8 s on 2 CPU threads | **Shipped** |

Lessons from the int8 export:
- **ConvInteger.** ONNX Runtime has no CPU kernel for a quantised patch-embedding conv, so only MatMul/Gemm are quantised.
- **Saturation.** Without `reduce_range`, int8 results were erratic on x86 CPUs without VNNI (u8×s8 saturation). The OWLv2 @768 export agreed with fp32 on 0/10 top boxes before the fix.
- **Class head.** It stays fp32 (0.4 M parameters), because its normalised dot product times a large logit scale amplifies weight error.
- **Parity.** ONNX fp32 matches PyTorch to within 0.003 logits on every fixture (`detector_export/*/report.json`).

## Evaluation (`python -m ml.detection.evaluate_fixtures`)

The fixtures are 4 photos with 17 hand-boxed waste objects (`ml/detection/fixtures/annotations.json`). A box counts as
*found* at IoU ≥ 0.3, and as *correct* when its category matches. One photo is real (`bottle_can_paper.jpg`, supplied
by the project owner); **three are AI-generated synthetic photos** (`kitchen_mixed`, `street_litter`, `desk_ewaste`).
This is a smoke test, **not a benchmark**. The fusion weight, sharpness and thresholds were chosen on these same 17
objects, so the numbers are optimistic.

| Run | Found | Correct | False positives |
|---|---|---|---|
| Live model, sandbox CPU | 16/17 | 15/17 | 2 |
| CI export dump, different CPU | 16/17 | 15/17 | 2 |

The result was stable for score thresholds 0.15–0.25, fusion weights 0.7–1.0 and sharpness 3–6.

| Photo | Objects (category, fused probability) | Errors |
|---|---|---|
| bottle_can_paper (real) | plastic bottle 0.64 · aluminium can 0.99 · crumpled paper 0.58 | none; plant and table ignored |
| desk_ewaste | phone 0.97 · newspaper 1.00 · charger 0.80 · PET bottle 0.81 · CFL bulb (hazardous) 0.78 | none |
| kitchen_mixed | banana peel 0.99 · glass jar 0.49? · cardboard 0.99 · chips packet 0.80 | AA battery missed; 2 steel containers on the kitchen rack reported as metal |
| street_litter | plastic bag 0.92 · can 0.70 · paper cup 0.58 | green glass bottle → plastic 0.40? (flagged uncertain) |

Annotated outputs are in `detector_eval/*.jpg`, and the raw objects in `detector_eval/results.json`.

## Production check (live Vercel deployment)

The production E2E (`e2e/prod-e2e.mjs`, runs 47359787428 and 47363114456) uploads the owner's photo through the
real UI. It then asserts three things:
- the API returns exactly *plastic*, *metal* and *paper_cardboard*;
- the overlay draws one box per object and there is one card per object;
- history stores `object_count = 3`.

| Object | Production result |
|---|---|
| PET bottle | plastic 0.63 (query "a plastic bottle") |
| Coca-Cola can | metal 0.95 ("an aluminium soda can") |
| Crumpled paper | paper & cardboard 0.66 ("crumpled paper") |

On the Vercel Hobby function (1 vCPU), detection took **10.4–10.5 s**, and the whole upload-to-result step took about 16.5 s. This is
about 4× the sandbox time. To avoid oversubscribing a CPU quota, the ONNX thread count now follows the container's cgroup quota
(`app/ml/runtime.py`, override with `INFERENCE_THREADS`).

![production overlay](../../e2e/results/latest/objects-overlay.png)

## Limitations

- **Small objects** (an AA battery at about 1% of the frame) can be missed.
- **Non-waste objects** of a waste-like material, such as kitchen steel containers, can be reported.
- **Plastic vs glass bottles** is still the hardest distinction.
- **Latency.** Detection adds about 2.5 s on 2 CPU threads and about 10 s on the Vercel Hobby function. Turn it off with `DETECTION_ENABLED=false` when speed matters more than the per-object view.
- **Scope.** Detection only says *what* is in the photo; whether an object is actually discarded is the user's call. The UI asks users to check each item.
