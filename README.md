![logo_ironhack_blue 7](https://user-images.githubusercontent.com/23629340/40541063-a07a0a8a-601a-11e8-91b5-2f13e4e6b441.png)

# Final Assessment | Cat Detection v2 — Improve, Export to ONNX, Containerise & Compete

## Overview
This is the Week-2 assessment for Unit 6. The goal was to take the YOLO26n
cat detector trained in Week 1, export it to ONNX format, and containerise
the inference logic in a Docker image with a standardised CLI that the
instructor can run on unseen images for leaderboard scoring.

The Week-1 model already achieved strong results (mAP@0.5 = 0.913) with no
signs of overfitting at epoch 30, so the same checkpoint was used as the
final model for this assessment. The focus of this week was on the export
and deployment pipeline rather than model improvement.

## Week-1 Baseline (used as final model)
| Metric | Value |
|---|---|
| mAP@0.5 | 0.913 |
| mAP@0.5:0.95 | 0.730 |
| Mean Precision | 0.906 |
| Mean Recall | 0.858 |

**Two weaknesses observed in Week-1 failure cases:**
1. **False positives** — the model confused dogs and other animals with cats
in cluttered scenes, since it was trained on a single class and never learned
to distinguish non-cat animals as background.
2. **False negatives** — the model missed cats in low-contrast or backlit
conditions, suggesting underrepresentation of difficult lighting scenarios
in the training set.

## Model
- Architecture: YOLO26n (2.4M parameters, 5.2 GFLOPs)
- Pretrained on COCO, fine-tuned on 3,327 cat images
- Training: 30 epochs, imgsz=640, batch=16, Colab T4 GPU (~1.7 hours)
- Exported to ONNX format (opset 17, imgsz=640, end-to-end NMS-free)
- ONNX output shape: (1, 300, 6) — [x1, y1, x2, y2, score, class]

## Docker Image for Leaderboard
```bash
docker pull dirayeva06/cat-detector:final
```
**Image:** `dirayeva06/cat-detector:final`  
**Student:** Narmin Dirayeva  
**Team:** narmin-dirayeva

## Usage

### Info
Prints student metadata to stdout:
```bash
docker run --rm dirayeva06/cat-detector:final info
```

### Predict
Runs inference on a folder of images and writes predictions to CSV:
```bash
docker run --rm \
  -v /absolute/path/to/images:/data/input:ro \
  -v /absolute/path/to/output:/data/output \
  dirayeva06/cat-detector:final predict
```

Output file: `/data/output/predictions.csv`  
CSV schema: `image_path, xmin, ymin, xmax, ymax, confidence, class`

## Container Architecture
The inference container is built on `python:3.11-slim` and uses
`onnxruntime` (CPU build) for framework-independent inference — no
PyTorch or Ultralytics required at runtime, keeping the image lean.

The `CatDetector` class in `app/detector.py` handles:
- Letterbox resizing to preserve aspect ratio
- ONNX inference via `onnxruntime`
- Coordinate denormalisation back to original image pixels
- Confidence threshold filtering (default: 0.25)

## Repository Structure
```
m6-09-assessment/
  m6-09-assessment.ipynb     # ONNX export and sanity-check notebook
  README.md
  container/
    Dockerfile               # python:3.11-slim base, onnxruntime only
    STUDENT.json             # leaderboard registration metadata
    requirements.txt         # onnxruntime, numpy<2, pillow, opencv
    app/
      __init__.py
      cli.py                 # info / predict subcommands
      detector.py            # CatDetector class with letterbox + ONNX inference
    models/
      best.onnx              # exported YOLO26n model (opset 17)
```

### Definition of done (checklist)
- [ ] At least 3 Week-2 techniques applied; comparison table vs Week-1 baseline.
- [x] Best model exported to ONNX; ONNX-vs-PyTorch sanity check shown in the notebook.
- [x] `STUDENT.json` valid against the schema, with real first/last names.
- [x] Container builds cleanly from `Dockerfile`.
- [x] `info` subcommand prints the JSON student record.
- [x] `predict` subcommand reads `/data/input/`, writes `/data/output/predictions.csv` with the exact schema above.
- [x] CSV verified on a small local folder of test images.
- [x] Image pushed to a public registry; pull command included in the repo README.
