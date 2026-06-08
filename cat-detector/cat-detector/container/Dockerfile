# =============================================================================
# Cat Detector — inference container
# =============================================================================
#
# Build (from the repo root — the dot is the build context):
#   docker build -t <hub-user>/cat-detector:final -f container/Dockerfile .
#
# Test locally:
#   docker run --rm <hub-user>/cat-detector:final info
#
#   docker run --rm \
#     -v /absolute/path/to/holdout:/data/input:ro \
#     -v /absolute/path/to/results:/data/output \
#     <hub-user>/cat-detector:final predict
#
# NOTE: container/models/best.onnx must be present BEFORE building the image.
#       Copy it there from the notebook: shutil.copy(onnx_path, "container/models/best.onnx")
# =============================================================================

FROM python:3.11-slim

LABEL description="YOLO26 cat detector — ONNX CPU inference container"

WORKDIR /app

# --- Python dependencies (CPU-only onnxruntime; no ultralytics needed) ------
COPY container/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# --- Application code --------------------------------------------------------
COPY container/app     /app/app
COPY container/models  /app/models
COPY container/STUDENT.json /app/STUDENT.json

# --- Smoke-test: verify model loads and student record is valid --------------
RUN python - << 'EOF'
import json, sys
from pathlib import Path

m = Path("/app/models/best.onnx")
if not m.exists():
    print("ERROR: best.onnx not found. Copy your exported model to container/models/best.onnx before building.", file=sys.stderr)
    sys.exit(1)

import onnxruntime as ort
sess = ort.InferenceSession(str(m), providers=["CPUExecutionProvider"])
in_shape  = sess.get_inputs()[0].shape
out_shape = sess.get_outputs()[0].shape
print(f"  model  : {m.stat().st_size // 1024} KB")
print(f"  input  : {in_shape}")
print(f"  output : {out_shape}")

info = json.load(open("/app/STUDENT.json"))
print(f"  student: {info['first_name']} {info['last_name']}")
print("smoke-test PASSED")
EOF

ENTRYPOINT ["python", "/app/app/cli.py"]
