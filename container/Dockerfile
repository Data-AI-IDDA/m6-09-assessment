FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer-cached unless requirements.txt changes)
COPY container/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code, model, and student identity file
COPY container/app /app/app
COPY container/models /app/models
COPY container/Ayxan-Muxtar.json /app/STUDENT.json

# Sanity check — fail fast at build time if model is missing
RUN python -c "import onnxruntime; s=onnxruntime.InferenceSession('/app/models/best.onnx'); print('✅ ONNX model loaded OK:', s.get_inputs()[0].shape)"

ENTRYPOINT ["python", "/app/app/cli.py"]
