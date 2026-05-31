import sys
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class CatDetector:
    def __init__(
        self,
        onnx_path="/app/models/best.onnx",
        imgsz=640,
        conf=0.25,
        class_names=("cat",),
    ):
        self.imgsz = imgsz
        self.conf = conf
        self.class_names = class_names
        self.session = None
        self.input_name = None

        path = Path(onnx_path)
        if not path.is_file():
            print(f"Warning: ONNX model not found at {onnx_path}", file=sys.stderr)
            return

        if ort is None:
            print("Warning: onnxruntime is not installed", file=sys.stderr)
            return

        try:
            self.session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception as exc:
            print(f"Warning: failed to load ONNX model: {exc}", file=sys.stderr)
            self.session = None

    def _letterbox(self, img: Image.Image, size: int):
        orig_w, orig_h = img.size
        scale = min(size / orig_w, size / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        resized = img.resize((new_w, new_h), Image.BILINEAR)

        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2

        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(resized, (pad_x, pad_y))
        return canvas, scale, (pad_x, pad_y)

    def predict(self, image_path: str) -> list[dict]:
        if self.session is None:
            return []

        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size

        letterboxed, scale, (pad_x, pad_y) = self._letterbox(img, self.imgsz)
        x = np.array(letterboxed, dtype=np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None, ...]

        out = self.session.run(None, {self.input_name: x})[0]
        if out.ndim == 3:
            out = out[0]

        results = []
        for row in out:
            if len(row) < 6:
                continue
            x1, y1, x2, y2, score, cls = row[:6]
            if float(score) < self.conf:
                continue

            x1 = (float(x1) - pad_x) / scale
            y1 = (float(y1) - pad_y) / scale
            x2 = (float(x2) - pad_x) / scale
            y2 = (float(y2) - pad_y) / scale

            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))

            cls_idx = int(cls)
            if 0 <= cls_idx < len(self.class_names):
                cls_name = self.class_names[cls_idx]
            else:
                cls_name = str(cls_idx)

            results.append(
                {
                    "xmin": x1,
                    "ymin": y1,
                    "xmax": x2,
                    "ymax": y2,
                    "confidence": float(score),
                    "class": cls_name,
                }
            )
        return results
