"""
detector.py — CatDetector wraps the ONNX model for inference.

YOLO26 end-to-end (NMS-free) ONNX output shape: (1, 300, 6)
Each detection row: [x1, y1, x2, y2, score, class_id]
Coordinates are in *letterboxed input space* (640×640) — we unpad them back
to original-image pixel coordinates before returning.
"""

import numpy as np
import onnxruntime as ort
from PIL import Image


class CatDetector:
    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 640,
        conf: float = 0.25,
        class_names: tuple = ("cat",),
    ):
        self.imgsz = imgsz
        self.conf = conf
        self.class_names = class_names

        self.session = ort.InferenceSession(
            onnx_path,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Confirm output shape at load time so errors surface early
        out_shape = self.session.get_outputs()[0].shape
        print(f"[CatDetector] loaded — input={self.session.get_inputs()[0].shape}  output={out_shape}")

    # ── public API ────────────────────────────────────────────────────────────

    def predict(self, image_path: str) -> list[dict]:
        """
        Run inference on a single image.

        Returns a list of dicts, each with keys:
            xmin, ymin, xmax, ymax  — absolute pixel coords in original image
            confidence              — float in [0, 1]
            class                   — class name string (e.g. "cat")

        Returns an empty list if no detections above self.conf.
        """
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size

        arr, scale, (pad_x, pad_y) = self._letterbox(img, self.imgsz)
        # HWC → CHW, add batch dim: (1, 3, imgsz, imgsz)
        x = (arr / 255.0).transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

        raw = self.session.run([self.output_name], {self.input_name: x})[0]
        # raw shape: (1, 300, 6)  — squeeze batch dim
        detections = raw[0]  # (300, 6)

        results = []
        for x1, y1, x2, y2, score, cls_id in detections:
            if float(score) < self.conf:
                continue

            # Map letterbox-space coords back to original image pixels
            x1 = (float(x1) - pad_x) / scale
            y1 = (float(y1) - pad_y) / scale
            x2 = (float(x2) - pad_x) / scale
            y2 = (float(y2) - pad_y) / scale

            # Clip to image bounds
            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))

            cls_idx = int(cls_id)
            cls_name = (
                self.class_names[cls_idx]
                if cls_idx < len(self.class_names)
                else str(cls_idx)
            )

            results.append({
                "xmin":       round(x1, 2),
                "ymin":       round(y1, 2),
                "xmax":       round(x2, 2),
                "ymax":       round(y2, 2),
                "confidence": round(float(score), 4),
                "class":      cls_name,
            })

        return results

    # ── internal helpers ──────────────────────────────────────────────────────

    def _letterbox(self, img: Image.Image, target: int):
        """
        Resize image preserving aspect ratio, then pad to (target × target)
        with grey (114, 114, 114) borders.

        Returns:
            arr     — numpy uint8 array (target, target, 3)
            scale   — float, resize factor applied to original
            (pad_x, pad_y) — int pixels of left / top padding
        """
        w, h = img.size
        scale = min(target / w, target / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        img_r = img.resize((new_w, new_h), Image.BILINEAR)

        canvas = Image.new("RGB", (target, target), (114, 114, 114))
        pad_x = (target - new_w) // 2
        pad_y = (target - new_h) // 2
        canvas.paste(img_r, (pad_x, pad_y))

        return np.array(canvas, dtype=np.float32), scale, (pad_x, pad_y)
