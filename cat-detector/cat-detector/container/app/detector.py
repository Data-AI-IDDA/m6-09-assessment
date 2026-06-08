"""
detector.py — ONNX-based cat detector for YOLO26 end-to-end export.

The YOLO26 NMS-free ONNX output has shape (1, N_max, 6).
Each row is [x1, y1, x2, y2, confidence, class_id] in the letterboxed
input-image space.  This class maps predictions back to the original
image's pixel coordinates before returning them.
"""

import numpy as np
import onnxruntime as ort
from PIL import Image


class CatDetector:
    """
    Load a YOLO26 end-to-end ONNX model once and expose a predict() method
    that returns bounding boxes in the original image's pixel coordinate space.

    Parameters
    ----------
    onnx_path : str
        Path to ``best.onnx``.
    imgsz : int
        The square side length used when the model was exported (default 640).
    conf : float
        Minimum confidence threshold; detections below this are discarded.
    class_names : tuple[str, ...]
        Ordered class names matching the model's training data.yaml.
    """

    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 640,
        conf: float = 0.25,
        class_names: tuple = ("cat",),
    ) -> None:
        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"]
        )
        self.imgsz = imgsz
        self.conf = conf
        self.class_names = class_names
        self.input_name = self.session.get_inputs()[0].name

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _letterbox(
        self, img: Image.Image, size: int
    ):
        """
        Resize *img* to fit within *size* × *size* (aspect-ratio preserved),
        then centre-pad the shorter side with grey (114, 114, 114).

        Returns
        -------
        canvas : PIL.Image
            Square image ready for the network.
        scale : float
            Uniform resize scale applied to width and height.
        pad_x, pad_y : int
            Left and top padding added, in pixels.
        """
        orig_w, orig_h = img.size
        scale = min(size / orig_w, size / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = img.resize((new_w, new_h), Image.BILINEAR)

        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        pad_x = (size - new_w) // 2
        pad_y = (size - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))

        return canvas, scale, pad_x, pad_y

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, image_path: str) -> list:
        """
        Run inference on a single image.

        Parameters
        ----------
        image_path : str
            Path to a JPEG or PNG file.

        Returns
        -------
        list[dict]
            One dict per detected object, with keys:
            - ``xmin``, ``ymin``, ``xmax``, ``ymax`` — absolute pixel
              coordinates in the *original* image (top-left origin).
            - ``confidence`` — float in [0, 1].
            - ``class`` — class name string (e.g. ``"cat"``).

            Empty list if nothing is detected above the confidence threshold.
        """
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size

        # --- Preprocess: letterbox → float32 NCHW tensor in [0, 1] ----------
        canvas, scale, pad_x, pad_y = self._letterbox(img, self.imgsz)
        x = np.asarray(canvas, dtype=np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None, ...]          # HWC → 1CHW

        # --- Inference -------------------------------------------------------
        # YOLO26 end-to-end output: (1, N_max, 6)
        #   columns: [x1, y1, x2, y2, score, class_id]
        raw = self.session.run(None, {self.input_name: x})[0]   # (1, N, 6)
        detections = raw[0]                                       # (N, 6)

        # --- Post-process: filter, un-letterbox, clip ----------------------
        results = []
        for row in detections:
            x1, y1, x2, y2, score, cls = float(row[0]), float(row[1]), \
                                          float(row[2]), float(row[3]), \
                                          float(row[4]), int(row[5])

            if score < self.conf:
                continue

            # Undo letterbox padding and scale to get original-image pixels
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale

            # Clip to image bounds
            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))

            class_name = self.class_names[cls] if cls < len(self.class_names) else str(cls)

            results.append(
                {
                    "xmin":       x1,
                    "ymin":       y1,
                    "xmax":       x2,
                    "ymax":       y2,
                    "confidence": score,
                    "class":      class_name,
                }
            )

        return results
