import numpy as np
import onnxruntime as ort
from PIL import Image

class CatDetector:
    def __init__(self, onnx_path, imgsz=640, conf=0.25, class_names=("cat",)):
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.imgsz = imgsz
        self.conf = conf
        self.class_names = class_names
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, img, new_shape=(640, 640)):
        # Resize and pad image while meeting stride-multiple constraints
        shape = img.size  # current shape [width, height]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute padding
        new_unpad = int(round(shape[0] * r)), int(round(shape[1] * r))
        dw, dh = new_shape[0] - new_unpad[0], new_shape[1] - new_unpad[1]  # wh padding

        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape != new_unpad:  # resize
            img = img.resize(new_unpad, Image.BILINEAR)
        
        # Create a new image with padding
        new_img = Image.new("RGB", new_shape, (114, 114, 114))
        new_img.paste(img, (int(round(dw)), int(round(dh))))
        
        return new_img, r, (dw, dh)

    def predict(self, image_path: str) -> list[dict]:
        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size

        # letterbox to (imgsz, imgsz), preserve aspect ratio with padding
        # remember scale + pad so we can map predictions back to original pixels
        x_img, scale, (pad_x, pad_y) = self._letterbox(img, (self.imgsz, self.imgsz))
        x = (np.array(x_img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        out = self.session.run(None, {self.input_name: x})[0]  # YOLO26 e2e: (1, 300, 6)
        out = out[0]  # (300, 6) -> [x1, y1, x2, y2, score, class]

        results = []
        for x1, y1, x2, y2, score, cls in out:
            if score < self.conf:
                continue
            # undo letterbox (input-space pixels -> original-image pixels)
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale
            # clip to image bounds
            x1 = max(0.0, min(orig_w, x1))
            y1 = max(0.0, min(orig_h, y1))
            x2 = max(0.0, min(orig_w, x2))
            y2 = max(0.0, min(orig_h, y2))
            
            results.append({
                "xmin": float(x1), "ymin": float(y1),
                "xmax": float(x2), "ymax": float(y2),
                "confidence": float(score),
                "class": self.class_names[int(cls)],
            })
        return results
