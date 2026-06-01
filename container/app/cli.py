import sys
import json
import csv
import os
from pathlib import Path
from detector import CatDetector

ONNX_PATH = "/app/models/best.onnx"
STUDENT_PATH = "/app/STUDENT.json"
INPUT_DIR = "/data/input"
OUTPUT_DIR = "/data/output"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def cmd_info():
    with open(STUDENT_PATH) as f:
        print(f.read())


def cmd_predict():
    detector = CatDetector(ONNX_PATH)
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    image_files = [
        p for p in input_path.rglob("*")
        if p.suffix.lower() in IMAGE_EXTS
    ]

    rows = []
    for img_path in sorted(image_files):
        rel_path = img_path.relative_to(input_path).as_posix()
        try:
            detections = detector.predict(str(img_path))
            if detections:
                for d in detections:
                    rows.append([
                        rel_path,
                        d["xmin"], d["ymin"],
                        d["xmax"], d["ymax"],
                        d["confidence"], d["class"]
                    ])
            else:
                rows.append([rel_path, "", "", "", "", "", ""])
        except Exception as e:
            print(f"Warning: failed on {rel_path}: {e}", file=sys.stderr)
            rows.append([rel_path, "", "", "", "", "", ""])

    csv_path = output_path / "predictions.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"])
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: cli.py [info|predict]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "info":
        cmd_info()
    elif cmd == "predict":
        cmd_predict()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)