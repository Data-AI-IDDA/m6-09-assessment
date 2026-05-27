import sys
import os
import json
import csv
from pathlib import Path
from detector import CatDetector

ONNX_PATH = "/app/models/best.onnx"
STUDENT_PATH = "/app/STUDENT.json"
INPUT_DIR = "/data/input"
OUTPUT_DIR = "/data/output"

def cmd_info():
    with open(STUDENT_PATH, "r") as f:
        print(f.read())

def cmd_predict():
    detector = CatDetector(ONNX_PATH)
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    image_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        image_files.extend(input_path.rglob(ext))

    csv_path = output_path / "predictions.csv"
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"])

        for img_file in sorted(image_files):
            rel_path = img_file.relative_to(input_path).as_posix()
            detections = detector.predict(str(img_file))

            if not detections:
                writer.writerow([rel_path, "", "", "", "", "", ""])
            else:
                for det in detections:
                    writer.writerow([
                        rel_path,
                        det["xmin"], det["ymin"],
                        det["xmax"], det["ymax"],
                        det["confidence"], det["class"]
                    ])

    print(f"Predictions saved to {csv_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cli.py [info|predict]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "info":
        cmd_info()
    elif cmd == "predict":
        cmd_predict()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)