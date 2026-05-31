import sys
import os
import json
import csv
from pathlib import Path
from detector import CatDetector

def run_info():
    student_json_path = Path("/app/STUDENT.json")
    if student_json_path.exists():
        with open(student_json_path, "r") as f:
            data = json.load(f)
            print(json.dumps(data, indent=2))
    else:
        print(json.dumps({"error": "STUDENT.json target missing"}, indent=2))
    sys.exit(0)

def run_predict():
    input_dir = Path("/data/input")
    output_dir = Path("/data/output")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "predictions.csv"

    # Initialize ONNX runtime engine
    detector = CatDetector(onnx_path="/app/models/best.onnx")

    valid_extensions = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    
    with open(output_csv, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"])

        # Scan across all target subdirectories
        image_files = [p for p in input_dir.rglob("*") if p.suffix in valid_extensions]

        if not image_files:
            sys.exit(0)

        for img_path in image_files:
            # Generate forward-slash structured path relative to input root mount
            relative_path = img_path.relative_to(input_dir).as_posix()
            
            try:
                detections = detector.predict(str(img_path))
                if not detections:
                    writer.writerow([relative_path, "", "", "", "", "", ""])
                else:
                    for det in detections:
                        writer.writerow([
                            relative_path,
                            f"{det['xmin']:.1f}",
                            f"{det['ymin']:.1f}",
                            f"{det['xmax']:.1f}",
                            f"{det['ymax']:.1f}",
                            f"{det['confidence']:.2f}",
                            det["class"]
                        ])
            except Exception as e:
                # Fallback safeguard row for file corruptions
                writer.writerow([relative_path, "", "", "", "", "", ""])

    sys.exit(0)

def main():
    if len(sys.argv) < 2:
        print("Usage: python cli.py [info|predict]")
        sys.exit(1)

    command = sys.argv[1]
    if command == "info":
        run_info()
    elif command == "predict":
        run_predict()
    else:
        print(f"Unknown subcommand: {command}")
        sys.exit(1)

if __name__ == "__main__":
    main()