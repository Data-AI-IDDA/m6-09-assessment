import sys
import os
import json
import argparse
import csv
from pathlib import Path
from detector import CatDetector

def info():
    student_path = Path("/app/STUDENT.json")
    if not student_path.exists():
        student_path = Path("container/STUDENT.json") # local testing
    
    with open(student_path, "r") as f:
        print(f.read())

def predict():
    input_dir = Path("/data/input")
    output_path = Path("/data/output/predictions.csv")
    onnx_path = Path("/app/models/best.onnx")
    
    if not onnx_path.exists():
        onnx_path = Path("container/models/best.onnx") # local testing
    
    if not input_dir.exists():
        print(f"Error: input directory {input_dir} not found.")
        sys.exit(1)
        
    detector = CatDetector(str(onnx_path))
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    image_extensions = (".jpg", ".jpeg", ".png")
    
    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # Walk input directory
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(image_extensions):
                    abs_path = Path(root) / file
                    rel_path = abs_path.relative_to(input_dir).as_posix()
                    
                    try:
                        results = detector.predict(str(abs_path))
                        
                        if not results:
                            writer.writerow({
                                "image_path": rel_path,
                                "xmin": "", "ymin": "", "xmax": "", "ymax": "",
                                "confidence": "", "class": ""
                            })
                        else:
                            for res in results:
                                writer.writerow({
                                    "image_path": rel_path,
                                    "xmin": res["xmin"],
                                    "ymin": res["ymin"],
                                    "xmax": res["xmax"],
                                    "ymax": res["ymax"],
                                    "confidence": res["confidence"],
                                    "class": res["class"]
                                })
                    except Exception as e:
                        print(f"Error processing {rel_path}: {e}")
                        writer.writerow({
                            "image_path": rel_path,
                            "xmin": "", "ymin": "", "xmax": "", "ymax": "",
                            "confidence": "", "class": ""
                        })

def main():
    parser = argparse.ArgumentParser(description="Cat Detector CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    subparsers.add_parser("info", help="Print student info")
    subparsers.add_parser("predict", help="Run inference on /data/input and write to /data/output/predictions.csv")
    
    args = parser.parse_args()
    
    if args.command == "info":
        info()
    elif args.command == "predict":
        predict()

if __name__ == "__main__":
    main()
