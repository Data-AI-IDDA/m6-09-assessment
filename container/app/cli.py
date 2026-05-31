import argparse
import csv
import json
import sys
from pathlib import Path

from app.detector import CatDetector

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
INPUT_ROOT = Path("/data/input")
OUTPUT_DIR = Path("/data/output")
OUTPUT_CSV = OUTPUT_DIR / "predictions.csv"
STUDENT_JSON = Path("/app/STUDENT.json")
FIELDNAMES = [
    "image_path",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "confidence",
    "class",
]


def cmd_info() -> None:
    with STUDENT_JSON.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    json.dump(data, sys.stdout)
    sys.stdout.write("\n")


def iter_images(root: Path):
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path.relative_to(root).as_posix(), path


def cmd_predict() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = CatDetector()
    rows = []

    for rel_path, abs_path in iter_images(INPUT_ROOT):
        detections = detector.predict(str(abs_path))
        if detections:
            for det in detections:
                rows.append(
                    {
                        "image_path": rel_path,
                        "xmin": det["xmin"],
                        "ymin": det["ymin"],
                        "xmax": det["xmax"],
                        "ymax": det["ymax"],
                        "confidence": det["confidence"],
                        "class": det["class"],
                    }
                )
        else:
            rows.append(
                {
                    "image_path": rel_path,
                    "xmin": "",
                    "ymin": "",
                    "xmax": "",
                    "ymax": "",
                    "confidence": "",
                    "class": "",
                }
            )

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cat Detection v2 CLI")
    parser.add_argument("command", choices=["info", "predict"])
    args = parser.parse_args()

    if args.command == "info":
        cmd_info()
    else:
        cmd_predict()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
