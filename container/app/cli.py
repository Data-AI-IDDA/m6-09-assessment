"""
cli.py — standardised entrypoint for the cat-detector container.

Subcommands
-----------
info
    Prints /app/STUDENT.json to stdout. Used by the leaderboard runner
    to register the student entry.

    docker run --rm <image> info

predict
    Reads images from /data/input/, runs the ONNX model, and writes
    /data/output/predictions.csv with the schema required by the
    leaderboard scoring script.

    docker run --rm \\
      -v /abs/path/to/images:/data/input:ro \\
      -v /abs/path/to/results:/data/output \\
      <image> predict
"""

import csv
import json
import sys
from pathlib import Path

# ── Paths (fixed inside the container) ───────────────────────────────────────
STUDENT_JSON = Path("/app/STUDENT.json")
ONNX_MODEL   = Path("/app/models/best.onnx")
INPUT_DIR    = Path("/data/input")
OUTPUT_DIR   = Path("/data/output")
OUTPUT_CSV   = OUTPUT_DIR / "predictions.csv"

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONF_THRESHOLD = 0.25   # adjust if needed for precision/recall trade-off


# ── Subcommand: info ──────────────────────────────────────────────────────────

def cmd_info():
    """Print STUDENT.json to stdout."""
    if not STUDENT_JSON.exists():
        print(f"ERROR: {STUDENT_JSON} not found", file=sys.stderr)
        sys.exit(1)
    print(STUDENT_JSON.read_text())


# ── Subcommand: predict ───────────────────────────────────────────────────────

def cmd_predict():
    """Run inference on /data/input/ and write /data/output/predictions.csv."""
    if not INPUT_DIR.exists():
        print(f"ERROR: input dir {INPUT_DIR} not mounted", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Import here so 'info' works even without onnxruntime (edge case)
    from app.detector import CatDetector

    detector = CatDetector(
        onnx_path=str(ONNX_MODEL),
        imgsz=640,
        conf=CONF_THRESHOLD,
        class_names=("cat",),
    )

    # Collect all images recursively, sort for determinism
    image_files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.suffix.lower() in IMG_EXTENSIONS
    )

    if not image_files:
        print("WARNING: no images found in /data/input/", file=sys.stderr)

    print(f"[predict] Processing {len(image_files)} image(s)...", file=sys.stderr)

    rows = []
    for img_path in image_files:
        # image_path in CSV = relative to /data/input/, forward slashes
        rel_path = img_path.relative_to(INPUT_DIR).as_posix()

        try:
            dets = detector.predict(str(img_path))
        except Exception as exc:
            print(f"  ERROR on {rel_path}: {exc}", file=sys.stderr)
            dets = []

        if dets:
            for d in dets:
                rows.append({
                    "image_path": rel_path,
                    "xmin":       d["xmin"],
                    "ymin":       d["ymin"],
                    "xmax":       d["xmax"],
                    "ymax":       d["ymax"],
                    "confidence": d["confidence"],
                    "class":      d["class"],
                })
        else:
            # No detection row — all fields except image_path are empty
            rows.append({
                "image_path": rel_path,
                "xmin":       "",
                "ymin":       "",
                "xmax":       "",
                "ymax":       "",
                "confidence": "",
                "class":      "",
            })

        print(f"  {rel_path}: {len(dets)} detection(s)", file=sys.stderr)

    # Write CSV
    fieldnames = ["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[predict] ✅ Written {len(rows)} row(s) to {OUTPUT_CSV}", file=sys.stderr)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: cli.py <info|predict>", file=sys.stderr)
        sys.exit(1)

    cmd = sys.argv[1].lower().strip()

    if cmd == "info":
        cmd_info()
    elif cmd == "predict":
        cmd_predict()
    else:
        print(f"ERROR: unknown command '{cmd}'. Use 'info' or 'predict'.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
