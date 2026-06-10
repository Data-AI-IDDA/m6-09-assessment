"""
cli.py — Entry point for the cat-detector Docker container.

Subcommands
-----------
info
    Print /app/STUDENT.json to stdout (valid JSON, exit 0).
    Used by the leaderboard runner to register each student's entry.

predict
    Run the ONNX model on every image in /data/input/ and write
    /data/output/predictions.csv (exact schema specified in README).

Usage (inside the container)
-----------------------------
    python /app/app/cli.py info
    python /app/app/cli.py predict
"""

import csv
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure /app/app is on sys.path so `from detector import CatDetector` works
# when the container runs `python /app/app/cli.py` (which puts /app/app at
# sys.path[0] automatically, but being explicit avoids edge-case failures).
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent.resolve()          # /app/app
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from detector import CatDetector                 # /app/app/detector.py

# ---------------------------------------------------------------------------
# Fixed container paths (match the volume mounts in the README)
# ---------------------------------------------------------------------------
STUDENT_JSON = Path("/app/STUDENT.json")
ONNX_MODEL   = Path("/app/models/best.onnx")
INPUT_DIR    = Path("/data/input")
OUTPUT_DIR   = Path("/data/output")
OUTPUT_CSV   = OUTPUT_DIR / "predictions.csv"

IMG_EXTS     = frozenset({".jpg", ".jpeg", ".png"})


# ---------------------------------------------------------------------------
# Subcommand: info
# ---------------------------------------------------------------------------

def cmd_info() -> None:
    """Print STUDENT.json to stdout and exit 0."""
    try:
        with open(STUDENT_JSON, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        print(json.dumps(data, indent=2, ensure_ascii=False))
        sys.exit(0)
    except FileNotFoundError:
        print(f"ERROR: {STUDENT_JSON} not found inside the container.",
              file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Subcommand: predict
# ---------------------------------------------------------------------------

def cmd_predict() -> None:
    """
    Detect cats in all images under /data/input/ and write predictions.csv.

    Output schema (UTF-8, with header):
        image_path,xmin,ymin,xmax,ymax,confidence,class

    - image_path: relative to /data/input/, forward slashes, preserves subdirs.
    - xmin/ymin/xmax/ymax: absolute pixel coords in the original image.
    - confidence: float in [0, 1].
    - class: class name string (e.g. "cat").
    - Images with no detections get one row with bbox fields empty:
        img.jpg,,,,,,
    """
    # --- Validate model ------------------------------------------------------
    if not ONNX_MODEL.exists():
        print(f"ERROR: ONNX model not found at {ONNX_MODEL}", file=sys.stderr)
        sys.exit(1)

    # --- Load detector (once) ------------------------------------------------
    detector = CatDetector(str(ONNX_MODEL))

    # --- Collect image files -------------------------------------------------
    image_files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.suffix.lower() in IMG_EXTS
    )

    if not image_files:
        print(f"WARNING: no images (.jpg/.jpeg/.png) found under {INPUT_DIR}",
              file=sys.stderr)

    # --- Write predictions.csv -----------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_ok  = 0
    n_err = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["image_path", "xmin", "ymin", "xmax", "ymax", "confidence", "class"]
        )

        for img_path in image_files:
            # Relative path from input root, always forward slashes
            rel_str = img_path.relative_to(INPUT_DIR).as_posix()

            try:
                dets = detector.predict(str(img_path))
                n_ok += 1
            except Exception as exc:
                print(f"WARNING: skipped {rel_str} — {exc}", file=sys.stderr)
                dets = []
                n_err += 1

            if not dets:
                # No detections: one row, bbox fields empty
                writer.writerow([rel_str, "", "", "", "", "", ""])
            else:
                for d in dets:
                    writer.writerow([
                        rel_str,
                        f"{d['xmin']:.2f}",
                        f"{d['ymin']:.2f}",
                        f"{d['xmax']:.2f}",
                        f"{d['ymax']:.2f}",
                        f"{d['confidence']:.4f}",
                        d["class"],
                    ])

    print(
        f"predict: {n_ok} images processed, {n_err} errors. "
        f"Output → {OUTPUT_CSV}",
        file=sys.stderr,
    )
    sys.exit(0)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python cli.py [info | predict]", file=sys.stderr)
        sys.exit(1)

    cmd = sys.argv[1].strip().lower()

    if cmd == "info":
        cmd_info()
    elif cmd == "predict":
        cmd_predict()
    else:
        print(
            f"ERROR: unknown subcommand '{cmd}'. Valid: info | predict",
            file=sys.stderr,
        )
        sys.exit(1)
