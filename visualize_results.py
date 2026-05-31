import pandas as pd
import cv2
import os
from pathlib import Path

IMAGE_DIR = Path("test_data/input")
CSV_PATH = Path("test_data/output/predictions.csv")
OUTPUT_DIR = Path("test_data/debug_viz")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

if not CSV_PATH.exists():
    print(f"Error: {CSV_PATH} not found. Run the docker predict command first.")
    exit(1)

df = pd.read_csv(CSV_PATH)

print(f"Processing {len(df['image_path'].unique())} images...")

for img_path_rel, group in df.groupby("image_path"):
    img_full_path = IMAGE_DIR / img_path_rel
    if not img_full_path.exists():
        print(f"Skipping {img_path_rel}: Image not found in {IMAGE_DIR}")
        continue

    # Load image
    img = cv2.imread(str(img_full_path))
    if img is None:
        print(f"Error: Could not read image {img_full_path}")
        continue
    
    if not pd.isna(group.iloc[0]["xmin"]) and str(group.iloc[0]["xmin"]).strip() != "":
        for _, row in group.iterrows():
            try:
                xmin, ymin = int(float(row["xmin"])), int(float(row["ymin"]))
                xmax, ymax = int(float(row["xmax"])), int(float(row["ymax"]))
                conf, label = float(row["confidence"]), row["class"]

                # Draw box
                cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)
                # Draw label
                text = f"{label} {conf:.2f}"
                cv2.putText(img, text, (xmin, ymin - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            except (ValueError, TypeError) as e:
                print(f"Skipping a row in {img_path_rel} due to data error: {e}")

    save_path = OUTPUT_DIR / Path(img_path_rel).name
    cv2.imwrite(str(save_path), img)
    print(f"Saved visualization: {save_path}")

print(f"\nFinished! Check the '{OUTPUT_DIR}' folder for results.")
