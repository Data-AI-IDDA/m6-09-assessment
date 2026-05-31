import os
from pathlib import Path
import random

# Get the absolute path to the data directory
# Current working directory is D:\.ironhack\.assessment
base_path = Path("m6-04-assessment/data/DATA_CLEAN").absolute()
images_path = base_path / "images"
image_files = sorted(list(images_path.glob("*.jpg")))

print(f"Found {len(image_files)} images at {images_path}")

random.seed(42)
random.shuffle(image_files)

train_split = int(0.7 * len(image_files))
val_split = int(0.15 * len(image_files))

train_imgs = image_files[:train_split]
val_imgs = image_files[train_split:train_split + val_split]
test_imgs = image_files[train_split + val_split:]

def write_split(imgs, filename):
    with open(base_path / filename, 'w', encoding='utf-8') as f:
        for img in imgs:
            # Use forward slashes for cross-platform compatibility in YOLO
            f.write(img.absolute().as_posix() + '\n')

write_split(train_imgs, 'train_v2.txt')
write_split(val_imgs, 'val_v2.txt')
write_split(test_imgs, 'test_v2.txt')

print(f"Generated train_v2.txt ({len(train_imgs)}), val_v2.txt ({len(val_imgs)}), test_v2.txt ({len(test_imgs)}) at {base_path}")
