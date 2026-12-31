from pathlib import Path
import math

import cv2
import numpy as np


IMAGES_DIR = Path("dataset/real_v1/images")
OUTPUT_PATH = Path("results/contact_sheet.jpg")

THUMB_WIDTH = 220
THUMB_HEIGHT = 160
COLUMNS = 4
LABEL_HEIGHT = 28


image_paths = sorted(
    [
        path for path in IMAGES_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]
)

if not image_paths:
    raise RuntimeError("No images found.")

rows = math.ceil(len(image_paths) / COLUMNS)

cell_width = THUMB_WIDTH
cell_height = THUMB_HEIGHT + LABEL_HEIGHT

sheet = np.full(
    (
        rows * cell_height,
        COLUMNS * cell_width,
        3
    ),
    255,
    dtype=np.uint8
)


for index, image_path in enumerate(image_paths):
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path.name)
        continue

    height, width = image.shape[:2]

    scale = min(
        THUMB_WIDTH / width,
        THUMB_HEIGHT / height
    )

    resized_width = int(width * scale)
    resized_height = int(height * scale)

    resized = cv2.resize(
        image,
        (resized_width, resized_height)
    )

    row = index // COLUMNS
    column = index % COLUMNS

    x_start = column * cell_width
    y_start = row * cell_height

    x_offset = x_start + (THUMB_WIDTH - resized_width) // 2
    y_offset = y_start + (THUMB_HEIGHT - resized_height) // 2

    sheet[
        y_offset:y_offset + resized_height,
        x_offset:x_offset + resized_width
    ] = resized

    short_name = image_path.stem[:20]

    cv2.putText(
        sheet,
        short_name,
        (x_start + 5, y_start + THUMB_HEIGHT + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )


OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(OUTPUT_PATH), sheet)

print("Images included:", len(image_paths))
print("Contact sheet saved to:", OUTPUT_PATH)