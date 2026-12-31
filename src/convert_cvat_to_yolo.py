import xml.etree.ElementTree as ET
from pathlib import Path


# -----------------------------
# Paths
# -----------------------------

XML_PATH = Path("dataset/real_v1/yolo_export/annotations.xml")
IMAGES_DIR = Path("dataset/real_v1/images")
LABELS_DIR = Path("dataset/real_v1/labels")

LABELS_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# YOLO class mapping
# -----------------------------

CLASS_MAP = {
    "welded_nut": 0
}


# -----------------------------
# Read CVAT XML
# -----------------------------

tree = ET.parse(XML_PATH)
root = tree.getroot()

converted_images = 0
total_boxes = 0
missing_images = []
unknown_labels = set()


# -----------------------------
# Convert each image
# -----------------------------

for image in root.findall("image"):

    image_name = image.get("name")
    image_width = float(image.get("width"))
    image_height = float(image.get("height"))

    image_path = IMAGES_DIR / image_name

    if not image_path.exists():
        missing_images.append(image_name)
        continue

    label_file = LABELS_DIR / f"{Path(image_name).stem}.txt"

    yolo_lines = []

    for box in image.findall("box"):

        label_name = box.get("label")

        if label_name not in CLASS_MAP:
            unknown_labels.add(label_name)
            continue

        class_id = CLASS_MAP[label_name]

        xtl = float(box.get("xtl"))
        ytl = float(box.get("ytl"))
        xbr = float(box.get("xbr"))
        ybr = float(box.get("ybr"))

        # Convert CVAT coordinates to YOLO format
        x_center = ((xtl + xbr) / 2) / image_width
        y_center = ((ytl + ybr) / 2) / image_height

        box_width = (xbr - xtl) / image_width
        box_height = (ybr - ytl) / image_height

        yolo_lines.append(
            f"{class_id} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{box_width:.6f} "
            f"{box_height:.6f}"
        )

        total_boxes += 1

    # An image with no welded nuts gets an empty .txt file.
    label_file.write_text(
        "\n".join(yolo_lines),
        encoding="utf-8"
    )

    converted_images += 1


# -----------------------------
# Summary
# -----------------------------

print()
print("----- CVAT TO YOLO CONVERSION -----")
print("Images converted:", converted_images)
print("Bounding boxes converted:", total_boxes)
print("Label folder:", LABELS_DIR)

if missing_images:
    print()
    print("Images referenced by CVAT but missing locally:")
    for name in missing_images:
        print(" -", name)

if unknown_labels:
    print()
    print("Unknown labels skipped:")
    for label in unknown_labels:
        print(" -", label)

print()
print("Conversion complete.")