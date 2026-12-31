"""Evaluate exact object counts against YOLO annotations."""

import argparse
from pathlib import Path
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--images", required=True)
parser.add_argument("--labels", required=True)
parser.add_argument("--confidence", type=float, default=0.25)
args = parser.parse_args()

model = YOLO(args.model)
images = Path(args.images)
labels = Path(args.labels)

image_paths = sorted(
    p for p in images.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not image_paths:
    raise RuntimeError("No test images found.")

passed = 0

for image_path in image_paths:
    label_path = labels / f"{image_path.stem}.txt"

    if not label_path.exists():
        raise FileNotFoundError(label_path)

    expected = len([
        line for line in label_path.read_text().splitlines()
        if line.strip()
    ])

    results = model(
        str(image_path),
        conf=args.confidence,
        verbose=False
    )

    detected = len(results[0].boxes)
    success = detected == expected
    passed += int(success)

    print(
        f"{image_path.name} | "
        f"Expected: {expected} | "
        f"Detected: {detected} | "
        f"{'PASS' if success else 'FAIL'}"
    )

print(f"Passed: {passed}/{len(image_paths)}")
print(f"Exact-count accuracy: {passed / len(image_paths):.1%}")
