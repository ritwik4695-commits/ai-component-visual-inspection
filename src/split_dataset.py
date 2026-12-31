"""Split image-label pairs using a group-aware CSV manifest."""

import argparse
import csv
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--images", required=True)
parser.add_argument("--labels", required=True)
parser.add_argument("--manifest", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

images = Path(args.images)
labels = Path(args.labels)
output = Path(args.output)

if output.exists():
    raise FileExistsError(
        "Choose a new output directory."
    )

with open(args.manifest, encoding="utf-8-sig", newline="") as f:
    records = list(csv.DictReader(f))

if not records:
    raise ValueError("The manifest is empty.")

groups = {}
seen = set()
counts = {"train": 0, "val": 0, "test": 0}

for row in records:
    filename = row["filename"]
    group = row["group"].strip()
    split = row["split"].strip()

    if Path(filename).name != filename:
        raise ValueError("Use filenames without directory paths.")

    if not group or split not in counts:
        raise ValueError(f"Invalid manifest row: {row}")

    if filename in seen:
        raise ValueError(f"Duplicate filename: {filename}")

    seen.add(filename)

    if group in groups and groups[group] != split:
        raise ValueError(f"Group leakage detected: {group}")

    groups[group] = split

    label = labels / f"{Path(filename).stem}.txt"

    if not (images / filename).is_file() or not label.is_file():
        raise FileNotFoundError(filename)

for row in records:
    filename = row["filename"]
    split = row["split"].strip()

    image_dir = output / "images" / split
    label_dir = output / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(images / filename, image_dir / filename)

    label = f"{Path(filename).stem}.txt"
    shutil.copy2(labels / label, label_dir / label)

    counts[split] += 1

for split, count in counts.items():
    print(f"{split}: {count} images")
