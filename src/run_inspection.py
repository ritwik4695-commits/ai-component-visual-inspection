import csv
import sys
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "runs/detect/real_v1_train/weights/best.pt"

CONFIDENCE_THRESHOLD = 0.25

LOG_PATH = Path("results/inspection_log.csv")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR = Path("results/annotated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Read command-line arguments
# -----------------------------

if len(sys.argv) != 3:
    print("Usage:")
    print('python src\\run_inspection.py "path\\to\\image.jpg" expected_count')
    sys.exit(1)

IMAGE_PATH = sys.argv[1]

try:
    EXPECTED_COUNT = int(sys.argv[2])
except ValueError:
    print("Error: expected_count must be a whole number.")
    sys.exit(1)


# -----------------------------
# Check that the image exists
# -----------------------------

if not Path(IMAGE_PATH).exists():
    print("Error: Image file not found.")
    print("Image path:", IMAGE_PATH)
    sys.exit(1)


# -----------------------------
# Load model
# -----------------------------

model = YOLO(MODEL_PATH)


# -----------------------------
# Run inference
# -----------------------------

results = model(
    IMAGE_PATH,
    conf=CONFIDENCE_THRESHOLD,
)

detected_count = len(results[0].boxes)

confidences = results[0].boxes.conf.tolist()

max_confidence = max(confidences) if confidences else 0.0


# -----------------------------
# Inspection decision
# -----------------------------

if detected_count == 0:
    inspection_result = "FAIL"
    reason = "No reliable welded-nut detection."

elif detected_count < EXPECTED_COUNT:
    inspection_result = "FAIL"
    reason = "Missing welded nut."

elif detected_count > EXPECTED_COUNT:
    inspection_result = "FAIL"
    reason = "Unexpected extra detections."

else:
    inspection_result = "PASS"
    reason = "Expected number of welded nuts detected."


# -----------------------------
# Create annotated image
# -----------------------------

annotated_image = results[0].plot()

status_text = (
    f"{inspection_result} | "
    f"Detected: {detected_count} | "
    f"Expected: {EXPECTED_COUNT}"
)

if inspection_result == "PASS":
    status_color = (0, 255, 0)
else:
    status_color = (0, 0, 255)

cv2.putText(
    annotated_image,
    status_text,
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    status_color,
    2,
)

output_filename = (
    f"{Path(IMAGE_PATH).stem}_inspection.jpg"
)

output_path = OUTPUT_DIR / output_filename

cv2.imwrite(
    str(output_path),
    annotated_image,
)


# -----------------------------
# Save inspection result to CSV
# -----------------------------

file_exists = LOG_PATH.exists()

with open(LOG_PATH, mode="a", newline="") as log_file:
    writer = csv.writer(log_file)

    if not file_exists:
        writer.writerow([
            "timestamp",
            "image",
            "expected_count",
            "detected_count",
            "max_confidence",
            "inspection_result",
            "reason",
            "annotated_image",
        ])

    writer.writerow([
        datetime.now().isoformat(timespec="seconds"),
        IMAGE_PATH,
        EXPECTED_COUNT,
        detected_count,
        round(max_confidence, 3),
        inspection_result,
        reason,
        str(output_path),
    ])


# -----------------------------
# Display inspection summary
# -----------------------------

print()
print("----- INSPECTION SUMMARY -----")
print("Image:", IMAGE_PATH)
print("Confidence Threshold:", CONFIDENCE_THRESHOLD)
print("Detected Count:", detected_count)
print("Expected Count:", EXPECTED_COUNT)
print(f"Max Confidence: {max_confidence:.3f}")
print("Inspection Result:", inspection_result)
print("Reason:", reason)
print("Inspection logged to:", LOG_PATH)
print("Annotated image saved to:", output_path)