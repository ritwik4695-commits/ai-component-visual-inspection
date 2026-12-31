from pathlib import Path
from ultralytics import YOLO


MODEL_PATH = "runs/detect/real_v1_train/weights/best.pt"

VAL_IMAGES = Path("dataset/real_v1/split/images/val")
VAL_LABELS = Path("dataset/real_v1/split/labels/val")

THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
]


model = YOLO(MODEL_PATH)


image_paths = sorted([
    path for path in VAL_IMAGES.iterdir()
    if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
])


print()
print("----- CONFIDENCE THRESHOLD TEST -----")
print("Validation images:", len(image_paths))
print()


for threshold in THRESHOLDS:

    passed = 0
    failed = 0

    for image_path in image_paths:

        # -------------------------------------
        # Determine expected count from labels
        # -------------------------------------

        label_path = (
            VAL_LABELS /
            f"{image_path.stem}.txt"
        )

        if label_path.exists():

            lines = [
                line
                for line in label_path.read_text().splitlines()
                if line.strip()
            ]

            expected_count = len(lines)

        else:
            expected_count = 0


        # -------------------------------------
        # Run YOLO
        # -------------------------------------

        results = model(
            str(image_path),
            conf=threshold,
            verbose=False
        )

        detected_count = len(results[0].boxes)


        # -------------------------------------
        # Count application PASS / FAIL
        # -------------------------------------

        if detected_count == expected_count:
            passed += 1
        else:
            failed += 1


    accuracy = (
        passed / len(image_paths)
        if image_paths
        else 0
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"PASS {passed}/{len(image_paths)} | "
        f"FAIL {failed} | "
        f"Exact-count accuracy {accuracy:.1%}"
    )