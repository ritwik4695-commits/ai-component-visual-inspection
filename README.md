# AI-Powered Component Visual Inspection System

A computer vision prototype developed by Ritwik Shibu using Python, YOLOv8 and OpenCV to detect, localize and count welded components.

## Project Overview

This project explores the application of artificial intelligence to automated visual inspection and robotic perception.

The system identifies welded nuts, compares detected component counts against expected counts, generates PASS/FAIL decisions, creates annotated images and records inspection results in CSV format.

## Technology Stack

- Python
- Ultralytics YOLOv8n
- OpenCV
- NumPy
- CVAT
- PyTorch
- Git

## Technical Workflow

1. Image collection and annotation
2. CVAT-to-YOLO annotation conversion
3. Group-aware training, validation and test splitting
4. Custom YOLOv8 model training
5. Confidence threshold evaluation
6. Batch inference testing
7. Component count verification
8. Annotated image generation
9. Automated CSV inspection logging

## Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | YOLOv8 Nano |
| Dataset size | 57 images |
| Training images | 40 |
| Validation images | 11 |
| Test images | 6 |
| Epochs | 50 |
| Batch size | 16 |
| Image resolution | 640 x 640 |
| Model parameters | 3,005,843 |

## Evaluation Results

| Metric | Best Validation Epoch | Test Split |
|---|---:|---:|
| Precision | 97.40% | 99.60% |
| Recall | 100% | 100% |
| mAP50 | 99.50% | 99.50% |
| mAP50-95 | 79.81% | 87.30% |

The test evaluation included six images containing seven annotated objects. CPU inference averaged 148.8 milliseconds per image on an Intel Core i5-9300H.

## Training Performance

![Training Results](docs/results.png)

## Precision-Recall Curve

![Precision Recall Curve](docs/BoxPR_curve.png)

## Limitations

This is a proof-of-concept project using a small custom dataset.

The reported metrics do not establish production reliability. The test split has been referenced in the development workflow, contains no background-only images, and has not been independently audited for duplicate or near-duplicate images.

The current system checks object presence and counts. It does not verify physical weld integrity.

The original dataset and trained weights are not publicly distributed with this repository. The scripts require compatible local data and model weights.

## Future Development

- Larger and more diverse datasets
- Independent evaluation and negative samples
- Real-time camera integration
- Configurable inspection parameters
- Edge AI deployment
- ROS2 integration
- Robotic perception and Physical AI applications

## Author

Ritwik Shibu

Robotics Professional | Applied AI | Computer Vision | Physical AI

## Installation

Create a Python virtual environment and install the dependencies:

    python -m venv .venv
    python -m pip install -r requirements.txt

Activate the virtual environment before installing dependencies.

## Example Batch Evaluation

Provide your own compatible YOLO model and annotated dataset:

    python src/batch_test.py --model path/to/best.pt --images path/to/images --labels path/to/labels --confidence 0.25

## Dataset Splitting

Create a CSV manifest with filename, group and split columns.

    python src/split_dataset.py --images path/to/images --labels path/to/labels --manifest manifest.csv --output path/to/new_split

## Development Status

The public portfolio scripts include refactored versions of the original batch evaluation and dataset splitting utilities. They have passed Python syntax validation but have not yet undergone complete end-to-end testing in a fresh environment.

The reported model metrics were obtained using the original project workflow.
