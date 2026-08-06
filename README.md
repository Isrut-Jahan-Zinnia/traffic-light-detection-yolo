Camera-Based Traffic Light Detection using YOLO

Author: Isrut Jahan Zinnia

Overview

This project implements a real-world traffic light detection and signal-state classification pipeline using YOLO11n and the Bosch Small Traffic Lights Dataset.

The model detects traffic lights in driving-camera images and classifies them into four signal states:

0 = red
1 = yellow
2 = green
3 = off_state

The project includes dataset inspection, annotation conversion to YOLO format, model training, validation, prediction visualization, and an experimental OpenCV HSV baseline.

Main Method

The main model is YOLO11n.

YOLO11n was selected because traffic lights in real-world driving images are often small, distant, partially occluded, and affected by lighting conditions. A learning-based object detector is more suitable for this task than simple color thresholding.

Dataset

Dataset used: Bosch Small Traffic Lights Dataset

The raw dataset is not included in this repository because of file size and dataset licensing. The repository provides scripts to prepare the dataset locally.

Project Structure

configs/ - Dataset configuration file for YOLO training.
data/ - Instructions for placing the raw Bosch dataset locally.
datasets/ - Instructions for the converted YOLO-format dataset.
src/ - Main Python scripts for label inspection, dataset conversion, training, evaluation, and prediction.
models/ - Trained YOLO11n model.
results/ - Training metrics, validation results, and selected prediction examples.
experiments/ - Experimental OpenCV HSV baseline.

Training Result

Final YOLO11n validation result:

Overall mAP50: 0.398
Overall mAP50-95: 0.204
Red mAP50: 0.508
Yellow mAP50: 0.233
Green mAP50: 0.622
Off-state mAP50: 0.230

The model performs best on green and red traffic lights. Yellow and off-state classes are more difficult because they have fewer training examples and weaker visual contrast.

OpenCV Baseline

An experimental OpenCV HSV-based baseline was also implemented.

The OpenCV baseline showed limited robustness on real-world traffic-light images. It performed reasonably for green traffic lights but struggled with red, yellow, and off-state classes.

This supports the decision to use YOLO11n as the main model.

How to Run

1. Install dependencies:
python -m pip install -r requirements.txt

2. Place the Bosch dataset under:
data/bosch_raw/

3. Inspect labels:
python src/inspect_bosch_labels.py

4. Convert Bosch annotations to YOLO format:
python src/convert_bosch_to_yolo.py

5. Train YOLO11n:
python src/train_yolo.py

6. Evaluate the trained model:
python src/evaluate_model.py

7. Run prediction:
python src/predict_images.py

Notes

The full Bosch dataset and converted YOLO image folders are not uploaded to GitHub.

Only code, configuration files, selected results, the trained model, and documentation are included.

Project Status

Completed:
- Bosch dataset inspection
- Bosch-to-YOLO annotation conversion
- YOLO11n training
- YOLO11n validation
- Prediction visualization
- OpenCV HSV baseline experiment
- Final selected model saved as models/bosch_yolo11n/best.pt