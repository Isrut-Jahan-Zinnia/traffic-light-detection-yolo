OpenCV HSV Baseline Experiment

Author: Isrut Jahan Zinnia

Purpose

This folder contains an experimental classical computer vision baseline for traffic light signal-state classification.

The main project uses a YOLO11n object detection model trained on the Bosch Small Traffic Lights Dataset. This OpenCV baseline was implemented as a reference experiment to evaluate whether a simple HSV color-based method is sufficient for real-world traffic-light images.

Method

The OpenCV baseline uses:

- ground-truth traffic-light bounding boxes from the validation set
- traffic-light crop extraction
- HSV color thresholding
- rule-based red/yellow/green/off-state classification
- confusion matrix and class-wise precision, recall and F1-score

This experiment does not perform full traffic-light detection. It only classifies already-cropped traffic-light regions.

Result Summary

The OpenCV crop-based classifier achieved:

red:
Precision: 0.9194
Recall: 0.0652
F1-score: 0.1218

yellow:
Precision: 0.0775
Recall: 0.2692
F1-score: 0.1203

green:
Precision: 0.5392
Recall: 0.9229
F1-score: 0.6807

off_state:
Precision: 0.0625
Recall: 0.0069
F1-score: 0.0124

Overall accuracy: 0.4884

Interpretation

The OpenCV HSV-based baseline showed limited robustness on the Bosch real-world traffic-light dataset. It performed reasonably for green traffic lights but struggled with red, yellow and off-state classes.

This result supports the decision to use YOLO11n as the main model, because YOLO can jointly learn traffic-light localization and signal-state classification from real-world annotated images.

Files

opencv_baseline_detector.py
OpenCV crop-based HSV classifier.

results/opencv_crop_classifier_metrics.csv
Class-wise baseline metrics.

results/opencv_crop_classifier_confusion_matrix.csv
Confusion matrix for the OpenCV baseline.

examples/
Example output images from the OpenCV baseline experiment.