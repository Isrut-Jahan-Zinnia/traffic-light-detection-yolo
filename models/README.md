Trained Model

Author: Isrut Jahan Zinnia

This folder contains the trained YOLO11n model for traffic-light detection and signal-state classification.

Model file:
models/bosch_yolo11n/best.pt

Classes:
0 = red
1 = yellow
2 = green
3 = off_state

Training setup:
Model: YOLO11n
Dataset: Bosch Small Traffic Lights Dataset
Image size: 416
Batch size: 4
Device: CPU
Epochs: up to 80
Early stopping patience: 15

Final validation result:
Overall mAP50: 0.398
Overall mAP50-95: 0.204
Red mAP50: 0.508
Yellow mAP50: 0.233
Green mAP50: 0.622
Off-state mAP50: 0.230

Interpretation:
The model performs best on green and red traffic lights. Yellow and off-state classes are more difficult because they have fewer training samples and weaker visual contrast.