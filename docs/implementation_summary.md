Implementation Summary

Author: Isrut Jahan Zinnia

Project title: Camera-Based Traffic Light Detection using YOLO

Objective

The objective of this project is to detect traffic lights in real-world driving-camera images and classify their signal states as red, yellow, green, or off_state.

Dataset

The project uses the Bosch Small Traffic Lights Dataset. The original Bosch annotation file was inspected and converted into YOLO format.

Original Bosch labels such as RedLeft, RedRight, GreenLeft, GreenRight, GreenStraight, and GreenStraightRight were mapped into simplified signal-state classes.

Final class mapping:
0 = red
1 = yellow
2 = green
3 = off_state

Implementation Steps

1. Inspected the Bosch annotation file and class distribution.
2. Converted Bosch bounding-box annotations to YOLO format.
3. Trained YOLO11n on the converted dataset.
4. Validated the trained model on the validation split.
5. Generated prediction examples on real-world Bosch validation images.
6. Implemented an OpenCV HSV baseline experiment for reference.

Main Model

YOLO11n was used as the main model because traffic lights are small and often difficult to detect in real-world traffic scenes.

Final Result

Overall mAP50: 0.398
Overall mAP50-95: 0.204
Red mAP50: 0.508
Yellow mAP50: 0.233
Green mAP50: 0.622
Off-state mAP50: 0.230

Conclusion

The YOLO11n model produced usable detection results on real-world traffic-light images. Green and red traffic lights were detected more reliably than yellow and off-state classes. The lower performance for yellow and off_state is mainly related to class imbalance and weaker visual contrast.

The OpenCV HSV baseline showed limited robustness, supporting the use of a learning-based detector as the main approach.