Converted Dataset

Author: Isrut Jahan Zinnia

This folder is used for the YOLO-format version of the Bosch Small Traffic Lights Dataset.

The converted image and label files are not included in this repository because they are generated from the original Bosch dataset.

After running:

python src/convert_bosch_to_yolo.py

the converter creates:

datasets/bosch_yolo/images/train/
datasets/bosch_yolo/images/val/
datasets/bosch_yolo/labels/train/
datasets/bosch_yolo/labels/val/

The YOLO dataset configuration is stored in:

configs/bosch_traffic_light.yaml

The converted dataset is ignored by Git and should not be uploaded to GitHub.