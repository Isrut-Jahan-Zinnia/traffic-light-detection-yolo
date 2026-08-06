Dataset

Author: Isrut Jahan Zinnia

This project uses the Bosch Small Traffic Lights Dataset for real-world traffic light detection and signal-state classification.

The raw Bosch dataset is not included in this repository because of file size and dataset licensing.

Expected local folder structure:

data/bosch_raw/dataset_train_rgb/dataset_train_rgb/train.yaml
data/bosch_raw/dataset_train_rgb/dataset_train_rgb/rgb/

Dataset preparation steps:

1. Download the Bosch Small Traffic Lights Dataset.
2. Extract dataset_train_rgb.zip.
3. Place the extracted folder inside:

data/bosch_raw/

4. Check the label distribution:

python src/inspect_bosch_labels.py

5. Convert the Bosch annotations to YOLO format:

python src/convert_bosch_to_yolo.py

The converter creates the YOLO-format dataset under:

datasets/bosch_yolo/

The raw and converted dataset folders are not uploaded to GitHub.