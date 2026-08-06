"""
Train YOLO11n on the Bosch traffic-light dataset.

Author: Isrut Jahan Zinnia
"""

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "configs" / "bosch_traffic_light.yaml"


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data=str(DATASET_CONFIG),
        epochs=80,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=2,
        patience=15,
        save_period=10,
        name="bosch_yolo11n_training",
    )


if __name__ == "__main__":
    main()