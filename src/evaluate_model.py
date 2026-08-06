"""
Evaluate the trained YOLO model.

Author: Isrut Jahan Zinnia
"""

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "bosch_yolo11n" / "best.pt"
DATASET_CONFIG = PROJECT_ROOT / "configs" / "bosch_traffic_light.yaml"


def main():
    model = YOLO(str(MODEL_PATH))

    model.val(
        data=str(DATASET_CONFIG),
        imgsz=416,
        batch=4,
        device="cpu",
        name="bosch_validation_from_script",
    )


if __name__ == "__main__":
    main()