"""
Run prediction with the trained YOLO model.

Author: Isrut Jahan Zinnia
"""

from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "bosch_yolo11n" / "best.pt"
SOURCE_DIR = PROJECT_ROOT / "datasets" / "bosch_yolo" / "images" / "val"


def main():
    model = YOLO(str(MODEL_PATH))

    model.predict(
        source=str(SOURCE_DIR),
        imgsz=416,
        conf=0.15,
        save=True,
        name="bosch_predictions_from_script",
    )


if __name__ == "__main__":
    main()