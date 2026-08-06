"""
Convert Bosch annotations to YOLO format.

Author: Isrut Jahan Zinnia
"""

from pathlib import Path
import os
import random
import shutil
from collections import Counter

import cv2
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = PROJECT_ROOT / "data" / "bosch_raw" / "dataset_train_rgb" / "dataset_train_rgb"
ANNOTATION_FILE = RAW_ROOT / "train.yaml"

OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "bosch_yolo"
CONFIG_FILE = PROJECT_ROOT / "configs" / "bosch_traffic_light.yaml"

VAL_RATIO = 0.20
RANDOM_SEED = 42

CLASS_NAMES = {
    0: "red",
    1: "yellow",
    2: "green",
    3: "off_state",
}

LABEL_MAPPING = {
    "Red": 0,
    "RedLeft": 0,
    "RedRight": 0,
    "RedStraight": 0,
    "RedStraightLeft": 0,
    "Yellow": 1,
    "Green": 2,
    "GreenLeft": 2,
    "GreenRight": 2,
    "GreenStraight": 2,
    "GreenStraightLeft": 2,
    "GreenStraightRight": 2,
    "off": 3,
}


def make_dirs():
    for split in ["train", "val"]:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)


def load_annotations():
    with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def unique_image_name(image_path):
    path = Path(image_path)
    return f"{path.parent.name}__{path.name}"


def copy_or_link_image(source, target):
    if target.exists():
        return

    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def convert_box(box, image_width, image_height):
    x_min = max(0.0, float(box["x_min"]))
    y_min = max(0.0, float(box["y_min"]))
    x_max = min(float(image_width), float(box["x_max"]))
    y_max = min(float(image_height), float(box["y_max"]))

    width = x_max - x_min
    height = y_max - y_min

    if width <= 1 or height <= 1:
        return None

    x_center = x_min + width / 2
    y_center = y_min + height / 2

    return (
        x_center / image_width,
        y_center / image_height,
        width / image_width,
        height / image_height,
    )


def write_label_file(path, lines):
    with open(path, "w", encoding="utf-8") as file:
        for line in lines:
            file.write(line + "\n")


def write_dataset_config():
    config_text = f"""path: {OUTPUT_ROOT.as_posix()}
train: images/train
val: images/val

names:
  0: red
  1: yellow
  2: green
  3: off_state
"""
    CONFIG_FILE.write_text(config_text, encoding="utf-8")


def convert_split(items, split_name):
    image_output_dir = OUTPUT_ROOT / "images" / split_name
    label_output_dir = OUTPUT_ROOT / "labels" / split_name

    class_counter = Counter()
    skipped_boxes = 0
    missing_images = 0

    for item in tqdm(items, desc=f"Converting {split_name}"):
        relative_image_path = item["path"].replace("./", "")
        source_image_path = RAW_ROOT / relative_image_path

        if not source_image_path.exists():
            missing_images += 1
            continue

        image = cv2.imread(str(source_image_path))

        if image is None:
            missing_images += 1
            continue

        image_height, image_width = image.shape[:2]

        image_name = unique_image_name(relative_image_path)
        target_image_path = image_output_dir / image_name
        target_label_path = label_output_dir / f"{Path(image_name).stem}.txt"

        copy_or_link_image(source_image_path, target_image_path)

        label_lines = []

        for box in item.get("boxes", []):
            original_label = box.get("label")

            if original_label not in LABEL_MAPPING:
                skipped_boxes += 1
                continue

            class_id = LABEL_MAPPING[original_label]
            converted_box = convert_box(box, image_width, image_height)

            if converted_box is None:
                skipped_boxes += 1
                continue

            x_center, y_center, width, height = converted_box

            label_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

            class_counter[CLASS_NAMES[class_id]] += 1

        write_label_file(target_label_path, label_lines)

    return class_counter, skipped_boxes, missing_images


def main():
    make_dirs()

    data = load_annotations()
    random.seed(RANDOM_SEED)
    random.shuffle(data)

    split_index = int(len(data) * (1 - VAL_RATIO))

    train_items = data[:split_index]
    val_items = data[split_index:]

    print(f"Total images: {len(data)}")
    print(f"Train images: {len(train_items)}")
    print(f"Validation images: {len(val_items)}")

    train_counts, train_skipped, train_missing = convert_split(train_items, "train")
    val_counts, val_skipped, val_missing = convert_split(val_items, "val")

    total_counts = train_counts + val_counts

    write_dataset_config()

    print("\nConversion complete")
    print("-------------------")
    print(f"Output dataset: {OUTPUT_ROOT}")
    print(f"Dataset config: {CONFIG_FILE}")
    print(f"Missing images: {train_missing + val_missing}")
    print(f"Skipped boxes: {train_skipped + val_skipped}")

    print("\nClass distribution")
    print("------------------")
    for label, count in total_counts.most_common():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()