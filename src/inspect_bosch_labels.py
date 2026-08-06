"""
Inspect Bosch traffic-light labels.

Author: Isrut Jahan Zinnia
"""

from pathlib import Path
from collections import Counter
import yaml


ANNOTATION_FILE = Path("data/bosch_raw/dataset_train_rgb/dataset_train_rgb/train.yaml")


def main():
    with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    label_counter = Counter()
    empty_images = 0
    box_count = 0

    for item in data:
        boxes = item.get("boxes", [])

        if not boxes:
            empty_images += 1

        for box in boxes:
            label_counter[box["label"]] += 1
            box_count += 1

    print("Bosch label summary")
    print("-------------------")
    print(f"Images: {len(data)}")
    print(f"Images without traffic lights: {empty_images}")
    print(f"Annotated traffic lights: {box_count}")

    print("\nLabels")
    print("------")
    for label, count in label_counter.most_common():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()