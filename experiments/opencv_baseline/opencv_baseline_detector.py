"""
OpenCV crop-based traffic light signal-state classifier baseline.

Author: Isrut Jahan Zinnia
Project: Camera-Based Traffic Light Detection using Real-World Dataset and YOLO

This script implements a classical computer vision baseline for traffic-light
signal-state classification. It uses the ground-truth bounding boxes from the
Bosch YOLO validation labels, crops the traffic light region, and classifies the
signal state using HSV color statistics.

Purpose:
- Provide a classical OpenCV baseline for comparison against the trained YOLO11n model.
- Show the difference between rule-based color classification and deep-learning detection.
- Avoid unrealistic full-image HSV detection, which creates many false positives in real road scenes.

Classes:
0 = red
1 = yellow
2 = green
3 = off_state
"""

from pathlib import Path
from collections import defaultdict
import csv

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = PROJECT_ROOT / "datasets" / "bosch_yolo" / "images" / "val"
LABEL_DIR = PROJECT_ROOT / "datasets" / "bosch_yolo" / "labels" / "val"

OUTPUT_DIR = PROJECT_ROOT / "results" / "comparison"
VISUAL_OUTPUT_DIR = OUTPUT_DIR / "opencv_crop_classifier_examples"
METRICS_FILE = OUTPUT_DIR / "opencv_crop_classifier_metrics.csv"
CONFUSION_FILE = OUTPUT_DIR / "opencv_crop_classifier_confusion_matrix.csv"

CLASS_NAMES = {
    0: "red",
    1: "yellow",
    2: "green",
    3: "off_state",
}

NAME_TO_ID = {name: class_id for class_id, name in CLASS_NAMES.items()}


def yolo_to_bbox(line, image_width, image_height):
    parts = line.strip().split()

    class_id = int(parts[0])
    x_center = float(parts[1]) * image_width
    y_center = float(parts[2]) * image_height
    box_width = float(parts[3]) * image_width
    box_height = float(parts[4]) * image_height

    x_min = int(round(x_center - box_width / 2))
    y_min = int(round(y_center - box_height / 2))
    x_max = int(round(x_center + box_width / 2))
    y_max = int(round(y_center + box_height / 2))

    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(image_width - 1, x_max)
    y_max = min(image_height - 1, y_max)

    return class_id, (x_min, y_min, x_max, y_max)


def load_ground_truth(label_path, image_width, image_height):
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            class_id, bbox = yolo_to_bbox(line, image_width, image_height)

            boxes.append({
                "class_id": class_id,
                "label": CLASS_NAMES[class_id],
                "bbox": bbox,
            })

    return boxes


def crop_with_padding(image, bbox, padding_ratio=0.35):
    image_height, image_width = image.shape[:2]
    x_min, y_min, x_max, y_max = bbox

    box_width = max(1, x_max - x_min)
    box_height = max(1, y_max - y_min)

    pad_x = int(round(box_width * padding_ratio))
    pad_y = int(round(box_height * padding_ratio))

    x1 = max(0, x_min - pad_x)
    y1 = max(0, y_min - pad_y)
    x2 = min(image_width - 1, x_max + pad_x)
    y2 = min(image_height - 1, y_max + pad_y)

    crop = image[y1:y2 + 1, x1:x2 + 1]

    return crop


def count_hsv_pixels(hsv_crop, color_name):
    """
    Count strong HSV pixels for each traffic-light color.

    OpenCV hue range:
    H: 0-179
    S: 0-255
    V: 0-255
    """

    if color_name == "red":
        mask1 = cv2.inRange(
            hsv_crop,
            np.array([0, 70, 70], dtype=np.uint8),
            np.array([12, 255, 255], dtype=np.uint8),
        )
        mask2 = cv2.inRange(
            hsv_crop,
            np.array([168, 70, 70], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask1, mask2)

    elif color_name == "yellow":
        mask = cv2.inRange(
            hsv_crop,
            np.array([15, 55, 75], dtype=np.uint8),
            np.array([42, 255, 255], dtype=np.uint8),
        )

    elif color_name == "green":
        mask = cv2.inRange(
            hsv_crop,
            np.array([38, 45, 55], dtype=np.uint8),
            np.array([95, 255, 255], dtype=np.uint8),
        )

    else:
        raise ValueError(f"Unsupported color: {color_name}")

    return int(cv2.countNonZero(mask))


def classify_crop(crop):
    if crop is None or crop.size == 0:
        return "off_state"

    # Enlarge tiny traffic-light crops so HSV statistics become more stable.
    crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_CUBIC)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    red_score = count_hsv_pixels(hsv, "red")
    yellow_score = count_hsv_pixels(hsv, "yellow")
    green_score = count_hsv_pixels(hsv, "green")

    scores = {
        "red": red_score,
        "yellow": yellow_score,
        "green": green_score,
    }

    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]

    # If no strong color is visible, classify as off_state.
    if best_score < 10:
        return "off_state"

    return best_label


def update_confusion_matrix(confusion_matrix, actual_label, predicted_label):
    confusion_matrix[actual_label][predicted_label] += 1


def calculate_metrics(confusion_matrix):
    rows = []

    for label in ["red", "yellow", "green", "off_state"]:
        tp = confusion_matrix[label][label]

        fp = sum(
            confusion_matrix[other_label][label]
            for other_label in CLASS_NAMES.values()
            if other_label != label
        )

        fn = sum(
            confusion_matrix[label][other_label]
            for other_label in CLASS_NAMES.values()
            if other_label != label
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        rows.append({
            "method": "OpenCV crop-based HSV classifier",
            "class": label,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
        })

    total_correct = sum(confusion_matrix[label][label] for label in CLASS_NAMES.values())
    total_samples = sum(
        confusion_matrix[actual][predicted]
        for actual in CLASS_NAMES.values()
        for predicted in CLASS_NAMES.values()
    )

    accuracy = total_correct / total_samples if total_samples > 0 else 0.0

    rows.append({
        "method": "OpenCV crop-based HSV classifier",
        "class": "overall",
        "true_positive": total_correct,
        "false_positive": "",
        "false_negative": "",
        "precision": "",
        "recall": "",
        "f1_score": round(accuracy, 4),
    })

    return rows


def save_metrics(metrics_rows):
    with open(METRICS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "method",
                "class",
                "true_positive",
                "false_positive",
                "false_negative",
                "precision",
                "recall",
                "f1_score",
            ],
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    print(f"Saved OpenCV baseline metrics to: {METRICS_FILE}")


def save_confusion_matrix(confusion_matrix):
    labels = ["red", "yellow", "green", "off_state"]

    with open(CONFUSION_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted"] + labels)

        for actual_label in labels:
            writer.writerow(
                [actual_label] + [confusion_matrix[actual_label][predicted] for predicted in labels]
            )

    print(f"Saved OpenCV confusion matrix to: {CONFUSION_FILE}")


def save_example_visualization(image, gt_box, predicted_label, example_index):
    x_min, y_min, x_max, y_max = gt_box["bbox"]
    actual_label = gt_box["label"]

    output = image.copy()

    color = (0, 255, 0) if actual_label == predicted_label else (0, 0, 255)

    cv2.rectangle(output, (x_min, y_min), (x_max, y_max), color, 2)
    cv2.putText(
        output,
        f"GT: {actual_label} | OpenCV: {predicted_label}",
        (max(0, x_min - 5), max(20, y_min - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
    )

    output_path = VISUAL_OUTPUT_DIR / f"opencv_crop_example_{example_index:03d}.jpg"
    cv2.imwrite(str(output_path), output)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(list(IMAGE_DIR.glob("*.png")) + list(IMAGE_DIR.glob("*.jpg")))

    print(f"Validation images found: {len(image_paths)}")

    if not image_paths:
        raise FileNotFoundError(f"No validation images found in {IMAGE_DIR}")

    confusion_matrix = defaultdict(lambda: defaultdict(int))
    total_crops = 0
    saved_examples = 0

    for image_path in tqdm(image_paths, desc="Running OpenCV crop classifier"):
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image_height, image_width = image.shape[:2]
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        gt_boxes = load_ground_truth(label_path, image_width, image_height)

        for gt_box in gt_boxes:
            crop = crop_with_padding(image, gt_box["bbox"])
            predicted_label = classify_crop(crop)
            actual_label = gt_box["label"]

            update_confusion_matrix(confusion_matrix, actual_label, predicted_label)
            total_crops += 1

            if saved_examples < 30:
                save_example_visualization(image, gt_box, predicted_label, saved_examples)
                saved_examples += 1

    metrics_rows = calculate_metrics(confusion_matrix)

    save_metrics(metrics_rows)
    save_confusion_matrix(confusion_matrix)

    print("\nOpenCV crop-based classifier result")
    print("-----------------------------------")
    print(f"Total evaluated traffic-light crops: {total_crops}")

    for row in metrics_rows:
        if row["class"] == "overall":
            print(f"overall  | accuracy: {row['f1_score']}")
        else:
            print(
                f"{row['class']:9s} | "
                f"Precision: {row['precision']} | "
                f"Recall: {row['recall']} | "
                f"F1: {row['f1_score']}"
            )

    print(f"\nExample visualizations saved to: {VISUAL_OUTPUT_DIR}")


if __name__ == "__main__":
    main()