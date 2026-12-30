from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "ambulance_dataset"
OUTPUT_DIR = PROJECT_DIR / "ambulance_yolo"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALIDATION_FRACTION = 0.2
TEST_FRACTION = 0.15
RANDOM_SEED = 42
LABEL_DIR = SOURCE_DIR / "labels"
YoloBox = Tuple[float, float, float, float]
PERCEPTUAL_HASH_SIZE = 32
PERCEPTUAL_HASH_THRESHOLD = 5


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(
            "YOLO dataset directory not found: {}".format(directory)
        )
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_paths(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    shuffled = paths.copy()
    random.Random(RANDOM_SEED).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * VALIDATION_FRACTION))
    return shuffled[validation_count:], shuffled[:validation_count]


def split_paths_three(
    paths: list[Path],
) -> tuple[list[Path], list[Path], list[Path]]:
    if len(paths) < 3:
        raise ValueError("At least three images are required for train, validation, and test")
    shuffled = paths.copy()
    random.Random(RANDOM_SEED).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * TEST_FRACTION))
    remaining_count = len(shuffled) - test_count
    validation_count = min(
        max(1, round(remaining_count * VALIDATION_FRACTION)),
        remaining_count - 1,
    )
    test_paths = shuffled[:test_count]
    validation_paths = shuffled[test_count:test_count + validation_count]
    train_paths = shuffled[test_count + validation_count:]
    return train_paths, validation_paths, test_paths


def perceptual_hash(image_path: Path) -> np.ndarray | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    resized = cv2.resize(
        image,
        (PERCEPTUAL_HASH_SIZE, PERCEPTUAL_HASH_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    dct = cv2.dct(resized.astype(np.float32))
    low_frequency = dct[:8, :8]
    median = np.median(low_frequency[1:])
    return low_frequency > median


def remove_near_duplicates(paths: list[Path]) -> tuple[list[Path], int]:
    representatives: list[tuple[Path, np.ndarray]] = []
    unique_paths: list[Path] = []
    duplicate_count = 0
    for path in sorted(paths, key=lambda item: item.name):
        image_hash = perceptual_hash(path)
        if image_hash is None:
            unique_paths.append(path)
            continue
        if any(
            int(np.count_nonzero(image_hash != existing_hash))
            <= PERCEPTUAL_HASH_THRESHOLD
            for _, existing_hash in representatives
        ):
            duplicate_count += 1
            continue
        representatives.append((path, image_hash))
        unique_paths.append(path)
    return unique_paths, duplicate_count


def balance_negative_paths(
    positive_paths: list[Path],
    negative_paths: list[Path],
) -> list[Path]:
    if len(negative_paths) <= len(positive_paths):
        return negative_paths.copy()

    return random.Random(RANDOM_SEED).sample(
        negative_paths,
        len(positive_paths),
    )


def parse_yolo_label_text(text: str, source: Path) -> List[YoloBox]:
    boxes = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"{source} line {line_number} must contain class and four box coordinates"
            )
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(
                f"{source} line {line_number} contains a non-numeric YOLO value"
            ) from exc

        if class_id != 0:
            raise ValueError(f"{source} line {line_number} must use ambulance class 0")
        if not all(
            math.isfinite(value)
            for value in (x_center, y_center, width, height)
        ):
            raise ValueError(f"{source} line {line_number} contains a non-finite value")
        if (
            not 0 <= x_center <= 1
            or not 0 <= y_center <= 1
            or not 0 < width <= 1
            or not 0 < height <= 1
            or x_center - width / 2 < 0
            or y_center - height / 2 < 0
            or x_center + width / 2 > 1
            or y_center + height / 2 > 1
        ):
            raise ValueError(f"{source} line {line_number} has a box outside image bounds")
        boxes.append((x_center, y_center, width, height))
    return boxes


def load_positive_label(image_path: Path, label_dir: Path = LABEL_DIR) -> str:
    label_path = label_dir / f"{image_path.stem}.txt"
    if not label_path.is_file():
        raise FileNotFoundError(
            f"Missing ambulance box label for {image_path.name}. "
            "Run python annotate_ambulance_dataset.py first."
        )
    text = label_path.read_text(encoding="utf-8")
    parse_yolo_label_text(text, label_path)
    return "".join(
        f"{line.strip()}\n"
        for line in text.splitlines()
        if line.strip()
    )


def copy_split(
    paths: list[Path],
    split: str,
    prefix: str,
    labels_by_source: Dict[Path, str] | None = None,
) -> None:
    image_dir = OUTPUT_DIR / "images" / split
    label_dir = OUTPUT_DIR / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(paths, start=1):
        destination = image_dir / f"{prefix}_{index:04d}{source.suffix.lower()}"
        shutil.copy2(source, destination)
        label_path = label_dir / f"{destination.stem}.txt"
        if labels_by_source is None:
            label_text = load_positive_label(source) if prefix == "positive" else ""
        else:
            label_text = labels_by_source[source]
        label_path.write_text(label_text, encoding="utf-8")


def main() -> None:
    positive_paths = image_files(SOURCE_DIR)
    negative_paths = image_files(SOURCE_DIR / "not_ambulance")

    if not positive_paths or not negative_paths:
        raise ValueError("Both ambulance and not_ambulance images are required")

    all_paths = positive_paths + negative_paths
    unique_paths, duplicate_count = remove_near_duplicates(all_paths)
    positive_paths = [path for path in positive_paths if path in unique_paths]
    negative_paths = [path for path in negative_paths if path in unique_paths]

    original_negative_count = len(negative_paths)
    negative_paths = balance_negative_paths(positive_paths, negative_paths)
    positive_labels = {
        path: load_positive_label(path)
        for path in positive_paths
    }
    negative_labels = {path: "" for path in negative_paths}

    positive_train, positive_val, positive_test = split_paths_three(positive_paths)
    negative_train, negative_val, negative_test = split_paths_three(negative_paths)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    copy_split(positive_train, "train", "positive", positive_labels)
    copy_split(positive_val, "val", "positive", positive_labels)
    copy_split(positive_test, "test", "positive", positive_labels)
    copy_split(negative_train, "train", "negative", negative_labels)
    copy_split(negative_val, "val", "negative", negative_labels)
    copy_split(negative_test, "test", "negative", negative_labels)

    yaml_text = (
        f"path: {OUTPUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: ambulance\n"
    )
    (OUTPUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Prepared {len(positive_paths)} positive images")
    print(f"Prepared {len(negative_paths)} negative images")
    print(f"Removed {duplicate_count} near-duplicate images")
    print(
        "Split counts (train/val/test): "
        f"positive {len(positive_train)}/{len(positive_val)}/{len(positive_test)}, "
        f"negative {len(negative_train)}/{len(negative_val)}/{len(negative_test)}"
    )
    if original_negative_count != len(negative_paths):
        print(
            "Balanced negative images from "
            f"{original_negative_count} to {len(negative_paths)}"
        )
    print(f"Dataset: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
