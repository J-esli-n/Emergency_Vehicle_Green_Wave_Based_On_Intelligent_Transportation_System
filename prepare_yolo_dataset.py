from __future__ import annotations

import random
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_DIR = PROJECT_DIR / "ambulance_dataset"
OUTPUT_DIR = PROJECT_DIR / "ambulance_yolo"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALIDATION_FRACTION = 0.2
RANDOM_SEED = 42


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


def copy_split(
    paths: list[Path],
    split: str,
    prefix: str,
) -> None:
    image_dir = OUTPUT_DIR / "images" / split
    label_dir = OUTPUT_DIR / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(paths, start=1):
        destination = image_dir / f"{prefix}_{index:04d}{source.suffix.lower()}"
        shutil.copy2(source, destination)
        label_path = label_dir / f"{destination.stem}.txt"

        if prefix == "positive":
            label_path.write_text("0 0.5 0.5 1.0 1.0\n", encoding="utf-8")
        else:
            label_path.write_text("", encoding="utf-8")


def main() -> None:
    positive_paths = image_files(SOURCE_DIR)
    negative_paths = image_files(SOURCE_DIR / "not_ambulance")

    if not positive_paths or not negative_paths:
        raise ValueError("Both ambulance and not_ambulance images are required")

    original_negative_count = len(negative_paths)
    negative_paths = balance_negative_paths(positive_paths, negative_paths)

    positive_train, positive_val = split_paths(positive_paths)
    negative_train, negative_val = split_paths(negative_paths)

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    copy_split(positive_train, "train", "positive")
    copy_split(positive_val, "val", "positive")
    copy_split(negative_train, "train", "negative")
    copy_split(negative_val, "val", "negative")

    yaml_text = (
        f"path: {OUTPUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: ambulance\n"
    )
    (OUTPUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Prepared {len(positive_paths)} positive images")
    print(f"Prepared {len(negative_paths)} negative images")
    if original_negative_count != len(negative_paths):
        print(
            "Balanced negative images from "
            f"{original_negative_count} to {len(negative_paths)}"
        )
    print(f"Dataset: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
