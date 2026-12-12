from __future__ import annotations

from prepare_yolo_dataset import main as prepare_yolo_dataset
from train_yolo import main as train_yolo


def main() -> None:
    prepare_yolo_dataset()
    train_yolo()


if __name__ == "__main__":
    main()
