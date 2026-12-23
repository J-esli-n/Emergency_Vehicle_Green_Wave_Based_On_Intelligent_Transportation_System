from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATA_YAML = PROJECT_DIR / "ambulance_yolo" / "data.yaml"
OUTPUT_DIR = PROJECT_DIR / "models" / "yolo"


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            "Run python prepare_yolo_dataset.py before training YOLO."
        )

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        workers=0,
        project=str(OUTPUT_DIR),
        name="ambulance",
        exist_ok=True,
        seed=42,
        patience=20,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.7,
        degrees=15,
        translate=0.1,
        scale=0.5,
        shear=2,
        perspective=0.0002,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        close_mosaic=10,
        cos_lr=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
    )

    best_path = OUTPUT_DIR / "ambulance" / "weights" / "best.pt"
    print(f"YOLO weights: {best_path}")


if __name__ == "__main__":
    main()
