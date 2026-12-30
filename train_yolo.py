from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATA_YAML = PROJECT_DIR / "ambulance_yolo" / "data.yaml"
OUTPUT_DIR = PROJECT_DIR / "models" / "yolo"
THRESHOLD_REPORT = OUTPUT_DIR / "ambulance" / "threshold_report.json"


def _split_confidences(model: YOLO, image_dir: Path) -> list[Tuple[Path, float]]:
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not image_paths:
        raise ValueError(f"No images found in evaluation split: {image_dir}")

    predictions = []
    for image_path in image_paths:
        results = model.predict(source=str(image_path), conf=0.0, verbose=False)
        confidence = 0.0
        if results:
            result = results[0]
            if result.boxes is not None:
                confidence = max(
                    (
                        float(box_confidence)
                        for box_confidence, box_class in zip(
                            result.boxes.conf.cpu().numpy(),
                            result.boxes.cls.cpu().numpy(),
                        )
                        if int(box_class) == 0
                    ),
                    default=0.0,
                )
        predictions.append((image_path, float(confidence)))
    return predictions


def _metrics(
    predictions: Iterable[Tuple[Path, float]],
    threshold: float,
) -> Dict[str, float | int]:
    tp = fp = tn = fn = 0
    for image_path, confidence in predictions:
        is_positive = image_path.name.startswith("positive_")
        predicted_positive = confidence >= threshold
        if is_positive and predicted_positive:
            tp += 1
        elif not is_positive and predicted_positive:
            fp += 1
        elif not is_positive:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold,
    }


def tune_and_test(model_path: Path, dataset_dir: Path) -> Dict[str, object]:
    model = YOLO(str(model_path))
    validation_predictions = _split_confidences(model, dataset_dir / "images" / "val")
    candidates = [float(value) for value in np.arange(0.05, 0.951, 0.05)]
    validation_metrics = [_metrics(validation_predictions, value) for value in candidates]
    best_metrics = max(
        validation_metrics,
        key=lambda metrics: (
            float(metrics["f1"]),
            float(metrics["recall"]),
            float(metrics["precision"]),
            -float(metrics["threshold"]),
        ),
    )
    selected_threshold = float(best_metrics["threshold"])
    test_predictions = _split_confidences(model, dataset_dir / "images" / "test")
    test_metrics = _metrics(test_predictions, selected_threshold)
    report: Dict[str, object] = {
        "selected_threshold": selected_threshold,
        "tuning_split": "validation",
        "validation_metrics": best_metrics,
        "test_metrics": test_metrics,
        "test_was_not_used_for_threshold_tuning": True,
    }
    THRESHOLD_REPORT.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Validation-tuned threshold: {selected_threshold:.2f}; "
        f"validation F1={float(best_metrics['f1']):.4f}"
    )
    print(
        "Separate test-set metrics: "
        f"accuracy={float(test_metrics['accuracy']):.4f}, "
        f"precision={float(test_metrics['precision']):.4f}, "
        f"recall={float(test_metrics['recall']):.4f}, "
        f"F1={float(test_metrics['f1']):.4f}"
    )
    print(f"Threshold report: {THRESHOLD_REPORT}")
    return report


def training_config() -> dict:
    return {
        "epochs": 10,
        "imgsz": 416,
        "batch": 16,
        "device": "cpu",
        "workers": 0,
        "project": str(OUTPUT_DIR),
        "name": "ambulance",
        "exist_ok": True,
        "seed": 42,
        "patience": 10,
        "hsv_h": 0.02,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 5.0,
        "perspective": 0.0002,
        "flipud": 0.1,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        "copy_paste": 0.1,
    }


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            "Run python prepare_yolo_dataset.py before training YOLO."
        )

    model = YOLO("yolov8n.pt")
    model.train(data=str(DATA_YAML), **training_config())

    best_path = OUTPUT_DIR / "ambulance" / "weights" / "best.pt"
    print(f"YOLO weights: {best_path}")
    tune_and_test(best_path, DATA_YAML.parent)


if __name__ == "__main__":
    main()
