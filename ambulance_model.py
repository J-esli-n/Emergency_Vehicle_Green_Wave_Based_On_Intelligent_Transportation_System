from __future__ import annotations

from pathlib import Path
from typing import Dict, Union

import cv2
import numpy as np
from ultralytics import YOLO


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "yolo"
    / "ambulance"
    / "weights"
    / "best.pt"
)
AMBULANCE_CLASS_ID = 0


class ModelNotTrainedError(FileNotFoundError):
    pass


def _decode_image(image: Union[bytes, bytearray, Path]) -> np.ndarray:
    if isinstance(image, Path):
        image = image.read_bytes()
    encoded = np.frombuffer(image, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Could not read the uploaded image")
    return decoded


def predict_image(
    image: Union[bytes, bytearray, Path],
    threshold: float = 0.5,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, object]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")
    if not model_path.is_file():
        raise ModelNotTrainedError(
            "The YOLO ambulance model is not trained yet. Run "
            "python prepare_yolo_dataset.py and python train_yolo.py."
        )

    decoded = _decode_image(image)
    model = YOLO(str(model_path))
    results = model.predict(source=decoded, conf=0.0, verbose=False)
    if not results:
        confidence = 0.0
    else:
        boxes = results[0].boxes
        ambulance_confidence = [
            float(confidence)
            for confidence, class_id in zip(
                boxes.conf.cpu().numpy(),
                boxes.cls.cpu().numpy(),
            )
            if int(class_id) == AMBULANCE_CLASS_ID
        ]
        confidence = max(ambulance_confidence, default=0.0)

    confidence = round(confidence, 4)
    return {
        "detected": confidence >= threshold,
        "confidence": confidence,
        "threshold": threshold,
    }
