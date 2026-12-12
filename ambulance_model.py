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


def _image_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect_dataset(dataset_dir: Path = DEFAULT_DATASET_DIR) -> Tuple[List[Path], List[Path]]:
    """Use root-level images as ambulance examples and not_ambulance/ as negatives."""
    positives = _image_files(dataset_dir)
    negatives = _image_files(dataset_dir / "not_ambulance")
    if len(positives) < 2 or len(negatives) < 2:
        raise ValueError(
            "Training needs at least 2 images in each class. Keep ambulance photos "
            "directly in ambulance_dataset/ and add non-ambulance photos to "
            "ambulance_dataset/not_ambulance/."
        )
    return positives, negatives


def extract_features(image: Union[bytes, bytearray, Path]) -> np.ndarray:
    if isinstance(image, Path):
        image = image.read_bytes()
    encoded = np.frombuffer(image, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise ValueError("Could not read the uploaded image")
    resized = cv2.resize(decoded, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return _HOG.compute(resized).reshape(-1)


def train_model(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, object]:
    positives, negatives = collect_dataset(dataset_dir)
    paths = positives + negatives
    features = np.vstack([extract_features(path) for path in paths])
    labels = np.array([1] * len(positives) + [0] * len(negatives), dtype=np.uint8)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    evaluation_model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["not_ambulance", "ambulance"],
            output_dict=True,
            zero_division=0,
        ),
        "training_images": len(x_train),
        "test_images": len(x_test),
        "ambulance_images": len(positives),
        "not_ambulance_images": len(negatives),
    }

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def predict_image(
    image: Union[bytes, bytearray],
    threshold: float = 0.5,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, object]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")
    if not model_path.is_file():
        raise ModelNotTrainedError(
            "The ambulance model is not trained yet. Add non-ambulance images "
            "to ambulance_dataset/not_ambulance/ and run python train_ambulance_model.py."
        )

    model = joblib.load(model_path)
    features = extract_features(image).reshape(1, -1)
    if 1 not in model.classes_:
        raise ValueError("Saved ambulance model has no ambulance class")
    ambulance_index = list(model.classes_).index(1)
    confidence = float(model.predict_proba(features)[0][ambulance_index])
    return {
        "detected": confidence >= threshold,
        "confidence": round(confidence, 4),
        "threshold": threshold,
    }
