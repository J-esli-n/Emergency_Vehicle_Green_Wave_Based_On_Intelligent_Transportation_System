from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "arrival_times.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "eta_regressor.joblib"
FEATURE_COLUMNS = (
    "route_length_segments",
    "average_vehicle_count",
    "max_vehicle_count",
    "mean_congestion",
)
TARGET_COLUMN = "actual_arrival_time_min"
MINIMUM_ROWS = 10


class ETAModelNotTrainedError(FileNotFoundError):
    pass


def load_training_data(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not csv_path.is_file():
        raise FileNotFoundError("ETA training CSV not found: {}".format(csv_path))

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("ETA training CSV must include a header row")

        missing_columns = [
            column for column in FEATURE_COLUMNS + (TARGET_COLUMN,)
            if column not in reader.fieldnames
        ]
        if missing_columns:
            raise ValueError(
                "ETA training CSV is missing required columns: {}".format(
                    ", ".join(missing_columns)
                )
            )

        features: List[List[float]] = []
        targets: List[float] = []
        for row_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            try:
                values = [float(row[column]) for column in FEATURE_COLUMNS]
                target = float(row[TARGET_COLUMN])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "ETA training CSV row {} contains a missing or non-numeric value".format(
                        row_number
                    )
                ) from exc

            if not all(np.isfinite(value) for value in values + [target]):
                raise ValueError(
                    "ETA training CSV row {} contains a non-finite value".format(row_number)
                )
            if any(value < 0 for value in values) or target <= 0:
                raise ValueError(
                    "ETA training CSV row {} has invalid negative features or "
                    "non-positive arrival time".format(row_number)
                )
            if (
                values[0] != int(values[0])
                or values[3] > 1
                or values[1] > values[2]
            ):
                raise ValueError(
                    "ETA training CSV row {} must use a whole-number segment count, "
                    "congestion from 0 to 1, and max vehicle count >= average".format(
                        row_number
                    )
                )
            features.append(values)
            targets.append(target)

    if len(features) < MINIMUM_ROWS:
        raise ValueError(
            "ETA training needs at least {} complete trip records; found {}".format(
                MINIMUM_ROWS, len(features)
            )
        )
    return np.asarray(features, dtype=float), np.asarray(targets, dtype=float)


def train_eta_model(
    csv_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Dict[str, float]:
    features, targets = load_training_data(csv_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
    )
    evaluation_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    metrics = {
        "mae_minutes": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse_minutes": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
        "training_records": int(len(x_train)),
        "test_records": int(len(x_test)),
    }

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(features, targets)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_columns": FEATURE_COLUMNS},
        model_path,
    )
    return metrics


def predict_arrival_time(
    feature_values: Dict[str, float],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> float:
    if not model_path.is_file():
        raise ETAModelNotTrainedError(
            "ETA model has not been trained. Add actual trip records to "
            "arrival_times.csv and run python train_eta_model.py."
        )
    missing_features = [name for name in FEATURE_COLUMNS if name not in feature_values]
    if missing_features:
        raise ValueError(
            "ETA prediction is missing features: {}".format(", ".join(missing_features))
        )
    values = [float(feature_values[name]) for name in FEATURE_COLUMNS]
    if not all(np.isfinite(value) and value >= 0 for value in values):
        raise ValueError("ETA prediction features must be finite and non-negative")
    if (
        values[0] != int(values[0])
        or values[3] > 1
        or values[1] > values[2]
    ):
        raise ValueError(
            "ETA prediction needs a whole-number segment count, congestion from 0 to 1, "
            "and max vehicle count >= average"
        )

    saved = joblib.load(model_path)
    if not isinstance(saved, dict):
        raise ValueError("Saved ETA model has an incompatible format")
    if tuple(saved.get("feature_columns", ())) != FEATURE_COLUMNS:
        raise ValueError("Saved ETA model has an incompatible feature schema")
    prediction = float(saved["model"].predict(np.asarray([values], dtype=float))[0])
    if not np.isfinite(prediction):
        raise ValueError("Saved ETA model returned a non-finite prediction")
    return max(0.0, prediction)
