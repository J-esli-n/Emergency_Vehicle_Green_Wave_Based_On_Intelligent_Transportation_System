import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joblib

from eta_model import (
    ETAModelNotTrainedError,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_training_data,
    predict_arrival_time,
    train_eta_model,
)


class ETAModelTests(unittest.TestCase):
    def _write_csv(self, path, rows):
        with path.open("w", encoding="utf-8", newline="") as file:
            file.write(",".join(FEATURE_COLUMNS + (TARGET_COLUMN,)) + "\n")
            for row in rows:
                file.write(",".join(str(value) for value in row) + "\n")

    def test_training_data_requires_enough_actual_trip_records(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "trips.csv"
            self._write_csv(csv_path, [(1, 10, 15, 0.2, 8)] * 9)

            with self.assertRaisesRegex(ValueError, "at least 10 complete trip records"):
                load_training_data(csv_path)

    def test_training_data_rejects_invalid_congestion(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "trips.csv"
            self._write_csv(csv_path, [(1, 10, 15, 1.2, 8)] * 10)

            with self.assertRaisesRegex(ValueError, "congestion from 0 to 1"):
                load_training_data(csv_path)

    def test_training_and_prediction_use_saved_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "trips.csv"
            rows = [
                (segments, 8 + count, 12 + count, 0.1 * count, 5 + segments * 2 + count)
                for segments in range(1, 7)
                for count in range(1, 3)
            ]
            self._write_csv(csv_path, rows)
            model_path = root / "models" / "eta.joblib"

            metrics = train_eta_model(csv_path, model_path)
            prediction = predict_arrival_time(
                {
                    "route_length_segments": 2,
                    "average_vehicle_count": 10,
                    "max_vehicle_count": 14,
                    "mean_congestion": 0.2,
                },
                model_path,
            )

            self.assertTrue(model_path.is_file())
            self.assertGreaterEqual(prediction, 0)
            self.assertEqual(metrics["training_records"], 9)
            self.assertEqual(metrics["test_records"], 3)
            self.assertIn("mae_minutes", metrics)
            self.assertIn("rmse_minutes", metrics)

    def test_prediction_requires_a_trained_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "missing.joblib"
            with self.assertRaises(ETAModelNotTrainedError):
                predict_arrival_time({}, model_path)

    def test_prediction_rejects_non_finite_model_output(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "eta.joblib"
            model_path.write_bytes(b"placeholder")
            model = Mock()
            model.predict.return_value = [float("nan")]
            saved = {
                "feature_columns": FEATURE_COLUMNS,
                "model": model,
            }

            with patch("eta_model.joblib.load", return_value=saved):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    predict_arrival_time(
                        {
                            "route_length_segments": 2,
                            "average_vehicle_count": 10,
                            "max_vehicle_count": 14,
                            "mean_congestion": 0.2,
                        },
                        model_path,
                    )

    def test_prediction_rejects_invalid_saved_model_format(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "invalid.joblib"
            joblib.dump(["invalid"], model_path)

            with self.assertRaisesRegex(ValueError, "incompatible format"):
                predict_arrival_time(
                    {
                        "route_length_segments": 2,
                        "average_vehicle_count": 10,
                        "max_vehicle_count": 14,
                        "mean_congestion": 0.2,
                    },
                    model_path,
                )


if __name__ == "__main__":
    unittest.main()
