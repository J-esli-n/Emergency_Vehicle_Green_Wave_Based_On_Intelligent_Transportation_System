import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ambulance_model import (
    ModelNotTrainedError,
    collect_dataset,
    extract_features,
    predict_image,
    train_model,
)


class AmbulanceModelTests(unittest.TestCase):
    def test_dataset_requires_negative_examples(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "ambulance.jpg").write_bytes(b"placeholder")
            (root / "not_ambulance").mkdir()

            with self.assertRaisesRegex(ValueError, "at least 2 images in each class"):
                collect_dataset(root)

    def test_invalid_image_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Could not read"):
            extract_features(b"not an image")

    def test_training_saves_model_and_supports_inference(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            negative_directory = root / "not_ambulance"
            negative_directory.mkdir()
            positive_image = None

            for index in range(6):
                ambulance = np.zeros((128, 128, 3), dtype=np.uint8)
                cv2.rectangle(ambulance, (30 + index, 15), (90, 115), (255, 255, 255), 5)
                _, encoded_ambulance = cv2.imencode(".jpg", ambulance)
                (root / "ambulance_{}.jpg".format(index)).write_bytes(encoded_ambulance.tobytes())
                positive_image = encoded_ambulance.tobytes()

                other = np.zeros((128, 128, 3), dtype=np.uint8)
                cv2.line(other, (10, 20 + index), (118, 100), (255, 255, 255), 4)
                _, encoded_other = cv2.imencode(".jpg", other)
                (negative_directory / "other_{}.jpg".format(index)).write_bytes(
                    encoded_other.tobytes()
                )

            model_path = root / "models" / "classifier.joblib"
            metrics = train_model(root, model_path)
            prediction = predict_image(positive_image, model_path=model_path)

            self.assertTrue(model_path.is_file())
            self.assertEqual(metrics["ambulance_images"], 6)
            self.assertEqual(metrics["not_ambulance_images"], 6)
            self.assertGreaterEqual(prediction["confidence"], 0.0)
            self.assertLessEqual(prediction["confidence"], 1.0)
            self.assertEqual(
                prediction["detected"],
                prediction["confidence"] >= prediction["threshold"],
            )

    def test_inference_requires_a_trained_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_model = Path(temporary_directory) / "missing.joblib"
            with self.assertRaises(ModelNotTrainedError):
                predict_image(b"image bytes", model_path=missing_model)

    def test_inference_rejects_model_without_ambulance_class(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "classifier.joblib"
            model_path.write_bytes(b"placeholder")
            model = Mock()
            model.classes_ = [0]
            _, encoded = cv2.imencode(
                ".jpg",
                np.zeros((128, 128, 3), dtype=np.uint8),
            )

            with patch("ambulance_model.joblib.load", return_value=model):
                with self.assertRaisesRegex(ValueError, "no ambulance class"):
                    predict_image(
                        encoded.tobytes(),
                        model_path=model_path,
                    )


if __name__ == "__main__":
    unittest.main()
