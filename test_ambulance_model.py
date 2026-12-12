import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ambulance_model import ModelNotTrainedError, predict_image


class AmbulanceModelTests(unittest.TestCase):
    def _image_bytes(self) -> bytes:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.rectangle(image, (30, 15), (90, 115), (255, 255, 255), 5)
        _, encoded = cv2.imencode(".jpg", image)
        return encoded.tobytes()

    def test_invalid_image_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")

            with self.assertRaisesRegex(ValueError, "Could not read"):
                predict_image(b"not an image", model_path=model_path)

    def test_yolo_inference_returns_ambulance_confidence(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")
            boxes = Mock()
            boxes.conf.cpu.return_value.numpy.return_value = np.array([0.91, 0.82])
            boxes.cls.cpu.return_value.numpy.return_value = np.array([0, 1])
            result = Mock(boxes=boxes)
            model = Mock()
            model.predict.return_value = [result]

            with patch("ambulance_model.YOLO", return_value=model) as yolo:
                prediction = predict_image(
                    self._image_bytes(),
                    threshold=0.5,
                    model_path=model_path,
                )

            self.assertTrue(prediction["detected"])
            self.assertEqual(prediction["confidence"], 0.91)
            self.assertEqual(prediction["threshold"], 0.5)
            yolo.assert_called_once_with(str(model_path))
            model.predict.assert_called_once()

    def test_yolo_inference_ignores_non_ambulance_boxes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")
            boxes = Mock()
            boxes.conf.cpu.return_value.numpy.return_value = np.array([0.97])
            boxes.cls.cpu.return_value.numpy.return_value = np.array([1])
            model = Mock()
            model.predict.return_value = [Mock(boxes=boxes)]

            with patch("ambulance_model.YOLO", return_value=model):
                prediction = predict_image(
                    self._image_bytes(),
                    threshold=0.5,
                    model_path=model_path,
                )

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
