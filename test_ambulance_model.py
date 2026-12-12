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

            self.assertFalse(prediction["detected"])
            self.assertEqual(prediction["confidence"], 0.0)

    def test_inference_requires_a_trained_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_model = Path(temporary_directory) / "missing.pt"
            with self.assertRaises(ModelNotTrainedError):
                predict_image(self._image_bytes(), model_path=missing_model)

    def test_threshold_must_be_between_zero_and_one(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")

            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                predict_image(
                    self._image_bytes(),
                    threshold=1.2,
                    model_path=model_path,
                )


if __name__ == "__main__":
    unittest.main()
