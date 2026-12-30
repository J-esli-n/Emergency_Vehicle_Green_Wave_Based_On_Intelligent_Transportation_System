import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ambulance_model import ModelNotTrainedError, predict_image, predict_video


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

    def test_video_inference_reports_detected_frame_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.side_effect = [2.0, 2]
            frames = [
                (True, np.zeros((8, 8, 3), dtype=np.uint8)),
                (True, np.ones((8, 8, 3), dtype=np.uint8)),
                (False, None),
            ]
            capture.read.side_effect = frames

            boxes = Mock()
            boxes.conf.cpu.return_value.numpy.return_value = np.array([0.87])
            boxes.cls.cpu.return_value.numpy.return_value = np.array([0])
            model = Mock()
            model.predict.return_value = [
                SimpleNamespace(boxes=None),
                SimpleNamespace(boxes=boxes),
            ]

            with patch("ambulance_model.cv2.VideoCapture", return_value=capture):
                with patch("ambulance_model.YOLO", return_value=model):
                    prediction = predict_video(
                        b"video bytes",
                        threshold=0.5,
                        model_path=model_path,
                    )

            self.assertTrue(prediction["detected"])
            self.assertEqual(prediction["confidence"], 0.87)
            self.assertEqual(prediction["frames_processed"], 2)
            self.assertEqual(
                prediction["frame_detections"],
                [{"frame": 1, "timestamp_seconds": 0.5, "confidence": 0.87}],
            )
            model.predict.assert_called_once()
            capture.release.assert_called_once()

    def test_video_inference_rejects_unreadable_video(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "best.pt"
            model_path.write_bytes(b"model")

            with patch("ambulance_model.cv2.VideoCapture") as video_capture:
                video_capture.return_value.isOpened.return_value = False
                with self.assertRaisesRegex(ValueError, "Could not read"):
                    predict_video(b"not a video", model_path=model_path)
                video_capture.return_value.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
