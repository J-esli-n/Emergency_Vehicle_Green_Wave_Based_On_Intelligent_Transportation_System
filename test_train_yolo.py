import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from train_yolo import main


class TrainYOLOTests(unittest.TestCase):
    def test_training_uses_balanced_dataset_training_settings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_yaml = root / "data.yaml"
            data_yaml.write_text("names:\n  0: ambulance\n", encoding="utf-8")
            model = Mock()

            with (
                patch("train_yolo.DATA_YAML", data_yaml),
                patch("train_yolo.OUTPUT_DIR", root / "models"),
                patch("train_yolo.YOLO", return_value=model),
            ):
                main()

            training = model.train.call_args.kwargs
            self.assertEqual(training["epochs"], 100)
            self.assertEqual(training["imgsz"], 640)
            self.assertEqual(training["hsv_v"], 0.7)
            self.assertEqual(training["degrees"], 15)
            self.assertEqual(training["perspective"], 0.0002)
            self.assertEqual(training["mosaic"], 1.0)
            self.assertEqual(training["close_mosaic"], 10)


if __name__ == "__main__":
    unittest.main()
