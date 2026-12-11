import tempfile
import unittest
from pathlib import Path

from prepare_yolo_dataset import image_files


class PrepareYOLODatasetTests(unittest.TestCase):
    def test_image_files_reports_missing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"

            with self.assertRaisesRegex(FileNotFoundError, "directory not found"):
                image_files(missing)


if __name__ == "__main__":
    unittest.main()
