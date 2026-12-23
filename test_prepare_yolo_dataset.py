import tempfile
import unittest
from pathlib import Path

from prepare_yolo_dataset import balance_negative_paths, image_files


class PrepareYOLODatasetTests(unittest.TestCase):
    def test_image_files_reports_missing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"

            with self.assertRaisesRegex(FileNotFoundError, "directory not found"):
                image_files(missing)

    def test_negative_paths_are_balanced_deterministically(self):
        positive_paths = [Path(f"positive-{index}.jpg") for index in range(5)]
        negative_paths = [Path(f"negative-{index}.jpg") for index in range(10)]

        first = balance_negative_paths(positive_paths, negative_paths)
        second = balance_negative_paths(positive_paths, negative_paths)

        self.assertEqual(len(first), len(positive_paths))
        self.assertEqual(first, second)
        self.assertTrue(set(first).issubset(negative_paths))

    def test_negative_paths_are_unchanged_when_already_balanced(self):
        positive_paths = [Path(f"positive-{index}.jpg") for index in range(5)]
        negative_paths = [Path(f"negative-{index}.jpg") for index in range(5)]

        balanced = balance_negative_paths(positive_paths, negative_paths)

        self.assertEqual(balanced, negative_paths)


if __name__ == "__main__":
    unittest.main()
