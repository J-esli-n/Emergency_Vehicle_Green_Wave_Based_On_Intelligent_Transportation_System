import tempfile
import unittest
from pathlib import Path

from prepare_yolo_dataset import (
    copy_split,
    image_files,
    load_positive_label,
    parse_yolo_label_text,
    remove_near_duplicates,
    split_paths_three,
)
from train_yolo import training_config


class PrepareYOLODatasetTests(unittest.TestCase):
    def test_three_way_split_reserves_all_three_sets(self):
        paths = [Path(f"image_{index}.jpg") for index in range(20)]
        train, val, test = split_paths_three(paths)

        self.assertTrue(train)
        self.assertTrue(val)
        self.assertTrue(test)
        self.assertEqual(len(train) + len(val) + len(test), len(paths))
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(val) & set(test))

    def test_yolo_training_uses_full_variation_config(self):
        config = training_config()

        self.assertEqual(config["epochs"], 10)
        self.assertEqual(config["degrees"], 10.0)
        self.assertGreater(config["hsv_v"], 0)
        self.assertEqual(config["mosaic"], 1.0)
        self.assertGreater(config["mixup"], 0)
        self.assertGreater(config["copy_paste"], 0)

    def test_image_files_reports_missing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"

            with self.assertRaisesRegex(FileNotFoundError, "directory not found"):
                image_files(missing)

    def test_positive_images_require_an_annotation_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "ambulance.jpg"

            with self.assertRaisesRegex(FileNotFoundError, "annotate_ambulance_dataset.py"):
                load_positive_label(image, root / "labels")

    def test_yolo_labels_reject_wrong_class_and_invalid_bounds(self):
        with self.assertRaisesRegex(ValueError, "ambulance class 0"):
            parse_yolo_label_text("1 0.5 0.5 0.2 0.2", Path("label.txt"))

        with self.assertRaisesRegex(ValueError, "outside normalized image bounds"):
            parse_yolo_label_text("0 0.1 0.5 0.4 0.2", Path("label.txt"))

    def test_empty_label_is_valid_background_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "not_an_ambulance.jpg"
            label_dir = root / "labels"
            label_dir.mkdir()
            (label_dir / "not_an_ambulance.txt").write_text("", encoding="utf-8")

            self.assertEqual(parse_yolo_label_text("", label_dir / "empty.txt"), [])
            self.assertEqual(load_positive_label(image, label_dir), "")

    def test_copy_split_preserves_boxes_and_writes_empty_background_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "prepared"
            positive = root / "ambulance.jpg"
            negative = root / "car.jpg"
            positive.write_bytes(b"positive image")
            negative.write_bytes(b"negative image")

            copy_split(
                [positive],
                "train",
                "positive",
                {positive: "0 0.5 0.5 0.4 0.3\n"},
                output,
            )
            copy_split(
                [negative],
                "train",
                "negative",
                {negative: ""},
                output,
            )

            self.assertEqual(
                (output / "labels" / "train" / "positive_0001.txt").read_text(
                    encoding="utf-8"
                ),
                "0 0.5 0.5 0.4 0.3\n",
            )
            self.assertEqual(
                (output / "labels" / "train" / "negative_0001.txt").read_text(
                    encoding="utf-8"
                ),
                "",
            )


if __name__ == "__main__":
    unittest.main()
