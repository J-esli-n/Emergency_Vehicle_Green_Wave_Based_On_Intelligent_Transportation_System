import unittest
from unittest.mock import Mock, patch

from app import Handler, MAX_JSON_BYTES, MAX_VIDEO_BYTES, STATIC_DIR


class HandlerTests(unittest.TestCase):
    def test_read_json_rejects_negative_content_length(self):
        handler = object.__new__(Handler)
        handler.headers = {"Content-Length": "-1"}
        handler.rfile = Mock()

        with self.assertRaisesRegex(ValueError, "Invalid Content-Length"):
            handler.read_json()

        handler.rfile.read.assert_not_called()

    def test_read_json_rejects_large_request_bodies(self):
        handler = object.__new__(Handler)
        handler.headers = {"Content-Length": str(MAX_JSON_BYTES + 1)}
        handler.rfile = Mock()

        with self.assertRaisesRegex(ValueError, "too large"):
            handler.read_json()

        handler.rfile.read.assert_not_called()

    def test_serve_file_rejects_paths_outside_static_directory(self):
        handler = object.__new__(Handler)
        handler.send_json = Mock()

        handler.serve_file(STATIC_DIR / ".." / "README.md")

        handler.send_json.assert_called_once_with(
            404,
            {"error": "File not found"},
        )

    def test_detect_video_analyzes_uploaded_video_and_updates_controller(self):
        handler = object.__new__(Handler)
        handler.path = "/api/detect-video?threshold=0.7"
        handler.headers = {
            "Content-Type": "video/mp4",
            "Content-Length": "11",
        }
        handler.rfile = Mock()
        handler.rfile.read.return_value = b"video bytes"
        handler.send_json = Mock()
        result = {
            "detected": True,
            "confidence": 0.9,
            "frame_detections": [{"frame": 4, "timestamp_seconds": 0.2, "confidence": 0.9}],
        }

        with patch("app.predict_video", return_value=result) as predict_video:
            with patch("app.controller") as controller:
                handler.do_POST()

        predict_video.assert_called_once_with(
            b"video bytes",
            0.7,
            content_type="video/mp4",
        )
        controller.detect.assert_called_once_with(result)
        handler.send_json.assert_called_once_with(200, {"ok": True, **result})

    def test_detect_video_rejects_uploads_over_size_limit(self):
        handler = object.__new__(Handler)
        handler.path = "/api/detect-video"
        handler.headers = {
            "Content-Type": "video/mp4",
            "Content-Length": str(MAX_VIDEO_BYTES + 1),
        }
        handler.rfile = Mock()
        handler.send_json = Mock()

        handler.do_POST()

        handler.rfile.read.assert_not_called()
        handler.send_json.assert_called_once_with(
            413,
            {"ok": False, "error": "Video must be 100 MB or smaller"},
        )


if __name__ == "__main__":
    unittest.main()
