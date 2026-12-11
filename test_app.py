import unittest
from unittest.mock import Mock

from app import Handler, MAX_JSON_BYTES, STATIC_DIR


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


if __name__ == "__main__":
    unittest.main()
