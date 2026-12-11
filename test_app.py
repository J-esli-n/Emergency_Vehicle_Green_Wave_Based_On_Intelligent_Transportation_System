import unittest
from unittest.mock import Mock

from app import Handler, STATIC_DIR


class HandlerTests(unittest.TestCase):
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
