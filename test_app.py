import unittest
from unittest.mock import Mock

from app import Handler


class HandlerTests(unittest.TestCase):
    def test_read_json_rejects_negative_content_length(self):
        handler = object.__new__(Handler)
        handler.headers = {"Content-Length": "-1"}
        handler.rfile = Mock()

        with self.assertRaisesRegex(ValueError, "Invalid Content-Length"):
            handler.read_json()

        handler.rfile.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
