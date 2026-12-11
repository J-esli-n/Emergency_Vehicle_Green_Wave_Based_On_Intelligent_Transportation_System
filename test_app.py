import unittest
from unittest.mock import Mock

from app import Handler, MAX_JSON_BYTES


class HandlerTests(unittest.TestCase):
    def test_read_json_rejects_large_request_bodies(self):
        handler = object.__new__(Handler)
        handler.headers = {"Content-Length": str(MAX_JSON_BYTES + 1)}
        handler.rfile = Mock()

        with self.assertRaisesRegex(ValueError, "too large"):
            handler.read_json()

        handler.rfile.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
