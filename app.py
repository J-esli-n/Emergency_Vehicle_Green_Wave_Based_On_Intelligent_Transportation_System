import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from core import GreenWaveController


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
controller = GreenWaveController()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/":
            self.serve_file(STATIC_DIR / "index.html")
            return

        if path.startswith("/static/"):
            relative = path.removeprefix("/static/")
            self.serve_file(STATIC_DIR / relative)
            return

        if path == "/api/status":
            self.send_json(HTTPStatus.OK, controller.status())
            return

        if path == "/api/network":
            self.send_json(HTTPStatus.OK, controller.network())
            return

        self.send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def do_POST(self):
        path = urlparse(self.path).path

        try:
            body = self.read_json()
            if path == "/api/detect":
                result = controller.detect(body)
            elif path == "/api/start":
                result = controller.start(body)
            elif path == "/api/tick":
                result = controller.tick()
            elif path == "/api/reset":
                result = controller.reset()
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
                return

            status = HTTPStatus.OK if result.get("ok", True) else HTTPStatus.BAD_REQUEST
            self.send_json(status, result)
        except (json.JSONDecodeError, ValueError) as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    def serve_file(self, file_path):
        if not file_path.is_file():
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

        content = file_path.read_bytes()
        mime_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Emergency Vehicle Green Wave prototype: http://127.0.0.1:8000")
    server.serve_forever()
