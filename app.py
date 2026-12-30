import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ambulance_model import ModelNotTrainedError, predict_image, predict_video
from core import GreenWaveController


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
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
        if length < 0:
            raise ValueError("Invalid Content-Length")
        if length > MAX_JSON_BYTES:
            raise ValueError("JSON request body is too large")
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
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        try:
            if path == "/api/detect-image":
                content_type = self.headers.get("Content-Type", "")
                if not content_type.startswith("image/"):
                    self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {
                        "ok": False,
                        "error": "Upload an image file",
                    })
                    return

                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self.send_json(HTTPStatus.BAD_REQUEST, {
                        "ok": False,
                        "error": "Image upload is empty",
                    })
                    return
                if length > MAX_IMAGE_BYTES:
                    self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                        "ok": False,
                        "error": "Image must be 10 MB or smaller",
                    })
                    return

                threshold_text = parse_qs(parsed_url.query).get("threshold", ["0.5"])[0]
                threshold = float(threshold_text)
                result = predict_image(self.rfile.read(length), threshold)
                controller.detect(result)
                self.send_json(HTTPStatus.OK, {"ok": True, **result})
                return

            if path == "/api/detect-video":
                content_type = self.headers.get("Content-Type", "")
                if not content_type.startswith("video/"):
                    self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {
                        "ok": False,
                        "error": "Upload a video file",
                    })
                    return

                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self.send_json(HTTPStatus.BAD_REQUEST, {
                        "ok": False,
                        "error": "Video upload is empty",
                    })
                    return
                if length > MAX_VIDEO_BYTES:
                    self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                        "ok": False,
                        "error": "Video must be 100 MB or smaller",
                    })
                    return

                threshold_text = parse_qs(parsed_url.query).get("threshold", ["0.5"])[0]
                threshold = float(threshold_text)
                result = predict_video(
                    self.rfile.read(length),
                    threshold,
                    content_type=content_type,
                )
                controller.detect(result)
                self.send_json(HTTPStatus.OK, {"ok": True, **result})
                return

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
        except ModelNotTrainedError as exc:
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": str(exc)})
        except (json.JSONDecodeError, ValueError) as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    def serve_file(self, file_path):
        try:
            file_path.resolve().relative_to(STATIC_DIR.resolve())
        except ValueError:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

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
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"Emergency Vehicle Green Wave prototype listening on port {port}")
    server.serve_forever()
