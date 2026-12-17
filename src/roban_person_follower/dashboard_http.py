"""Loopback HTTP interface for the ROS dashboard."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
import re

from .stride import valid_stride


ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, port, asset_dir, backend):
        self.assets = {route: ((asset_dir / path).read_bytes(), mime)
                       for route, (path, mime) in ASSETS.items()}
        self.backend = backend
        super().__init__(("127.0.0.1", port), DashboardRequest)


class DashboardRequest(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5.0)
        super().setup()

    def log_message(self, format, *args):
        pass

    def reply(self, status, content, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, status, value):
        self.reply(status, json.dumps(value, allow_nan=False).encode("utf-8"), "application/json")

    def valid_host(self):
        host = self.headers.get("Host", "")
        if re.fullmatch(r"(localhost|127\.0\.0\.1)(:[0-9]{1,5})?", host, re.IGNORECASE):
            return True
        self.json(403, {"error": "loopback_host_required"})
        return False

    def do_GET(self):
        if not self.valid_host():
            return
        if self.path in self.server.assets:
            self.reply(200, *self.server.assets[self.path])
        elif self.path == "/api/status":
            self.json(200, self.server.backend.snapshot())
        elif self.path == "/video.mjpg":
            self.stream()
        else:
            self.json(404, {"error": "not_found"})

    def do_POST(self):
        if not self.valid_host():
            return
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() != "http://" + self.headers["Host"].lower():
            self.json(403, {"error": "cross_origin_request"})
            return
        if self.path not in ("/api/distance", "/api/stride", "/api/tracking", "/api/motion", "/api/motion/connect"):
            self.json(404, {"error": "not_found"})
            return
        if self.headers.get_content_type() != "application/json":
            self.json(415, {"error": "json_required"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 512:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            if self.path == "/api/distance":
                near, far = data["near_m"], data["far_m"]
                if not (type(near) in (int, float) and type(far) in (int, float)
                        and isfinite(near) and isfinite(far) and 0 < near < far):
                    raise ValueError
                success, reason = self.server.backend.set_distance(near, far)
            elif self.path == "/api/stride":
                forward, approach = data["forward_step_m"], data["approach_step_m"]
                if not valid_stride(forward, approach):
                    raise ValueError
                success, reason = self.server.backend.set_stride(forward, approach)
            elif self.path == "/api/motion/connect":
                if data:
                    raise ValueError
                success, reason = self.server.backend.connect_motion()
            elif self.path == "/api/tracking":
                command = data["command"]
                if command not in ("start", "stop", "end"):
                    raise ValueError
                success, reason = self.server.backend.tracking(command)
            else:
                command = data["command"]
                if command not in ("arm_once", "arm", "stop"):
                    raise ValueError
                if command == "stop":
                    success, reason = self.server.backend.stop_motion()
                else:
                    success, reason = self.server.backend.arm_motion(command)
        except (KeyError, ValueError, OverflowError):
            errors = {"/api/distance": "invalid_distance_band", "/api/stride": "invalid_stride"}
            self.json(400, {"error": errors.get(self.path, "invalid_command")})
            return
        self.json(200 if success else 503, {"ok": success, "error": reason})

    def stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = 0
        try:
            while True:
                item = self.server.backend.next_image(last)
                if item is None:
                    break
                last, jpeg = item
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n")
        except (OSError, TimeoutError):
            pass
