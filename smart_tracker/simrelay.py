"""A simulated camera relay: the simulator's picture as MJPEG over HTTP plus the zoom endpoints
of the Panasonic relay contract (SMART-TRACKER-PLAN.md section 8, Agent 2):

    GET  /            multipart/x-mixed-replace MJPEG (boundary "fzlv", as the real relay)
    GET  /zoom        {"x", "min_x", "max_x"}
    POST /zoom/rate   {"v": -1..1}
    POST /zoom/stop
    POST /size        {"w", "h"}: the picture's size from now on (tests: a phone turned)
    GET  /truth       {"x", "y", "w", "h", "in_view", "t"}: where the red dot is in the newest picture
                      (px in the picture sent, from the same render as that picture; tests only, read-only)

so the stream-URL input and an HTTP zoom plugin are exercised for real against the sim head
(`smart-tracker` with SMART_TRACKER_SIM=1 runs one in-process, sharing the sim head), and the
stream input's duplicate dropping and reconnect can be tested without the camera.

    python -m smart_tracker.simrelay [--port 8091] [--dup N] [--blank]   # standalone, head never moves
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from .sim import SimCamera, SimHead, SimScene, SimZoom


class SimRelay:
    def __init__(self, cam: SimCamera, zoom: SimZoom, port: int = 8091, dup: int = 1, host: str = "127.0.0.1"):
        self.cam, self.zoom, self.port, self.dup = cam, zoom, port, max(1, dup)
        self.zoom_down = False   # True: /zoom endpoints answer 503 (a relay without its camera)
        self.served = 0
        self.closed = False      # close(): open streams end too (a relay restart)
        relay = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):  # quiet
                pass

            def _json(self, code: int, obj) -> None:
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):  # noqa: N802
                if self.path == "/truth":
                    return self._json(200, relay.truth())
                if self.path.startswith("/zoom"):
                    if relay.zoom_down:
                        return self._json(503, {"error": "camera not answering"})
                    return self._json(200, relay.zoom.status())
                if self.path not in ("/", "/stream", "/video.mjpg"):
                    return self._json(404, {"error": "not found"})
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=fzlv")
                self.end_headers()
                seq = 0
                try:
                    while not relay.closed:
                        f, _, seq = relay.cam.wait_next(seq, 1.0)
                        if f is None:
                            continue
                        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        j = buf.tobytes()
                        for _ in range(relay.dup):
                            self.wfile.write(b"--fzlv\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                            relay.served += 1
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                if self.path == "/size":  # tests: the size of the pictures from now on ({"w", "h"})
                    try:
                        j = json.loads(body or b"{}")
                        relay.cam.out_size = (int(j["w"]), int(j["h"]))
                    except (ValueError, KeyError, TypeError, AttributeError):
                        return self._json(400, {"error": "expected {\"w\": px, \"h\": px}"})
                    return self._json(200, {"ok": True})
                if relay.zoom_down:
                    return self._json(503, {"error": "camera not answering"})
                if self.path == "/zoom/rate":
                    try:
                        v = float(json.loads(body or b"{}").get("v", 0.0))
                    except (ValueError, AttributeError):
                        return self._json(400, {"error": "expected {\"v\": -1..1}"})
                    relay.zoom.rate(v)
                    return self._json(200, {"ok": True})
                if self.path == "/zoom/stop":
                    relay.zoom.stop()
                    return self._json(200, {"ok": True})
                return self._json(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer((host, port), H)
        self.httpd.daemon_threads = True
        self._th: threading.Thread | None = None

    def truth(self) -> dict:
        """The red dot in the newest picture: the ground truth the sim camera rendered with it (SimCamera.gt, picture px)."""
        g, (w, h) = self.cam.gt, self.cam.out_size
        tgt = g.get("target")
        x, y = (None, None) if tgt is None else (round(float(tgt[0]), 1), round(float(tgt[1]), 1))
        in_view = x is not None and not g.get("hidden") and 0 <= x < w and 0 <= y < h
        return {"x": x, "y": y, "w": w, "h": h, "in_view": in_view, "t": round(g.get("t", 0.0), 2)}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def start(self) -> "SimRelay":
        self._th = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="simrelay")
        self._th.start()
        return self

    def close(self) -> None:
        self.closed = True
        self.httpd.shutdown()
        self.httpd.server_close()


def make(head: SimHead | None = None, port: int = 8091, dup: int = 1, blank: bool = False, x0: float = 1.0,
         seed: int = 42, oval_s: float = 20.0, start_pan_off: float = -30.0, texture: bool = False,
         pinhole: bool = False) -> tuple[SimRelay, SimHead, SimZoom, SimCamera]:
    """A sim world (oval lap: train-like), its camera at the head's pose and zoom, and the relay.
    texture / pinhole: a finely detailed room / a true pinhole camera (smart_tracker/sim.py)."""
    if head is None:
        head = SimHead(ladder=True)
        # start looking at the textured room left of the laptop screen: the screen's dark 14 px grid
        # is periodic (phase correlation aliases on it) and the dot moves on it; calibration wants
        # detail, as the screen tells the operator. Pan right ~20 deg to see the dot's oval.
        head.off = [start_pan_off, 0.0]
    zoom = SimZoom(x0=x0, max_x=10.0)
    cam = SimCamera(SimScene(seed=seed, oval_s=oval_s, blank=blank, texture=texture), head, zoom=zoom, pinhole=pinhole)
    cam.start()
    return SimRelay(cam, zoom, port, dup).start(), head, zoom, cam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--dup", type=int, default=1, help="send every frame N times (duplicate-drop test)")
    ap.add_argument("--blank", action="store_true")
    a = ap.parse_args()
    r, *_ = make(port=a.port, dup=a.dup, blank=a.blank)
    print(f"sim relay on {r.url} (zoom at {r.url}zoom)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        r.close()


if __name__ == "__main__":
    main()
