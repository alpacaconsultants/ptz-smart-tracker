"""Stream URL input: MJPEG over HTTP (multipart/x-mixed-replace), behind FrameSource.

SMART-TRACKER-PLAN.md section 5. A reader thread GETs the URL, splits the multipart body into
JPEG parts (Content-Length when the part has one, else up to the next boundary), decodes them and
publishes the newest. A frame identical to the previous one is dropped (the Panasonic repeats
frames in low light): byte-identical JPEGs without decoding, else identical decoded pixels.
Connection lost -> reconnect every RETRY_S, logged once per outage with its length.

`probe(url)` = the setup / start check: connect, read for a moment, report size and fps or why not.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np

from .camera import FrameSource

RETRY_S = 1.0
READ_TIMEOUT_S = 3.0
MAX_PART = 8 << 20


def _boundary(ctype: str) -> bytes | None:
    for p in ctype.split(";"):
        p = p.strip()
        if p.lower().startswith("boundary="):
            b = p.split("=", 1)[1].strip().strip('"')
            return b.encode()
    return None


class MjpegParser:
    """Feed bytes, get JPEG payloads. Works with or without per-part Content-Length."""

    def __init__(self, boundary: bytes | None):
        self.b = b"--" + boundary if boundary else None
        self.buf = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self.buf += data
        out = []
        while True:
            j = self._one()
            if j is None:
                break
            out.append(j)
        if len(self.buf) > MAX_PART:  # garbage: keep the tail only
            del self.buf[:-65536]
        return out

    def _one(self) -> bytes | None:
        buf = self.buf
        if self.b is None:  # no boundary given: JPEG markers
            s = buf.find(b"\xff\xd8")
            if s < 0:
                return None
            e = buf.find(b"\xff\xd9", s + 2)
            if e < 0:
                return None
            j = bytes(buf[s:e + 2])
            del buf[:e + 2]
            return j
        s = buf.find(self.b)
        if s < 0:
            return None
        he = buf.find(b"\r\n\r\n", s)
        if he < 0:
            return None
        headers = bytes(buf[s + len(self.b):he]).decode("latin-1", "replace")
        n = None
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-length:"):
                try:
                    n = int(line.split(":", 1)[1].strip())
                except ValueError:
                    n = None
        body0 = he + 4
        if n is not None:
            if len(buf) < body0 + n:
                return None
            j = bytes(buf[body0:body0 + n])
            del buf[:body0 + n]
            return j
        e = buf.find(self.b, body0)
        if e < 0:
            return None
        j = bytes(buf[body0:e]).rstrip(b"\r\n")
        del buf[:e]
        return j


class StreamCamera(FrameSource):
    source = "stream"

    def __init__(self, url: str, width: int = 640, fps: int = 30, log: Callable[[str], None] = print):
        super().__init__(width, 360, fps)
        self.out_w = width  # the pictures are scaled to this width, the aspect kept; w / h follow them (FrameSource)
        self.url, self.log = url, log
        self.dups = 0          # frames dropped as identical to the previous one
        self.decoded = 0
        self.bad = 0           # parts that did not decode
        self.connected = False
        self.error: str | None = None
        self.src_size: tuple[int, int] | None = None
        self.reconnects = 0
        self._down_t: float | None = None
        self._prev_jpeg: bytes | None = None
        self._prev_img: np.ndarray | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="streamcam", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def view(self) -> dict:
        return {**super().view(), "url": self.url, "connected": self.connected, "error": self.error,
                "dups": self.dups, "src_size": list(self.src_size) if self.src_size else None,
                "reconnects": self.reconnects}

    def _handle(self, jpeg: bytes) -> None:
        if jpeg == self._prev_jpeg:
            self.dups += 1
            return
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self.bad += 1
            return
        self._prev_jpeg = jpeg
        if self._prev_img is not None and img.shape == self._prev_img.shape and np.array_equal(img, self._prev_img):
            self.dups += 1
            return
        self._prev_img = img
        h, w = img.shape[:2]
        self.src_size = (w, h)
        if w != self.out_w:
            nh = int(round(self.out_w * h / w / 2)) * 2
            img = cv2.resize(img, (self.out_w, nh), interpolation=cv2.INTER_AREA)
        self.decoded += 1
        self._publish(img)

    def _run(self) -> None:
        import httpx
        while not self._stop.is_set():
            try:
                with httpx.stream("GET", self.url, timeout=httpx.Timeout(5.0, read=READ_TIMEOUT_S)) as r:
                    if r.status_code != 200:
                        raise ConnectionError(f"HTTP {r.status_code}")
                    ctype = r.headers.get("content-type", "")
                    if "multipart" not in ctype and "jpeg" not in ctype:
                        raise ConnectionError(f"not an MJPEG stream (content-type {ctype or 'none'})")
                    p = MjpegParser(_boundary(ctype))
                    self.stats.reset_gap()
                    for chunk in r.iter_bytes():
                        if self._stop.is_set():
                            return
                        for j in p.feed(chunk):
                            if not self.connected:
                                self.connected, self.error = True, None
                                if self._down_t is not None:
                                    self.log(f"stream back after {time.time() - self._down_t:.1f} s ({self.url})")
                                    self._down_t = None
                            self._handle(j)
                raise ConnectionError("stream ended")
            except Exception as e:  # noqa: BLE001 - reconnect on anything
                msg = _why(e)
                if self.connected or self._down_t is None:
                    self.log(f"stream lost: {msg}; reconnecting every {RETRY_S:.0f} s ({self.url})")
                    self._down_t = time.time()
                    self.reconnects += 1
                self.connected, self.error = False, msg
            if not self._stop.is_set():
                self._stop.wait(RETRY_S)


def _why(e: Exception) -> str:
    s = str(e) or type(e).__name__
    low = s.lower()
    if "refused" in low or "errno 61" in low or "connecterror" in type(e).__name__.lower() and "connect" in low:
        return "connection refused"
    if "timed out" in low or "timeout" in type(e).__name__.lower():
        return "timed out"
    return s


def probe(url: str, secs: float = 1.5, timeout: float = 3.0) -> tuple[dict | None, str | None]:
    """Read the stream for `secs`: -> ({"w", "h", "fps", "dups"}, None) or (None, why)."""
    cam = StreamCamera(url, log=lambda m: None)
    cam.start()
    t0 = time.time()
    try:
        while time.time() - t0 < timeout and cam.decoded == 0:
            if cam.error and time.time() - t0 > 0.3 and not cam.connected and cam.error != "stream ended":
                if "refused" in cam.error or "HTTP" in cam.error or "not an MJPEG" in cam.error:
                    return None, cam.error
            time.sleep(0.02)
        if cam.decoded == 0:
            return None, cam.error or "no pictures within 3 s"
        time.sleep(0.3)  # past the connect burst
        n0, t1 = cam.decoded, time.time()
        time.sleep(secs)
        n1, t2 = cam.decoded, time.time()
        w, h = cam.src_size or (cam.w, cam.h)
        return {"w": w, "h": h, "fps": (n1 - n0) / (t2 - t1), "dups": cam.dups}, None
    finally:
        cam.close()
