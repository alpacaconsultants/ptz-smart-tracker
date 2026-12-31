"""The video inputs' shared part (FrameSource): the newest picture, its direction and its statistics. The inputs:
smart_tracker/browsercam.py (a phone's browser), capturecam.py (a capture device), streamcam.py (a stream URL).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

from .camstats import FrameStats


def _env_deg(name: str, default: float) -> float:
    v = os.environ.get(name)
    if not v:
        return default
    f = float(v)
    if not 5.0 <= f <= 170.0:
        raise ValueError(f"{name}={v}: expected a field of view in degrees (5..170)")
    return f


class FrameSource:
    """Newest-frame buffer + direction correction + stats, shared by every video input.
    The interface the controller / calibration use: start, close, latest,
    wait_next, fps_measured, flip (+ stats, view), w / h.

    `w, h` = the size of the pictures being delivered: `_publish` sets them from every picture it
    is handed, so a new input gets this for free and must not set them itself (before the first
    picture they are the size given to __init__). An input that needs a target size of its own
    (scale to N px wide) keeps it in an attribute of its own, not in w / h."""

    source = "?"
    # Field of view of the picture this source delivers (deg across the full
    # frame width / height). The controller turns image error (fraction of the
    # frame) into degrees with these. Defaults = one phone's main camera,
    # tuned by hand (rough; measured ~9 px/deg tilt).
    # Subclasses scale them for their own crop; SPIKE_HFOV / SPIKE_VFOV (deg)
    # override for another phone or lens. A fixed table is only right for one
    # phone at zoom 1: the proper fix for arbitrary phones/zoom is a
    # self-calibrating gain (learn image motion per degree of head motion on
    # the fly) - not built yet.
    hfov_deg = 70.0
    vfov_deg = 40.0
    # The zoom plugin file this input brings for its own zoom (the phone: examples/zoom_plugins/
    # phone.py), None for an input whose zoom is the camera's business.
    ZOOM_PLUGIN: Path | None = None

    def __init__(self, width: int = 640, height: int = 360, fps: int = 30):
        self.w, self.h, self.fps = width, height, fps
        self.hfov_deg = _env_deg("SPIKE_HFOV", self.hfov_deg)
        self.vfov_deg = _env_deg("SPIKE_VFOV", self.vfov_deg)
        self._frame: np.ndarray | None = None
        self._frame_t = 0.0
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps_measured = 0.0
        self._n, self._t0 = 0, time.time()
        self.stats = FrameStats(self.source, fps)
        # (mirror left-right, flip top-bottom) applied to every frame: the
        # camera's direction, saved with its calibration (smart_tracker/orient.py)
        self.flip: tuple[bool, bool] = (False, False)

    def _publish(self, img: np.ndarray, capture_t: float | None = None, src_t: float | None = None) -> None:
        """A decoded frame (already at working size). `capture_t` = when the
        phone captured it, on the laptop clock, if known (web only); `src_t` =
        the frame's media time (RTP timestamp, s), if any, to count missing frames."""
        img = self._flip(img)
        now = time.time()
        with self._cond:
            self.w, self.h = img.shape[1], img.shape[0]  # the reported size is always the pictures' own
            self._frame, self._frame_t = img, now
            self._seq += 1
            seq = self._seq
            self._cond.notify_all()
        self.stats.on_frame(seq, now, capture_t, src_t)
        self._n += 1
        if now - self._t0 >= 2:
            self.fps_measured, self._n, self._t0 = self._n / (now - self._t0), 0, now

    def _flip(self, img: np.ndarray) -> np.ndarray:
        mx, my = self.flip
        if mx or my:
            import cv2
            img = cv2.flip(img, -1 if (mx and my) else (1 if mx else 0))
        return img

    def own_zoom_plugin(self) -> Path | None:
        """The plugin to zoom this input with, when the input has its own zoom and the device
        connected now can use it (smart-tracker loads it, no question asked). None: the camera's
        saved / chosen installed plugin, or the zoom stays fixed."""
        return None

    def view(self) -> dict:
        """For GET /state: frame stats (+ source-specific connection info)."""
        return {**self.stats.view(), "fov_deg": [round(self.hfov_deg, 1), round(self.vfov_deg, 1)]}

    # -- access ------------------------------------------------------------
    def latest(self) -> tuple[np.ndarray | None, float, int]:
        with self._cond:
            return self._frame, self._frame_t, self._seq

    def wait_next(self, after_seq: int, timeout: float = 2.0) -> tuple[np.ndarray | None, float, int]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq, timeout)
            return self._frame, self._frame_t, self._seq
