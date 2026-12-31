"""Capture-device input (webcam, HDMI dongle) behind FrameSource, macOS AVFoundation through
ffmpeg (SMART-TRACKER-PLAN.md section 5). Devices are listed by NAME and opened by name
(`-i "<name>:none"`), never by index, so a saved camera never silently becomes another device.

    list_devices()          -> ["FaceTime HD Camera", "Cam Link 4K", ...] (screens left out)
    CaptureCamera(name)     FrameSource, 640 wide, the device's aspect kept
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from typing import Callable

import numpy as np

from .camera import FrameSource

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
RATES = ("30", "29.97", "25", "60", "15")


def list_devices(timeout: float = 8.0) -> list[str]:
    """Video capture devices by name (AVFoundation order), screens left out. Listing does not
    open any device."""
    try:
        r = subprocess.run([FFMPEG, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out, video = [], False
    for line in r.stderr.splitlines():
        if "AVFoundation video devices" in line:
            video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        m = re.search(r"\] \[(\d+)\] (.+)$", line)
        if video and m and not m.group(2).startswith("Capture screen"):
            out.append(m.group(2).strip())
    return out


class CaptureCamera(FrameSource):
    source = "device"

    def __init__(self, name: str, width: int = 640, log: Callable[[str], None] = print):
        super().__init__(width, 360, 30)
        self.out_w = width  # ffmpeg scales the pictures to this width, the aspect kept; w / h follow them (FrameSource)
        self.out_size: tuple[int, int] | None = None  # (w, h) ffmpeg writes, once open
        self.name, self.log = name, log
        self.mode: str | None = None       # "1280x720, 30 fps" once open
        self.src_size: tuple[int, int] | None = None
        self.error: str | None = None
        self._p: subprocess.Popen | None = None
        self.opened = threading.Event()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="capturecam")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        p = self._p
        if p and p.poll() is None:
            p.kill()

    def view(self) -> dict:
        return {**super().view(), "device": self.name, "mode": self.mode, "error": self.error}

    def _open(self) -> subprocess.Popen | None:
        for fr in RATES:
            p = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "info", "-f", "avfoundation", "-framerate", fr,
                                  "-i", f"{self.name}:none", "-vf", f"scale={self.out_w}:-2", "-fps_mode", "passthrough", "-pix_fmt", "bgr24",
                                  "-f", "rawvideo", "pipe:1"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            t0 = time.time()
            while time.time() - t0 < 8 and not self._stop.is_set():
                line = p.stderr.readline().decode("utf-8", "replace")
                if not line:
                    break
                if "not supported by the device" in line or "Selected framerate" in line:
                    break
                m = re.search(r"Stream #0:0.*Video: .*?(\d{2,5})x(\d{2,5})", line)
                if m and self.src_size is None:
                    self.src_size = (int(m.group(1)), int(m.group(2)))
                    self.mode = f"{self.src_size[0]}x{self.src_size[1]}, {fr} fps"
                if m and "Output" not in line and self.src_size is not None and "rawvideo" in line and "bgr24" in line:
                    self.out_size = (int(m.group(1)), int(m.group(2)))
                    threading.Thread(target=self._drain, args=(p,), daemon=True).start()
                    return p
            p.kill()
            self.src_size = None
        return None

    def _drain(self, p: subprocess.Popen) -> None:
        for _ in iter(p.stderr.readline, b""):
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            p = self._open()
            if p is None:
                self.error = f'could not open "{self.name}"'
                self._stop.wait(2.0)
                continue
            self._p = p
            self.error = None
            ow, oh = self.out_size
            n = ow * oh * 3
            try:
                while not self._stop.is_set():
                    buf = p.stdout.read(n)
                    if len(buf) < n:
                        raise EOFError("device stream ended")
                    self.opened.set()
                    self._publish(np.frombuffer(buf, np.uint8).reshape(oh, ow, 3).copy())
            except Exception as e:  # noqa: BLE001
                self.error = str(e)
                self.log(f'capture device "{self.name}": {e}; reopening')
            p.kill()
            self._stop.wait(1.0)
