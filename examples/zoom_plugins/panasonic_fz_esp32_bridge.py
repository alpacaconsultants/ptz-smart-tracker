"""Smart Tracker zoom plugin: Panasonic FZ2500 through the ESP32-S3 bridge.

Laid out like the phone's plugin (ptz-smart-tracker/examples/zoom_plugins/phone.py); the rules
Smart Tracker relies on are in ptz-smart-tracker/README.md, "Zoom plugins".

A thin client of a separate relay program and an ESP32-S3 board wired to the camera: the board
joins the camera's Wi-Fi and drives its zoom, the relay talks to the board over USB and serves the
HTTP endpoints below. Both are the author's own hardware setup and are not part of this
repository. The plugin expects the relay's HTTP address in FZ_RELAY_URL (default
http://127.0.0.1:8081):

    POST /zoom/rate {"v": -1..1}   0 = stop; the relay maps v onto the camera's slow/fast motor
                                    commands
    POST /zoom/stop                 idempotent
    GET  /zoom                      {"x", "min_x", "max_x", "moving", "age_ms", ...}

x = magnification against the 24 mm wide end, read from the focal code in every liveview frame
(mm = code x 2.4, x = mm / 24). Safety lives below this file: the relay stops when rate() goes
quiet for 400 ms, the board stops when the relay goes quiet for 400 ms, and the board re-sends
zoomstop until the camera confirms it. Every call here returns within ~0.3 s and never waits for
the lens.

Install: copy or symlink this file into the server's smart_tracker/zoom_plugins/. The relay's own
folder has a self-test for it (plugin/selftest.py --selftest, moves the real lens). Relay
elsewhere: FZ_RELAY_URL=http://127.0.0.1:8081
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

URL = os.environ.get("FZ_RELAY_URL", "http://127.0.0.1:8081").rstrip("/")
TIMEOUT_S = 0.3  # localhost: a healthy relay answers in ~1 ms
STALE_MS = 1000  # no frame from the camera this long = no position


class ZoomUnavailable(RuntimeError):
    """The zoom can't be reached; the message says why."""


def _call(method: str, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise ZoomUnavailable(f"FZ relay: HTTP {e.code} {e.read()[:200].decode(errors='replace')}") from None
    except OSError as e:  # refused, timed out (URLError is an OSError)
        raise ZoomUnavailable(f"FZ relay not reachable at {URL} ({getattr(e, 'reason', e)}); "
                              "is the relay running?") from None


class Zoom:
    name = "Panasonic FZ2500 (ESP32 bridge)"
    # what the zoom can do, for sticky zoom (examples/zoom_plugins/template.py): the relay runs the lens at two speeds,
    # "normal" for rates 0.10-0.70 and "fast" from 0.70; seen in the 2026-12-05 venue pictures at about x2.1 and x3.0
    # per second, shortest reliable move about x1.12 (STICKY-ZOOM-RESEARCH.md section 5, SMOOTH-ZOOM-RESEARCH.md).
    # NOT YET CHECKED ON THE BENCH (while recording, as the camera zooms slower then): measure before trusting them.
    speeds = ((2.1, 0.5), (3.0, 1.0))
    shortest_move = 1.12

    def open(self) -> None:
        self.status()  # fails loudly if the zoom is not there

    def rate(self, v: float) -> None:
        _call("POST", "/zoom/rate", {"v": v})

    def stop(self) -> None:
        _call("POST", "/zoom/stop")

    def status(self) -> dict:
        s = _call("GET", "/zoom")
        if s.get("x") is None or (s.get("age_ms") or 0) > STALE_MS:  # the relay is up, the camera isn't
            age = f"last one {s['age_ms']} ms ago" if s.get("age_ms") is not None else "none yet"
            raise ZoomUnavailable(f"FZ camera sends no frames ({age}): off, asleep or out of range? "
                                  "see the relay's output")
        return s

    def close(self) -> None:
        try:
            self.stop()
        except ZoomUnavailable:
            pass
