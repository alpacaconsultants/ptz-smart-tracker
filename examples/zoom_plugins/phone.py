"""Zoom plugin: the phone's own zoom. Runs whenever the Phone input is used.

Writing your own plugin? Copy template.py instead; your open() connects to your camera.

A phone only takes zoom LEVELS, not speeds, so rate() turns the stick into small steps.
"""
import time

from smart_tracker.browsercam import connected_phone   # a web page can't be dialled: Smart Tracker holds the link

OCTAVES_PER_S = 1.0   # full stick doubles (or halves) the zoom every second


class Zoom:
    name = "the phone's own zoom"

    def open(self) -> None:
        self.phone = connected_phone()   # raises "no phone connected"
        self._target = None              # the level we last asked for
        self._t = 0.0                    # when we asked

    def rate(self, v: float) -> None:
        r, now = self.phone.zoom_report(), time.time()      # {"min": 1, "max": 10, "z": 2.0}
        held = self._target is not None and now - self._t < 0.5
        level = self._target if held else r["z"]            # carry on from our last step, or start where the phone is
        dt = min(0.2, now - self._t) if held else 0.1
        level = min(r["max"], max(r["min"], level * 2 ** (OCTAVES_PER_S * v * dt)))
        self._target, self._t = level, now
        self.phone.set_zoom(level)

    def stop(self) -> None:
        self._target = None              # the phone holds its level by itself

    def status(self) -> dict:
        r = self.phone.zoom_report()
        return {"x": r["z"] / r["min"], "min_x": 1.0, "max_x": r["max"] / r["min"]}
