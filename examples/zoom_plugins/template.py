"""Zoom plugin template for Smart Tracker. THE ONE TO COPY to add your camera's zoom.

This file is the one place the plugin contract and its rules are written down. Worked examples
next to it: phone.py (a device that only takes zoom levels) and panasonic_fz_esp32_bridge.py
(a device that takes a speed, behind a bridge).

1. Copy this file into smart_tracker/zoom_plugins/ and rename it. The file name is
   the plugin's key in smart-tracker.json ("my_camera.py" -> "my_camera").
2. Fill in open(), rate(), stop() and status() for your camera.
3. Check it, no head needed:  .venv/bin/python -m smart_tracker.zoom my_camera
4. Add a camera on the page (or ./smart-tracker camera add ... --zoom <key>) and choose the plugin under Zoom control.

Rules (Smart Tracker relies on them):
- Smart Tracker calls these only from its own zoom thread, never from the tracking loop.
- While the operator holds the left stick, rate(v) is called again about every 100 ms. When the
  stick is released, or no command came for 400 ms, Smart Tracker calls stop(). If your camera can
  stop by itself when the commands stop (a deadman), let it: that is the safest design.
- rate() and stop() must return fast (well under 100 ms): send the command, don't wait for the lens.
- status() must return fast too: it runs on the same thread as rate() and stop(). If reading the
  camera is slow, read it in the background and return the last value you have.
- status() is polled about every 100 ms. If it raises or hangs for 1 s while the zoom is in use,
  Smart Tracker stops zooming and stops tracking at a zoom it can't see (no guessing).
- x is the magnification relative to the camera's WIDEST setting: 1.0 = fully zoomed out. Report it
  as accurately as the camera can; tracking converts pixels to degrees with it for every frame.
- A camera that gives no zoom level: estimate x in the plugin (speed x time since the last end,
  reset to the end when the lens hits it), or choose "Keep the zoom fixed". Tracking needs an
  honest x.
- There is no "zoom to x": only a rate and stop.
- Do nothing at import time or in __init__: connect in open(). Plugin files are loaded more than
  once (to list them, to check them, to run them).
- Optional, for sticky zoom (the zoom holding a locked target's size): what speeds the zoom can run
  at. `speeds` = ((times per second, rate), ...): the only speeds it has, each with the rate that
  selects it (x2 per second = the picture's size doubles in a second); `shortest_move` = the smallest
  change it makes reliably, in times (1.12 = 12 %). Declare them only for a zoom with fixed speeds;
  declare nothing for a smooth zoom (any rate is its own speed): sticky zoom then glides it. The numbers
  belong to your camera and live here, nowhere else in Smart Tracker.
- Packages your plugin imports go into the same Python environment Smart Tracker runs in
  (ptz-smart-tracker/.venv: .venv/bin/pip install <package>).
"""


class Zoom:
    name = "My camera"  # shown in the terminal ("Using My camera")
    # optional (see the rules above): a zoom with fixed speeds only, e.g. two
    # speeds = ((2.0, 0.5), (3.0, 1.0))   # (times per second, rate)
    # shortest_move = 1.1                 # times

    def open(self) -> None:
        """Connect to the camera (an HTTP session, a serial port, ...). Called once, on the zoom
        thread, before anything else. Raise with a plain message if the camera isn't there."""
        raise NotImplementedError

    def rate(self, v: float) -> None:
        """-1.0 = zoom out at full speed .. +1.0 = zoom in at full speed, 0 = stop. Returns fast."""
        raise NotImplementedError

    def stop(self) -> None:
        """Stop zooming. Idempotent, safe to call at any time, returns fast."""
        raise NotImplementedError

    def status(self) -> dict:
        """{"x": current magnification, "min_x": widest (usually 1.0), "max_x": longest}. Returns fast."""
        raise NotImplementedError

    def close(self) -> None:  # optional: called once when Smart Tracker stops
        pass
