"""Zoom: plugin loader + the server's zoom thread + the check command.

A zoom plugin is one Python file with a `class Zoom` (rate, stop, status; optional open, close).
The contract and its rules are written in one place: examples/zoom_plugins/template.py. Installed
plugins live in `smart_tracker/zoom_plugins/` (moved with SMART_TRACKER_PLUGINS, for tests); a video
input can bring its own (the phone's: examples/zoom_plugins/phone.py, FrameSource.own_zoom_plugin).

`ZoomControl` owns the plugin: every call to it happens on its one thread, never on the
follow loop. While a rate is commanded it re-sends `rate(v)` every RESEND_S; no new command
for WATCHDOG_S -> `stop()` (the one watchdog, here in the server). `status()` is polled every
POLL_S into a short (t, x) history, so the follow loop can ask for the zoom at a frame's time
(`x_at`). No fresh status for STALE_S is a fault: the zoom is stopped, a warning goes to the log
(and the page, via `view()`), and `x_at` returns None, so nothing converts pixels to angles with
a guessed zoom. The fault clears by itself when a fresh status arrives.

Check a plugin on its own (no head): python -m smart_tracker.zoom <plugin name or path>
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

PLUGIN_DIR = Path(os.environ.get("SMART_TRACKER_PLUGINS") or Path(__file__).resolve().parent / "zoom_plugins")
RESEND_S = 0.1     # rate(v) re-sent this often while commanded
WATCHDOG_S = 0.4   # no new command this long -> stop()
POLL_S = 0.1       # status() this often
STALE_S = 1.0      # no fresh status this long -> fault
TICK_S = 0.02


@dataclass
class PluginInfo:
    key: str          # file stem, what a saved camera stores ({"plugin": key})
    name: str         # the plugin's display name
    path: Path
    cls: type | None  # the Zoom class, None if the file failed to load
    error: str | None = None


def plugin_dir() -> Path:
    return Path(os.environ.get("SMART_TRACKER_PLUGINS") or PLUGIN_DIR)


def load(path: Path) -> PluginInfo:
    """One plugin file, loaded. A broken one comes back with cls None and the error."""
    key = path.stem
    modname = f"zoom_plugin_{key}"
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[modname] = mod  # before it runs: @dataclass (and others) look the module up there
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(modname, None)
            raise
        cls = getattr(mod, "Zoom", None)
        if cls is None:
            return PluginInfo(key, key, path, None, "no class Zoom in the file")
        missing = [m for m in ("rate", "stop", "status") if not callable(getattr(cls, m, None))]
        if missing:
            return PluginInfo(key, getattr(cls, "name", key), path, None, f"class Zoom has no {', '.join(missing)}")
        return PluginInfo(key, str(getattr(cls, "name", key)), path, cls)
    except Exception as e:  # noqa: BLE001 - a broken plugin file must not take the server down
        return PluginInfo(key, key, path, None, f"{type(e).__name__}: {e}")


def list_plugins(folder: Path | None = None) -> list[PluginInfo]:
    """Every *.py in the plugins folder (not README, not _private files), loaded. Broken ones
    come back with cls None and the error, so the caller can say what is wrong."""
    d = folder or plugin_dir()
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.py")):
        if p.name.startswith(("_", ".")):
            continue
        out.append(load(p))
    return out


def installed(folder: Path | None = None) -> list[PluginInfo]:
    """The plugins that loaded."""
    return [p for p in list_plugins(folder) if p.cls is not None]


def find(key: str, folder: Path | None = None) -> PluginInfo | None:
    for p in list_plugins(folder):
        if p.key == key:
            return p
    return None


def _num(d: Any, k: str) -> float:
    v = d[k]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"status()[{k!r}] = {v!r}, expected a number")
    return float(v)


def read_status(z: Any) -> dict:
    """status() -> {"x", "min_x", "max_x"} as floats, or raises with what is wrong."""
    st = z.status()
    if not isinstance(st, dict):
        raise ValueError(f"status() returned {type(st).__name__}, expected a dict")
    return {"x": _num(st, "x"), "min_x": _num(st, "min_x"), "max_x": _num(st, "max_x")}


class ZoomControl:
    """The server's zoom thread around one plugin instance (or the sim's zoom, which has the
    same three methods)."""

    def __init__(self, impl: Any, name: str, key: str, log: Callable[[str], None] = print):
        self.impl, self.name, self.key, self.log = impl, name, key, log
        self._lock = threading.Lock()
        self._want = 0.0          # commanded rate
        self._want_t = 0.0        # when it was last commanded
        self._sent = 0.0          # what the plugin last got
        self._sent_t = 0.0
        self.hist: deque[tuple[float, float]] = deque(maxlen=200)  # (t, x) from status()
        self.min_x = self.max_x = None
        self.status_t = 0.0       # last fresh status
        self.fault: str | None = None
        self.errors = 0
        self.rate_calls = self.stop_calls = 0
        self._stop_evt = threading.Event()
        self._log_x = None
        self._log_t = 0.0
        self._thread: threading.Thread | None = None
        self._t0 = time.time()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"zoom-{self.key}")
        self._thread.start()

    def close(self) -> None:
        with self._lock:
            self._want = 0.0
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # -- commands (any thread) ----------------------------------------------
    def rate(self, v: float) -> None:
        """Command a zoom rate; must be repeated (the watchdog stops it WATCHDOG_S after the
        last call). Refused (0) while faulted."""
        v = max(-1.0, min(1.0, float(v)))
        with self._lock:
            self._want = 0.0 if self.fault else v
            self._want_t = time.time()

    def stop(self) -> None:
        with self._lock:
            self._want = 0.0
            self._want_t = time.time()

    # -- reading (any thread) ------------------------------------------------
    def x_now(self) -> float | None:
        if self.fault or not self.hist:
            return None
        return self.hist[-1][1]

    def x_at(self, t: float) -> float | None:
        """Zoom at time t (interpolated between status readings; the newest if t is later).
        None when faulted (no fresh status) or never read: never a guessed zoom."""
        if self.fault or not self.hist:
            return None
        h = self.hist
        if t >= h[-1][0]:
            return h[-1][1]
        if t <= h[0][0]:
            return h[0][1]
        for (t0, x0), (t1, x1) in zip(reversed(list(h)[:-1]), reversed(h)):
            if t0 <= t <= t1:
                return x0 + (x1 - x0) * (t - t0) / (t1 - t0) if t1 > t0 else x1
        return h[-1][1]

    @property
    def moving(self) -> bool:
        return self._sent != 0.0

    def view(self) -> dict:
        x = self.x_now()
        return {"name": self.name, "plugin": self.key, "x": round(x, 2) if x is not None else None,
                "min_x": self.min_x, "max_x": self.max_x, "rate": round(self._sent, 2), "fault": self.fault,
                "status_age_s": round(time.time() - self.status_t, 2) if self.status_t else None}

    # -- the zoom thread ------------------------------------------------------
    def _call(self, what: str, fn, *a):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            if self.errors <= 3 or self.errors % 50 == 0:
                self.log(f"zoom: {self.name} {what} failed: {type(e).__name__}: {e}")
            return None

    def _run(self) -> None:
        poll_t = 0.0
        if callable(getattr(self.impl, "open", None)):
            self._call("open()", self.impl.open)
        try:
            while not self._stop_evt.is_set():
                now = time.time()
                with self._lock:
                    want = self._want if now - self._want_t <= WATCHDOG_S else 0.0
                    if self.fault:
                        want = 0.0
                if want != 0.0:
                    if want != self._sent or now - self._sent_t >= RESEND_S - TICK_S / 2:
                        self._call("rate()", self.impl.rate, want)
                        self.rate_calls += 1
                        self._sent, self._sent_t = want, now
                elif self._sent != 0.0:
                    self._call("stop()", self.impl.stop)
                    self.stop_calls += 1
                    self._sent, self._sent_t = 0.0, now
                if now - poll_t >= POLL_S:
                    poll_t = now
                    self._poll(now)
                self._stop_evt.wait(TICK_S)
        finally:
            self._call("stop()", self.impl.stop)
            self.stop_calls += 1
            self._sent = 0.0
            if callable(getattr(self.impl, "close", None)):
                self._call("close()", self.impl.close)

    def _poll(self, now: float) -> None:
        st = None
        try:
            st = read_status(self.impl)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            if self.errors <= 3 or self.errors % 50 == 0:
                self.log(f"zoom: {self.name} status() failed: {type(e).__name__}: {e}")
        t = time.time()
        if st is not None:
            self.hist.append((t, st["x"]))
            self.min_x, self.max_x = st["min_x"], st["max_x"]
            self.status_t = t
            if self.fault:
                self.log(f"zoom: status back from {self.name} ({st['x']:.1f}x); zoom and tracking at this zoom resume")
                self.fault = None
            if self._log_x is None or (abs(st["x"] - self._log_x) >= 0.1 and t - self._log_t >= 1.0):
                if self._log_x is not None:
                    self.log(f"zoom {st['x']:.1f}x")
                self._log_x, self._log_t = st["x"], t
        elif self.status_t and t - self.status_t > STALE_S and not self.fault:
            self.fault = (f"no zoom status from {self.name} for {t - self.status_t:.1f} s: "
                          "zoom stopped, tracking paused (not guessing the zoom)")
            self.log("ZOOM FAULT: " + self.fault)
            self._call("stop()", self.impl.stop)
            self.stop_calls += 1
            self._sent = 0.0
        elif not self.status_t and not self.fault and t - self._t0 > STALE_S:
            self.fault = f"no zoom status from {self.name} since start"
            self.log("ZOOM FAULT: " + self.fault)


def open_plugin(info: PluginInfo, log: Callable[[str], None] = print) -> ZoomControl:
    """Instantiate a loaded plugin and start its zoom thread."""
    assert info.cls is not None
    zc = ZoomControl(info.cls(), info.name, info.key, log=log)
    zc.start()
    return zc


def probe(info: PluginInfo, timeout: float = 2.0) -> tuple[dict | None, str | None]:
    """One-off check used by the setup / start screens: instantiate, open, status() within
    `timeout` s, close. -> (status, None) or (None, why). Runs the plugin on a short-lived
    thread of its own (no zoom thread is running yet at this point)."""
    if info.cls is None:
        return None, info.error
    box: dict = {}

    def go():
        z = None
        try:
            z = info.cls()
            if callable(getattr(z, "open", None)):
                z.open()
            box["st"] = read_status(z)
        except Exception as e:  # noqa: BLE001
            box["err"] = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}".rstrip(": ")
            box["tb"] = traceback.format_exc(limit=3)
        finally:
            try:
                if z is not None and callable(getattr(z, "close", None)):
                    z.close()
            except Exception:  # noqa: BLE001
                pass

    th = threading.Thread(target=go, daemon=True, name="zoom-probe")
    th.start()
    th.join(timeout)
    if th.is_alive():
        return None, f"no reply within {timeout:.0f} s"
    if "err" in box:
        return None, box["err"]
    return box["st"], None


# ---- check command ----------------------------------------------------------------
#
#     python -m smart_tracker.zoom <plugin name or path> [--wait S]
#
# Loads the plugin, runs it through the real ZoomControl, reads status, zooms in at half speed
# for PULSE_S, stops, reads status again and says whether direction, readout and stop were as
# expected. No head. `phone` (or the path of examples/zoom_plugins/phone.py) opens the Phone
# input first and waits for a phone to open the link.

PULSE_S = 0.8


def _resolve(target: str) -> PluginInfo | None:
    p = Path(target)
    if p.suffix == ".py" or p.exists():
        return load(p.resolve())
    info = find(target)
    if info is not None:
        return info
    from .browsercam import ZOOM_PLUGIN
    return load(ZOOM_PLUGIN) if target == ZOOM_PLUGIN.stem else None


def _open_phone(wait_s: float):
    """The Phone input, opened, with a phone whose browser can zoom; None (said why) if not."""
    import segno

    from .browsercam import WebCamera
    cam = WebCamera(None)
    cam.say = lambda m: None
    cam.start()
    print(f"On the phone, open this link (or scan the code), waiting up to {wait_s:.0f} s:")
    segno.make(cam.phone_url, error="m").terminal(compact=True, border=2)
    print(f"  {cam.phone_url}")
    t0 = time.time()
    while not (cam.state == "connected" and cam.latest()[0] is not None) and time.time() - t0 < wait_s:
        time.sleep(0.2)
    if cam.state != "connected":
        print(f"FAIL  no phone connected within {wait_s:.0f} s ({cam.relay_error or cam.state})")
        return None
    if cam.own_zoom_plugin() is None:
        print("FAIL  a phone connected, but its browser can't zoom: nothing to check")
        return None
    print("Phone connected.")
    return cam


def check(target: str, wait_s: float = 120.0) -> bool:
    info = _resolve(target)
    if info is None:
        found = ", ".join(p.key for p in installed()) or "none"
        print(f"FAIL  no plugin {target!r}: not a file, not in {plugin_dir()} (installed: {found}), not 'phone'")
        return False
    print(f"Plugin: {info.name}  ({info.path})")
    if info.cls is None:
        print(f"FAIL  it doesn't load: {info.error}")
        return False
    from .stickyzoom import caps_of
    print(f"Declares (for sticky zoom): {caps_of(info.cls).text()}"
          + ("" if getattr(info.cls, "speeds", None) else " (nothing declared)"))
    from .browsercam import ZOOM_PLUGIN
    cam = None
    if info.path.resolve() == ZOOM_PLUGIN.resolve():  # the phone's zoom needs the Phone input open
        cam = _open_phone(wait_s)
        if cam is None:
            return False
    zc = ZoomControl(info.cls(), info.name, info.key, log=lambda m: print(f"      log: {m}"))
    zc.start()
    try:
        t0 = time.time()
        while zc.x_now() is None and zc.fault is None and time.time() - t0 < 3.0:
            time.sleep(0.05)
        x0 = zc.x_now()
        if x0 is None:
            print(f"FAIL  readout: no status() within 3 s ({zc.fault or 'see the log lines above'})")
            return False
        print(f"Status before: {x0:.2f}x  (range {zc.min_x:.2f}x - {zc.max_x:.2f}x)")
        if x0 >= zc.max_x - 0.01:
            print("FAIL  already at the longest zoom, can't check zooming in: zoom out a bit and run again")
            return False
        n0 = len(zc.hist)
        print(f"Zooming in at half speed for {PULSE_S:.1f} s, then stop…")
        t0 = time.time()
        while time.time() - t0 < PULSE_S:
            zc.rate(0.5)
            time.sleep(0.1)
        zc.stop()
        polls = len(zc.hist) - n0
        time.sleep(0.6)  # the lens settles, the status catches up
        x1 = zc.x_now()
        time.sleep(1.0)
        x2 = zc.x_now()
        print(f"Status after:  {x2:.2f}x" if x2 is not None else "Status after:  none")
        good = True
        if zc.fault or x1 is None or x2 is None:
            print(f"FAIL  readout: {zc.fault or 'status() stopped answering'}")
            return False
        print(f"OK    readout: {polls} fresh status() readings while zooming, no fault")
        if x1 > x0 * 1.01:
            print(f"OK    direction: zoom in made x go up ({x0:.2f}x -> {x1:.2f}x)")
        elif x1 < x0 / 1.01:
            print(f"FAIL  direction: zoom in made x go DOWN ({x0:.2f}x -> {x1:.2f}x): rate() has its sign reversed, or x does")
            good = False
        else:
            print(f"FAIL  direction: x didn't change ({x0:.2f}x -> {x1:.2f}x): rate() did nothing, or status() doesn't follow the lens")
            good = False
        if abs(x2 - x1) <= 0.01 * x1 and zc.stop_calls >= 1:
            print(f"OK    stop: x held at {x2:.2f}x for 1 s after stop()")
        else:
            print(f"FAIL  stop: x still moving after stop() ({x1:.2f}x -> {x2:.2f}x in 1 s)")
            good = False
        print("All as expected." if good else "Not as expected: see FAIL above.")
        return good
    finally:
        zc.close()
        if cam is not None:
            cam.close()


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m smart_tracker.zoom",
                                 description="Check a zoom plugin: status, a short zoom in, stop, status. No head.")
    ap.add_argument("plugin", help="an installed plugin's name (file name without .py), a path to a .py file, or 'phone'")
    ap.add_argument("--wait", type=float, default=120.0, metavar="S", help="phone: how long to wait for it (s)")
    a = ap.parse_args()
    ok = check(a.plugin, a.wait)
    sys.stdout.flush()
    os._exit(0 if ok else 1)  # the phone input's threads must not hold the exit


if __name__ == "__main__":
    _main()
