"""edelkrone head driver: two HeadONE V2 units (one on pan, one on tilt) joined into one pan-tilt layout,
through the official `edelkrone` SDK (pyproject.toml pins the version). EDELKRONE-DRIVER-PLAN.md.

The contract is smart_tracker/head.py HeadDriver / examples/head_plugins/template.py. Facts from the SDK guide
(edelkrone/doc/ inside the package, v0.1.4) this driver relies on:
  - discover() lists the units in range; a connected unit does not advertise. A unit that is held by the
    edelkrone app on a phone refuses connect() (timed_out).
  - connect(mac=pan, with_modules=[tilt]) joins two HeadONEs; the SDK makes the upright one the unit it
    connects to (the pan unit) and drives both through it. Joined units keep the layout while both stay on.
  - A layout DISSOLVES when a unit is switched off (or its battery runs out); switching it on again does not
    restore it: connect again with with_modules. The SDK never reconnects by itself.
  - move.joystick(pan, tilt) is a speed, -1..1 of the head's maximum; repeated about every 100 ms. With no
    command the head stops by itself after about 1.5 s; an axis set to 0 stops at once. Each call waits for
    the head's answer: measured about 180 ms a call (2026-11-29), so that, not 100 ms, is the real command
    rate (REFRESH_S).
  - status.pose (pan_deg / tilt_deg) updates 4-5 times a second while moving; at rest only with
    device.poll_position() on (this driver turns it on). where_now() answers with the newest of these
    readings and its arrival time, "measured", at rest and while moving (HEAD-WHERE-PLAN.md).
  - The status callback comes about twice as often as the pose changes (~0.1 s apart); while the head moves
    the second one repeats the pose it already sent. A reading's time is when its pose FIRST arrived: a
    repeat while moving is not a new reading (stamping it would say the head was still there ~0.1 s later,
    a history ~0.05 s late on average). At rest a repeat is a fresh reading (it is still there).
    Measured 2026-12-01 against a webcam watching the head (delay-truth-plan.md): the first arrival is
    0.00-0.08 s after the head was really there (0.05 s mean, 34 pan moves), so arrival time is used as is.
  - Commands from one thread per device, never from a tap() callback: one pump thread here does it all.

Not in the SDK or the guide, so measured on the author's heads:
  - The speed: edelkrone publishes none. Measured 2026-11-29 (steady state after the speed-up, pan and tilt,
    both ways, stick 0.001 to 1.0): 32.3 deg/s per unit of stick, a straight line from 0.003 to 0.6 (the top
    end sags a little: pan 31.0, tilt 28.1-28.8 at 1.0). MAX_DPS = 32.0 for both axes, one straight line.
    Below |stick| 0.001 (32 of the SDK's 32000 counts) the head does not move: sent as 0 (MIN_STICK). The
    driver still measures the speed passively whenever the joystick is held near full and logs it
    ("[edelkrone] measured pan ...").
Assumed here and marked UNMEASURED:
  - The signs (which way + turns the camera, which way the pose angle grows): JOY_*_SIGN / POSE_*_SIGN. The
    same passive measurement logs whether the head turned the way these signs say.

Faults: a lost connection to the pan unit, a dissolved layout or a tilt unit that stops answering set
`lost` (with the plain reason, e.g. "Tilt unit lost: check it is on and its battery."): every motion stops
at once and Smart Tracker closes this driver and looks for the head again with a new one, which re-joins
with the stored addresses once both units are back. A unit that does not answer a command sets LINK DOWN
(motion refused) until a fresh reading arrives. Nothing is retried that drives the head.

The head-link log (link_log, smart_tracker/head.py; only while Smart Tracker records a run, logs/head-<stamp>.csv): one row
per joystick call (when its speed was handed over, the call's start and length, the result, the speed and the
stick), per reading (its arrival, pan / tilt, new or a repeat, and what asked for it: through a transport that
reports its writes (below) the request last written, by the SDK thread that wrote it (REQ_SRC: joy / poll /
drive_read / status_poll); on the SDK's own Bluetooth only "in_call" (our joystick call was waiting: its answer, or a
read queued ahead of it in the SDK) or "other"), and per event such a transport reports (W a write going out, A its
answer with the transport's own times, N a notification with its arrival time). Bookkeeping only: nothing sent, and
no timing, depends on it.

The link (EDELKRONE_TRANSPORT, load_transport()): not set or empty = the SDK's own Bluetooth on this computer. Set =
the path of a folder whose transport.py has wrap_sdk(sdk, log) -> the object used in place of the `edelkrone` module
(it must offer discover() / connect() like the SDK). That object may also have `link_label` (the head is then shown
as "edelkrone head via <link_label>") and `trace`, a slot this driver fills with a callable trace(kind, *fields) for
the head-link log: ("W", id, handle, bytes) on the writing thread just before a write goes out, ("A", id, t1_us,
t2_us, status) and ("N", t1_us, handle, bytes) when its answer / a notification arrives (the transport's clock, us).
Any other value fails the connection (HeadNotFound, saying so); it never falls back to Bluetooth.

What is remembered (smart-tracker.json "heads": {"edelkrone": ...}, written by the app): {"pan": address,
"tilt": address}. With both stored, open() joins exactly those two and never guesses another unit.
"""

from __future__ import annotations

import bisect
import importlib.util
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

from smart_tracker.head import WATCHDOG_S, Fault, HeadDriver, HeadNotFound, Limits, Moved, Where, never
from smart_tracker.head_kit import Linear, link_down_fault, lost_fault, measured_move, poll_rest

# -- speeds (see the module docstring) --
MAX_DPS = 32.0
SPEED_SOURCE = "measured 2026-11-29: 32.3 deg/s per unit of stick at 0.003-0.6"
MIN_STICK = 0.001        # |stick| below this (32 SDK counts) is sent as 0 and counts as no motion
# -- signs: UNMEASURED. Driver convention: joystick pan > 0 = camera RIGHT, tilt > 0 = UP; pose pan grows to
# the camera's LEFT, tilt grows UP. SDK value = sign * driver value (joystick); driver pose = sign * SDK pose.
JOY_PAN_SIGN, JOY_TILT_SIGN = 1, 1
POSE_PAN_SIGN, POSE_TILT_SIGN = -1, 1

# joystick re-sent this often while moving. move.joystick() waits for the head's answer, about 180 ms a call
# (measured 2026-11-29), so this is the real rate: the next call goes out when the last one was answered,
# never sooner than REFRESH_S after the last one went out (the SDK asks for ~100 ms; faster is never sent).
# Timing that follows from it: a stop() or a new speed waits behind the call in flight (up to ~REFRESH_S),
# and the watchdog stops the head at most WATCHDOG_S + REFRESH_S after the last joystick() (the head's own
# auto-stop after 1.5 s without a command stays behind both).
REFRESH_S = 0.18
# the safe zone's stopping time (Limits.stop_s, smart_tracker/head.py), per axis (pan, tilt): from the time of the newest
# reading to the head being still = the reading's lateness (~0.05 s) + the longest wait before a stop goes out
# behind the call in flight (calls answered in 0.09-0.29 s, 2026-12-03 log) + dead time (0.055-0.07 s pan, 0.14-0.16
# s tilt when joined) + the stick lag (tau 0.05 s), as measured on the test rig (2026-12-03 reversal tests, ANALYSIS-2.md 5a).
# Upper ends on purpose (a stop must not come short), not the fitted means a model of the head would use.
STOP_LATE_S, STOP_WAIT_S, STOP_DEAD_S, STOP_LAG_S = 0.05, 0.30, (0.07, 0.16), 0.05
STOP_S = tuple(round(STOP_LATE_S + STOP_WAIT_S + d + STOP_LAG_S, 3) for d in STOP_DEAD_S)  # (0.47, 0.56)
POSE_POLL_S = 0.25       # device.poll_position(every=...): the pose also at rest
POSE_STALE_S = 1.0       # pose() / where_now() are None when the last reading is older than this
POSE_HISTORY = 64        # readings kept for where_now(at=...) (~13 s at 5 a second)
REST_AFTER_S = 0.3       # pose() is None this long after the last motion command
DISCOVER_S = 6.0         # first connect: how long discover() listens
CONNECT_SEARCH_S = 12.0  # connect(timeout=...): the search for the units only
MODULES_SILENT_S = 1.0   # modules_responding False this long = the tilt unit stopped answering
ERRORS_TO_LOST = 3       # this many failed commands in a row = the connection is gone
# passive speed measurement: |stick| >= MEASURE_STICK held >= MEASURE_MIN_S (after MEASURE_SKIP_S of start-up)
MEASURE_STICK, MEASURE_MIN_S, MEASURE_SKIP_S = 0.9, 1.0, 0.3
# slow end: asked to move but the pose did not change STALL_EPS_DEG in STALL_S; only said where the motion
# expected in that window (slowest stick of the episode x MAX_DPS x STALL_S) is at least STALL_MIN_DEG, so a
# stick under about 0.003 (0.1 deg/s) never says it falsely
STALL_S, STALL_EPS_DEG, STALL_MIN_DEG = 1.0, 0.05, 0.1
# move_by (a turn by an amount): a proportional loop on the measured angle through the joystick (smart_tracker/head_kit.py
# measured_move), never the SDK's move-to (stored pose slots only; it may not start within about 3 deg of the
# pose). Speed = MOVE_GAIN x the angle still to go (1/s), clipped to the head's speeds; done within MOVE_TOL_DEG
# on each axis; a stall (no MOVE_STALL_EPS_DEG of progress in MOVE_STALL_S) stops it, not done. No time limit and
# no model of the head's slow start (50 % of the speed after 1 s): the loop sees what the head reports. The gain is
# low enough that the readings' age (~0.3 s) and the slow start do not make it overshoot (checked on the
# simulated head that models them, smart_tracker/sim.py LIVE_*).
MOVE_GAIN, MOVE_TOL_DEG, MOVE_STALL_S, MOVE_STALL_EPS_DEG = 0.8, 0.3, 1.5, 0.05

# The joystick calls' length (out -> answered), for the status: the median and MAD of the last CALL_WINDOW calls
# (robust to a single slow call; the BLE call length varies, 0.09-0.29 s); before any call: these defaults.
CALL_DEFAULT_S, CALL_SD_DEFAULT_S, CALL_WINDOW = 0.17, 0.054, 31
SENT_KEEP = 128          # sent commands kept for sent() (~20 s at 6 a second)
# the head-link log's request tags: the thread that wrote a request (the SDK names its workers "<kind>:<unit>")
REQ_SRC = {"edelkrone-pump": "joy", "position": "poll", "drive-position": "drive_read", "status": "status_poll"}

TILT_LOST = "Tilt unit lost: check it is on and its battery."
PAN_LOST = "Pan unit lost: check it is on and its battery."

# the link (the module docstring): the variable, the file in its folder, and that file's entry function
TRANSPORT_ENV = "EDELKRONE_TRANSPORT"
TRANSPORT_FILE = "transport.py"
TRANSPORT_ENTRY = "wrap_sdk"
_transports: dict[str, object] = {}  # transport.py's resolved path -> its module, loaded once per process


def load_transport(value: str | None = None):
    """EDELKRONE_TRANSPORT (or `value`) -> None when not set or empty (the SDK's own Bluetooth), else the entry
    function wrap_sdk(sdk, log) of the transport.py in that folder. Raises HeadNotFound when there is none; never
    falls back to Bluetooth. Loads the file by its path under a private module name, once per process (a driver
    re-opened after a fault gets the same module, so a transport it keeps open is reused); sys.path is untouched."""
    if value is None:
        value = os.environ.get(TRANSPORT_ENV, "")
    if not value:
        return None

    def missing(detail: str) -> HeadNotFound:
        return HeadNotFound("this Mac", f"{TRANSPORT_ENV} is set to {value}, but no transport was found there "
                                        f"({detail}).")
    folder = Path(value).expanduser()
    if not folder.is_dir():
        raise missing("no such folder")
    path = folder / TRANSPORT_FILE
    if not path.is_file():
        raise missing(f"no {TRANSPORT_FILE} in it")
    key = str(path.resolve())
    mod = _transports.get(key)
    if mod is None:
        name = f"_edelkrone_transport_{len(_transports)}"
        try:
            spec = importlib.util.spec_from_file_location(name, key)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            sys.modules.pop(name, None)
            raise HeadNotFound("this Mac", f"{TRANSPORT_ENV} is set to {value}, but its {TRANSPORT_FILE} could not "
                                           f"be loaded ({type(e).__name__}: {e}).") from e
        _transports[key] = mod
    fn = getattr(mod, TRANSPORT_ENTRY, None)
    if not callable(fn):
        raise missing(f"its {TRANSPORT_FILE} has no {TRANSPORT_ENTRY}()")
    return fn


def tail(mac: str | None) -> str:
    """The last 4 hex digits of an address, for the terminal and the page ("…7B2D")."""
    return "…" + "".join(ch for ch in (mac or "") if ch.isalnum())[-4:].upper() if mac else "?"


def layout_name(x) -> str:
    """An SDK layout (EdlSetup, a string or None) -> "pan_tilt" / "none"."""
    if x is None:
        return "none"
    return str(getattr(x, "name", x)).lower()


def is_headone(name: str | None) -> bool:
    return "".join((name or "").lower().split()).startswith("headone")


def reason_of(e: BaseException) -> str:
    return str(getattr(e, "reason", "") or type(e).__name__)


def wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


class _AxisWatch:
    """Passive per-axis checks on what the user drives (never sends anything):
    - the real speed when the stick is held near full for >= MEASURE_MIN_S, and whether the head turned the
      way the driver's signs say;
    - the slow end: asked to move but the pose did not change for STALL_S (once per episode), only where the
      motion expected in that window is clearly measurable (STALL_MIN_DEG)."""

    def __init__(self, axis: str, log, expect: int, max_dps: float = MAX_DPS):
        self.axis, self.log, self.max_dps = axis, log, max_dps
        self.expect = expect  # +1: a + joystick makes the driver pose grow (tilt); -1: shrink (pan)
        self.meas: dict | None = None
        self.stall: dict | None = None
        self.measured_dps: float | None = None
        self.reversed: bool | None = None

    def feed(self, now: float, cmd: float, angle: float | None, changed_t: float) -> None:
        sgn = (cmd > 0) - (cmd < 0)
        # -- speed --
        m = self.meas
        if m is not None and (abs(cmd) < MEASURE_STICK or sgn != m["sgn"]):
            self._finish(m)
            m = self.meas = None
        if abs(cmd) >= MEASURE_STICK and angle is not None:
            if m is None:
                m = self.meas = {"sgn": sgn, "t0": now, "a0": None, "ta0": 0.0, "a1": None, "ta1": 0.0, "sticks": []}
            m["sticks"].append(abs(cmd))
            if now - m["t0"] >= MEASURE_SKIP_S and changed_t >= m["t0"] + MEASURE_SKIP_S:
                if m["a0"] is None:
                    m["a0"], m["ta0"] = angle, changed_t
                elif changed_t > m["ta1"]:
                    m["a1"], m["ta1"] = angle, changed_t
        # -- slow end --
        s = self.stall
        if s is not None and (sgn == 0 or sgn != s["sgn"]):
            s = self.stall = None
        if sgn != 0 and angle is not None:
            if s is None:
                s = self.stall = {"sgn": sgn, "t0": now, "a0": angle, "done": False, "min": abs(cmd)}
            s["min"] = min(s["min"], abs(cmd))
            if not s["done"]:
                if abs(angle - s["a0"]) >= STALL_EPS_DEG:
                    s["done"] = True  # it moves: nothing to say in this episode
                elif now - s["t0"] >= STALL_S:
                    s["done"] = True
                    if s["min"] * self.max_dps * STALL_S >= STALL_MIN_DEG:  # else too slow to see in the window
                        self.log(f"[edelkrone] {self.axis} asked to move (stick {s['min']:.3g}) but the pose did not "
                                 f"change in {now - s['t0']:.1f} s: below the head's start speed?")

    def end(self) -> None:
        if self.meas is not None:
            self._finish(self.meas)
        self.meas = self.stall = None

    def _finish(self, m: dict) -> None:
        if m["a0"] is None or m["a1"] is None:
            return
        dt = m["ta1"] - m["ta0"]
        if dt < MEASURE_MIN_S:
            return
        delta = m["a1"] - m["a0"]
        rate = abs(delta) / dt
        stick = sum(m["sticks"]) / len(m["sticks"])
        went = (delta > 0) - (delta < 0)
        rev = went != 0 and went != m["sgn"] * self.expect
        self.measured_dps, self.reversed = round(rate, 1), rev
        self.log(f"[edelkrone] measured {self.axis} {rate:.1f} deg/s at stick {stick:.2f} ({dt:.1f} s)"
                 + (f"; the head turned the OTHER way than this driver's {self.axis} sign assumes" if rev else ""))


class Head(HeadDriver):
    name = "edelkrone"
    label = "edelkrone head"
    not_found_hint = ("Check both HeadONE units are switched on, within Bluetooth range of this Mac, and not "
                      "connected to the edelkrone app on a phone.")
    max_pan_dps = MAX_DPS
    max_tilt_dps = MAX_DPS
    speed_source = SPEED_SOURCE
    LAT_S = 0.35
    tilt_range: tuple[float, float] | None = None  # no tilt travel known (the HeadONE has no limit in firmware)
    level_tilt: float | None = None
    # its states (the app sees them as one `fault`): LINK DOWN (a command not answered; clears on a fresh reading),
    # lost (the connection or the layout gone for good)
    link_down: str | None = None
    lost: str | None = None
    sdk = None  # the `edelkrone` module (imported in open()); tests put a fake here

    def __init__(self, saved: dict | None = None, log=print):
        super().__init__(saved, log)
        self.dev = None
        self.info: dict = {}
        self.pan_mac: str | None = None
        self.tilt_mac: str | None = None
        self.paired = False           # both units joined in one pan_tilt layout
        self.tilt_note = ""           # why there is no tilt, in plain words ("" when paired)
        self.joined_layout = "none"
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._want = (0.0, 0.0)       # driver units, what the callers want
        self._want_t = 0.0
        self._on_air = (0.0, 0.0)     # what the head was last told (driver units)
        self._last_send = 0.0
        self._last_move_t = 0.0       # when a non-zero command was last on air
        self._zero_req = False
        self._closed = True
        self._thread: threading.Thread | None = None
        self._status = None
        self._status_t = 0.0          # arrival of the last reading
        self._raw: tuple | None = None  # (pan_sdk, tilt_sdk) of the last reading
        self._hist: deque[tuple[float, float, float]] = deque(maxlen=POSE_HISTORY)  # (t, pan, tilt) driver pose
        self._sent: deque[tuple[float, float, float]] = deque(maxlen=SENT_KEEP)  # (t out, pan, tilt deg/s) sent()
        self._calls, self._call_mean, self._call_var, self._call_sd = 0, CALL_DEFAULT_S, CALL_SD_DEFAULT_S ** 2, CALL_SD_DEFAULT_S
        self._call_hist: deque[float] = deque(maxlen=CALL_WINDOW)
        self._chg_t = [0.0, 0.0]      # when the pan / tilt reading last changed
        self._conn_dropped = False
        self._modules_silent_t = 0.0  # since when modules_responding is False (0 = it isn't)
        self._err_run = 0
        self._link_down_t = 0.0
        self.errors = 0
        self.watchdog_stops = 0
        self._unwrapped: list[float | None] = [None, None]   # driver pose, continuous (no 360 wrap)
        self._last_driver_pose: tuple[float, float] | None = None
        self._seen_t = 0.0
        # the head-link log only (never read by the pump's decisions): when the want was first handed (perf_counter),
        # whether it still waits to be sent, wants replaced unsent, the joystick call in flight (its perf_counter
        # start, 0 = none), the newest request a tracing transport wrote (tag, perf_counter)
        self._want_pc, self._pending, self._replaced, self._call_pc = 0.0, False, 0, 0.0
        self._req_src, self._req_pc = "other", 0.0
        self._traced = None  # the EDELKRONE_TRANSPORT object whose trace slot is ours (the module docstring)
        self.watch = (_AxisWatch("pan", self.log, -1, self.max_pan_dps), _AxisWatch("tilt", self.log, +1, self.max_tilt_dps))

    # -- identity --------------------------------------------------------------------
    def describe(self) -> str:
        if self.dev is None:
            return self.label
        if self.paired:
            return f"{self.label} (HeadONE V2 pan {tail(self.pan_mac)} + tilt {tail(self.tilt_mac)})"
        return f"{self.label} (HeadONE V2 {tail(self.pan_mac)}, pan only: {self.tilt_note})"

    def remember(self) -> dict:
        if self.pan_mac and self.tilt_mac:
            return {"pan": self.pan_mac, "tilt": self.tilt_mac}
        return dict(self.saved)

    # -- opening ---------------------------------------------------------------------
    def open(self) -> None:
        if self.sdk is None:
            try:
                import edelkrone  # importing opens nothing; connect()/discover() do
            except ImportError as e:
                raise HeadNotFound("this Mac", "the edelkrone SDK isn't installed in Smart Tracker's Python "
                                               "(.venv/bin/python -m pip install edelkrone==0.1.4)") from e
            type(self).sdk = edelkrone
        sdk = self.sdk
        if getattr(sdk, "__name__", "") == "edelkrone":  # the real SDK only (tests pass a fake)
            wrap = load_transport()  # EDELKRONE_TRANSPORT (the module docstring); None = the SDK's own Bluetooth
            if wrap is not None:
                sdk = self.sdk = wrap(sdk, self.log)
                via = getattr(sdk, "link_label", None)
                if via:
                    self.label = f"{type(self).label} via {via}"
                if hasattr(sdk, "trace"):
                    self._traced = sdk
                    sdk.trace = self._transport_trace
        pan, tilt = self.saved.get("pan"), self.saved.get("tilt")
        self.log(f"[edelkrone] max speeds pan {self.max_pan_dps:g} / tilt {self.max_tilt_dps:g} deg/s: {SPEED_SOURCE}")
        if pan and tilt:
            self.log(f"[edelkrone] joining the stored units: pan {tail(pan)} + tilt {tail(tilt)}")
            dev = self._connect(mac=pan, with_modules=[tilt], pan=pan, tilt=tilt)
            self._adopt(dev, tilt_mac=tilt)
        else:
            self._first_connect(sdk)
        self._start()

    def _first_connect(self, sdk) -> None:
        """Nothing stored: discover, then join the two HeadONEs (or take a layout they already form)."""
        try:
            seen = list(sdk.discover(seconds=DISCOVER_S))
        except Exception as e:  # noqa: BLE001
            raise HeadNotFound("Bluetooth", self._why(e, None, None)) from e
        heads = [s for s in seen if is_headone(getattr(s, "name", ""))]
        self.log("[edelkrone] discover: " + ("; ".join(
            f"{s.name} {tail(s.mac)} {s.signal} dBm {layout_name(s.layout)}"
            + (f" + {', '.join(s.modules)}" if s.modules else "") for s in heads) or "no HeadONE in range"))
        held = [s for s in heads if layout_name(s.layout) == "group_member"]
        formed = [s for s in heads if layout_name(s.layout) == "pan_tilt"]
        alone = [s for s in heads if layout_name(s.layout) in ("none", "pan_only", "tilt_only")]
        if formed:
            s = formed[0]
            self.log(f"[edelkrone] {tail(s.mac)} already leads a pan_tilt layout: connecting to it")
            dev = self._connect(mac=s.mac, with_modules=None, pan=s.mac, tilt=None)
            mods = getattr(dev, "_modules", None) or []  # the SDK's joined units (no public address list)
            tilt_mac = None
            for m in mods:
                try:
                    tilt_mac = ":".join(f"{b:02X}" for b in m.adv_data.mac)
                except Exception:  # noqa: BLE001
                    pass
            if tilt_mac is None:
                self.log("[edelkrone] the tilt unit's address could not be read: it is not remembered this time")
            self._adopt(dev, tilt_mac=tilt_mac, formed=True)
            return
        if len(alone) == 2:
            a, b = alone
            self.log(f"[edelkrone] joining {tail(a.mac)} and {tail(b.mac)} (the SDK takes the upright one as pan)")
            dev = self._connect(mac=a.mac, with_modules=[b.mac], pan=None, tilt=None)
            info_mac = str(getattr(dev.info, "mac", a.mac))
            other = b.mac if info_mac.upper() == a.mac.upper() else a.mac
            self._adopt(dev, tilt_mac=other)
            return
        if len(alone) == 1:
            s = alone[0]
            note = "tilt unit not found"
            self.log(f"[edelkrone] only one HeadONE in range ({tail(s.mac)}): connecting pan only, {note}")
            dev = self._connect(mac=s.mac, with_modules=None, pan=s.mac, tilt=None)
            self._adopt(dev, tilt_mac=None, note=note)
            return
        if len(alone) > 2:
            raise HeadNotFound("Bluetooth", f"{len(alone)} HeadONE units are in range ("
                               + ", ".join(tail(s.mac) for s in alone) + "): Smart Tracker doesn't guess which two "
                               "are this head. Switch off the ones that aren't, then look again.")
        if held:
            raise HeadNotFound("Bluetooth", "the HeadONE units are connected to something else (the edelkrone app "
                                            "on a phone?): close that connection, then look again.")
        raise HeadNotFound("Bluetooth", "no HeadONE unit was found. " + self.not_found_hint)

    def _connect(self, *, mac: str, with_modules, pan, tilt):
        try:
            return self.sdk.connect(mac=mac, with_modules=with_modules, timeout=CONNECT_SEARCH_S)
        except Exception as e:  # noqa: BLE001
            why = self._why(e, pan or mac, tilt or (with_modules[0] if with_modules else None))
            self.log(f"[edelkrone] connect failed: {reason_of(e)}: {e}")
            raise HeadNotFound("Bluetooth", why) from e

    def _why(self, e: BaseException, pan: str | None, tilt: str | None) -> str:
        r, msg = reason_of(e), str(e)
        if r == "not_found" and tilt and "modules were not seen" in msg:
            return f"the tilt unit ({tail(tilt)}) wasn't found: check it is on and its battery."
        if r == "not_found":
            return (f"the pan unit ({tail(pan)}) wasn't found: check it is on, its battery, and that it isn't "
                    f"connected to the edelkrone app on a phone." if pan else "no HeadONE unit was found.")
        if r == "timed_out" and "could not start the scan" in msg:
            return "Bluetooth on this Mac did not start searching in time; Smart Tracker looks again by itself."
        if r == "timed_out":
            return ("a HeadONE was found but refused the connection: it is probably connected to the edelkrone "
                    "app on a phone. Close the app, then look again.")
        if r == "layout_refused":
            return (f"the tilt unit ({tail(tilt)}) did not join the pan unit: switch both HeadONEs off and on, "
                    f"then look again." if tilt else f"the HeadONEs did not join: switch both off and on. ({msg})")
        if r == "no_permission":
            return "this terminal has no Bluetooth permission (System Settings > Privacy & Security > Bluetooth)."
        if r == "no_radio":
            return "Bluetooth is off, or this Mac has no Bluetooth adapter."
        return f"{r}: {msg}"

    def _adopt(self, dev, *, tilt_mac: str | None, note: str = "", formed: bool = False) -> None:
        """connect() worked: check what came back, tap the readings, keep the addresses."""
        try:
            info = dev.info
            d = info.to_dict() if hasattr(info, "to_dict") else dict(vars(info))
            axes = sorted(layout_name(a) for a in (getattr(info, "axes", None) or []))
            lay = layout_name(getattr(info, "layout", None))
            d = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in d.items()}
            d["axes"], d["layout"] = axes, lay
            want_pair = tilt_mac is not None or formed
            if want_pair and (lay != "pan_tilt" or "pan" not in axes or "tilt" not in axes):
                raise HeadNotFound("Bluetooth", f"the HeadONEs joined as {lay} with axes {axes}, not as pan + tilt: "
                                                f"switch both off and on, then look again.")
            if not want_pair and "pan" not in axes:
                raise HeadNotFound("Bluetooth", f"the only HeadONE found ({tail(d.get('mac'))}) is mounted for tilt "
                                                f"(axes {axes}): the pan unit wasn't found.")
            dev.status_updates.tap(self._on_status)
            dev.connection_changes.tap(self._on_conn)
            dev.poll_position(every=POSE_POLL_S)
        except BaseException:
            try:
                dev.move.stop(settle=0)
            finally:
                dev.disconnect()
            raise
        self.dev, self.info = dev, d
        self.pan_mac = str(d.get("mac") or "") or None
        self.tilt_mac = tilt_mac
        self.paired = want_pair
        self.joined_layout = lay
        self.tilt_note = "" if want_pair else (note or "tilt unit not found")
        self._on_status(dev.status)
        self.log(f"[edelkrone] connected: {d.get('name')} {tail(self.pan_mac)} firmware {d.get('firmware')} "
                 f"radio {d.get('radio_firmware')} ok={d.get('firmware_ok')} layout {lay} axes {axes}"
                 + (f", tilt unit {tail(tilt_mac)}" if tilt_mac else "") + ("" if want_pair else f" ({self.tilt_note})"))

    def _start(self) -> None:
        self._closed = False
        self._thread = threading.Thread(target=self._pump, daemon=True, name="edelkrone-pump")
        self._thread.start()

    # -- SDK callbacks: store only (no commands from here) -------------------------------
    def _on_status(self, st) -> None:
        if st is None:
            return
        now = time.time()
        self._status, self._status_t = st, now
        pose = getattr(st, "pose", None)
        pan, tilt = getattr(pose, "pan_deg", None), getattr(pose, "tilt_deg", None)
        if pan is None and tilt is None:
            return
        raw, old = (pan, tilt), self._raw
        for i in (0, 1):
            if old is None or raw[i] != old[i]:
                self._chg_t[i] = now
        self._raw = raw
        dp = self._driver_pose()
        if dp is None:
            return
        h = self._hist
        moving = self._on_air != (0.0, 0.0) or now - self._last_move_t < REST_AFTER_S \
            or bool(getattr(st, "is_moving", False))
        new = not (h and moving and (h[-1][1], h[-1][2]) == dp)
        if self.link_log is not None:
            if self._traced is not None:  # the request in flight is the last one the transport wrote (the SDK's one gate)
                src, pc0 = self._req_src, self._req_pc
            else:  # the SDK's own Bluetooth: only whether our joystick call was waiting (its answer, or a read queued ahead)
                src, pc0 = ("in_call" if self._call_pc else "other"), 0.0
            self._row({"t": now, "event": "read", "src": src,
                       "req_ms": (time.perf_counter() - pc0) * 1000 if pc0 else None,
                       "pan_deg": dp[0], "tilt_deg": dp[1], "new": int(new)})
        if not new:
            return  # a repeat while moving: not a new reading (the module docstring)
        h.append((now, dp[0], dp[1]))

    def _on_conn(self, up: bool) -> None:
        if not up and not self._closed:
            self._conn_dropped = True
            self._wake.set()

    # -- the interface ---------------------------------------------------------------
    def joystick(self, pan: float, tilt: float) -> None:
        if self._closed or self.lost or self.link_down:
            if self._on_air != (0.0, 0.0):
                self.stop()
            return

        def c(x) -> float:
            try:
                x = float(x)
            except (TypeError, ValueError):
                return 0.0
            if not math.isfinite(x) or abs(x) < MIN_STICK:  # below the head's slowest speed: no motion
                return 0.0
            return max(-1.0, min(1.0, x))
        p, t = c(pan), c(tilt) if self.paired else 0.0
        with self._lock:
            self._handed((p, t))
            self._want, self._want_t = (p, t), time.time()
            change = (p, t) != self._on_air
        if change:
            self._wake.set()

    def stop(self) -> None:
        try:
            with self._lock:
                self._handed((0.0, 0.0))
                self._want, self._want_t = (0.0, 0.0), 0.0
                if self._on_air == (0.0, 0.0) and time.time() - self._last_move_t > 2.0:
                    return  # cheap when stopped
                self._zero_req = True
            self._wake.set()
        except Exception:  # noqa: BLE001 - never raises
            pass

    @property
    def limits(self) -> Limits:
        return Limits((self.max_pan_dps, self.max_tilt_dps), (MIN_STICK * self.max_pan_dps, MIN_STICK * self.max_tilt_dps),
                      self.tilt_range, self.level_tilt, self.LAT_S, (None, None), STOP_S)

    def sent(self, since: float) -> list[tuple[float, float, float]]:
        """The joystick calls that went out (and were answered) after `since`, stamped when they went out."""
        return [c for c in list(self._sent) if c[0] > since]

    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        """A speed -> the stick: deg/s / MAX_DPS (continuous speeds: the closest is the speed itself)."""
        self.joystick(*Linear(self.max_pan_dps, self.max_tilt_dps).to_stick(pan_dps, tilt_dps))

    def move_by(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, *, take_s: float | None = None,
                cancel=never, via=None) -> Moved:
        """The loop on the measured angle (see MOVE_GAIN); take_s is not used: it takes as long as the head needs.
        Pan only (no tilt unit): the tilt part is not moved."""
        return measured_move(self, pan_deg, tilt_deg if self.paired else 0.0, cancel=cancel, via=via, rest=self.pose,
                             gain=MOVE_GAIN, tol_deg=MOVE_TOL_DEG, stall_s=MOVE_STALL_S,
                             stall_eps_deg=MOVE_STALL_EPS_DEG)

    def air_rate(self) -> tuple[float, float]:
        if self.link_down or self.lost or self._closed:
            return 0.0, 0.0
        p, t = self._on_air
        return p * self.max_pan_dps, t * self.max_tilt_dps

    def _driver_pose(self) -> tuple[float, float] | None:
        r = self._raw
        if r is None or r[0] is None:
            return None
        pan = (POSE_PAN_SIGN * float(r[0])) % 360.0
        if not self.paired:
            return pan, 0.0
        if r[1] is None:
            return None
        return pan, POSE_TILT_SIGN * float(r[1])

    def pose(self) -> tuple[float, float] | None:
        """At rest only (the contract): None while a command is on air, REST_AFTER_S after it, while the head
        says it moves, with the link down or lost, or when the last reading is stale."""
        if self._closed or self.lost or self.link_down:
            return None
        now = time.time()
        if self._on_air != (0.0, 0.0) or now - self._last_move_t < REST_AFTER_S:
            return None
        if now - self._status_t > POSE_STALE_S:
            return None
        if getattr(self._status, "is_moving", False):
            return None
        return self._driver_pose()

    def last_reported(self) -> Where | None:
        """Its newest reading (while moving and at rest), however old; None before any or once lost / closed."""
        if self._closed or self.lost:
            return None
        h = self._hist
        return Where(h[-1][1], h[-1][2], h[-1][0], True) if h else None

    def wait_rest(self, timeout: float, cancel=never) -> Where | None:
        """At rest: nothing on air for REST_AFTER_S, the head says it is not moving, a fresh reading (pose())."""
        p = poll_rest(self.pose, timeout, cancel)
        return None if p is None else self.last_reported()

    def where_now(self, at: float | None = None) -> Where | None:
        """MEASURED: the newest reading the head sent (status.pose, ~4-5 a second while moving, every
        POSE_POLL_S at rest) and when it arrived, at rest and while moving. `at`: the reading around that
        time, interpolated between the two either side (never past the newest: t then says which). None
        with no reading, a stale one (POSE_STALE_S), the link down or lost."""
        if self._closed or self.lost or self.link_down:
            return None
        h = list(self._hist)
        # stale: the head has not reported for POSE_STALE_S (a repeat while moving is not in the history, but it
        # shows the head is still answering)
        if not h or time.time() - max(h[-1][0], self._status_t) > POSE_STALE_S:
            return None
        if at is None or at >= h[-1][0]:
            t, pan, tilt = h[-1]
            return Where(pan, tilt, t, True)
        i = bisect.bisect_right([r[0] for r in h], at)
        if i == 0:
            t, pan, tilt = h[0]
            return Where(pan, tilt, t, True)
        (ta, pa, qa), (tb, pb, qb) = h[i - 1], h[i]
        k = (at - ta) / (tb - ta) if tb > ta else 1.0
        dpan = ((pb - pa + 180.0) % 360.0) - 180.0
        return Where((pa + k * dpan) % 360.0, qa + k * (qb - qa), at, True)

    def status(self) -> dict:
        st = self._status
        return {
            "driver": self.name, "label": self.label, "units": {"pan": tail(self.pan_mac), "tilt": tail(self.tilt_mac)},
            "paired": self.paired, "tilt_note": self.tilt_note or None, "layout": self.joined_layout,
            "layout_now": layout_name(getattr(st, "layout", None)) if st is not None else None,
            "info": self.info, "battery_pan_unit": getattr(st, "battery_percent", None),
            "activity": layout_name(getattr(st, "activity", None)) if st is not None else None,
            "moving": self._on_air != (0.0, 0.0), "on_air": self._on_air,
            "max_dps": [self.max_pan_dps, self.max_tilt_dps], "speed_source": SPEED_SOURCE,
            "measured_dps": {w.axis: w.measured_dps for w in self.watch},
            "sign_reversed": {w.axis: w.reversed for w in self.watch},
            "telemetry": dict(self.telemetry), "link_down": self.link_down, "lost": self.lost,
            "errors": self.errors, "watchdog_stops": self.watchdog_stops,
            # the joystick calls' length (out -> returned): their running statistics
            "drive": {"calls": self._calls,
                      "call_ms_mean": round(self._call_mean * 1000, 1), "call_ms_sd": round(self._call_sd * 1000, 1)},
        }

    def close(self) -> None:
        """Stop, then disconnect (disconnecting alone does not stop the head). Idempotent."""
        if self._closed and self.dev is None:
            return
        self.stop()
        self._closed = True
        self._wake.set()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(2.0)
        if self._traced is not None and self._traced.trace == self._transport_trace:  # a newer driver may own it
            self._traced.trace = None
        dev, self.dev = self.dev, None
        if dev is not None:
            try:
                dev.move.stop(settle=0)  # never raises (SDK)
            except Exception:  # noqa: BLE001
                pass
            try:
                dev.disconnect()
            except Exception:  # noqa: BLE001
                pass

    # -- the pump: the only thread that talks to the device ------------------------------
    def _handed(self, w: tuple[float, float]) -> None:
        """Under self._lock, just before _want becomes w (joystick() / stop()): the head-link log's bookkeeping only
        (a want still waiting to be sent and now overwritten by a different one counts as replaced)."""
        if w != self._want:
            self._replaced += self._pending
            self._want_pc = time.perf_counter()
        self._pending = w != self._on_air

    def _row(self, row: dict) -> None:
        """One event to the head-link log (link_log), if one is set. Never raises."""
        lg = self.link_log
        if lg is not None:
            try:
                lg(row)
            except Exception:  # noqa: BLE001 - the log never disturbs the head
                pass

    def _transport_trace(self, kind: str, *f) -> None:
        """The transport's events (its trace slot, the module docstring) -> the head-link log (rows esp_W / esp_A /
        esp_N, the log's names for them); a W also says which request is in flight (the thread writing it, REQ_SRC).
        Never raises."""
        try:
            now = time.time()
            if kind == "W":
                name = threading.current_thread().name.split(":")[0]
                self._req_src, self._req_pc = REQ_SRC.get(name, name), time.perf_counter()
                if self.link_log is not None:
                    self._row({"t": now, "event": "esp_W", "src": self._req_src, "id": f[0], "handle": f[1],
                               "bytes": f[2]})
            elif self.link_log is None:
                return
            elif kind == "A":
                self._row({"t": now, "event": "esp_A", "id": f[0], "esp_t1_us": f[1], "esp_t2_us": f[2],
                           "result": f[3]})
            elif kind == "N":
                self._row({"t": now, "event": "esp_N", "esp_t1_us": f[0], "handle": f[1], "bytes": f[2]})
        except Exception:  # noqa: BLE001
            pass

    def _send(self, want: tuple[float, float], want_pc: float = 0.0, why: str = "") -> bool:
        """One move.joystick() call; it returns when the head has answered (~REFRESH_S). want_pc / why: for the
        head-link log only (when the want was handed, perf_counter; change / refresh / stop)."""
        sp, stl = JOY_PAN_SIGN * want[0], JOY_TILT_SIGN * want[1]
        t_out = time.time()
        pc0 = self._call_pc = time.perf_counter()

        def joy_row(result: str) -> None:
            if self.link_log is not None:
                self._row({"t": t_out, "event": "joy", "src": why, "result": result,
                           "want_ms": (pc0 - want_pc) * 1000 if want_pc else None,
                           "call_ms": (time.perf_counter() - pc0) * 1000,
                           "pan_dps": want[0] * self.max_pan_dps, "tilt_dps": want[1] * self.max_tilt_dps,
                           "pan_stick": sp, "tilt_stick": stl, "replaced": self._replaced})
        # sent() shows the command from the moment it goes out (the observer counts its dead time from here; the
        # call itself blocks ~0.17 s, and the head acts on it before it returns). A failed call ends in LINK DOWN
        # or lost, which stops the follow's use of it anyway.
        self._sent.append((t_out, want[0] * self.max_pan_dps, want[1] * self.max_tilt_dps))
        try:
            if self.paired:
                self.dev.move.joystick(pan=sp, tilt=stl)
            else:
                self.dev.move.joystick(pan=sp)
        except Exception as e:  # noqa: BLE001
            r = reason_of(e)
            self._call_pc = 0.0
            joy_row(r)
            self.errors += 1
            self._err_run += 1
            self.log(f"[edelkrone] joystick failed: {r}: {e}")
            if r in ("not_connected", "closed", "dropped") or self._err_run >= ERRORS_TO_LOST:
                self._set_lost(PAN_LOST if r in ("not_connected", "closed", "dropped") else
                               f"The head stopped answering ({r}): check both units are on and their batteries.")
            else:
                self._set_link_down(f"LINK DOWN: the head did not answer a command ({r})")
            return False
        self._err_run = 0
        d = time.time() - t_out  # this call's length (the radio's speed now)
        self._call_pc = 0.0
        joy_row("ok")
        self._calls += 1
        # robust running statistics (review R2-B2): the median and the MAD of the last CALL_WINDOW calls (Huber,
        # Robust Statistics, 1981), so one slow call moves neither, and a lasting change shows within ~half a window
        self._call_hist.append(d)
        h = sorted(self._call_hist)
        med = h[len(h) // 2]
        mad = sorted(abs(x - med) for x in h)[len(h) // 2]
        self._call_mean, self._call_sd = med, max(0.005, 1.4826 * mad)
        self._call_var = self._call_sd ** 2
        self._last_send = t_out  # when it went out: the next one REFRESH_S after it (or when this one was answered)
        self._on_air = want
        if want != (0.0, 0.0):
            self._last_move_t = time.time()
        return True

    def _set_link_down(self, why: str) -> None:
        if self.link_down is not None:
            return
        with self._lock:
            self._want, self._want_t = (0.0, 0.0), 0.0
            self._on_air = (0.0, 0.0)  # unknown now: the head stops by itself within ~1.5 s
            self.link_down, self._link_down_t = why, time.time()
        self._sent.append((time.time(), 0.0, 0.0))  # the head stops by itself (~1.5 s); sent() says so (review L1)
        self.log(f"[edelkrone] {why}: motion refused until the head reports again")
        self._callback(True, why)

    def _set_lost(self, why: str) -> None:
        if self.lost is not None:
            return
        with self._lock:
            self._want, self._want_t = (0.0, 0.0), 0.0
            was, self._on_air = self._on_air, (0.0, 0.0)
        self.lost = why
        if self.dev is not None:
            try:
                self.dev.move.stop(settle=0)  # all motion stops at once (never raises)
            except Exception:  # noqa: BLE001
                pass
        self.log(f"[edelkrone] {why} (motion stopped" + (f"; was driving {was}" if was != (0.0, 0.0) else "")
                 + "); Smart Tracker looks for the head again and re-joins the stored units when they are back")

    def _callback(self, down: bool, msg: str) -> None:
        self._fault_changed(msg)

    @property
    def fault(self) -> Fault | None:
        """The one fault the app sees: a connection gone for good (lost), then LINK DOWN."""
        if self.lost is not None:
            return lost_fault(self.lost)
        if self.link_down is not None:
            return link_down_fault(self.link_down)
        return None

    def _faults(self, now: float) -> None:
        if self._conn_dropped or (self.dev is not None and getattr(self.dev, "is_connected", True) is False):
            self._set_lost(PAN_LOST)
            return
        st = self._status
        if self.paired and st is not None:
            lay = getattr(st, "layout", None)
            if lay is not None and layout_name(lay) != self.joined_layout:
                self.log(f"[edelkrone] the layout changed from {self.joined_layout} to {layout_name(lay)}")
                self._set_lost(TILT_LOST)
                return
            if getattr(st, "modules_responding", None) is False:
                if not self._modules_silent_t:
                    self._modules_silent_t = now
                elif now - self._modules_silent_t >= MODULES_SILENT_S:
                    self.log("[edelkrone] the tilt unit stopped answering the pan unit")
                    self._set_lost(TILT_LOST)
                    return
            else:
                self._modules_silent_t = 0.0
        if self.link_down is not None and self._status_t > self._link_down_t + 0.3:
            dur = now - self._link_down_t
            self.link_down = None
            self._err_run = 0
            msg = f"LINK UP after {dur:.1f} s (the head reports again): motion allowed again"
            self.log(f"[edelkrone] {msg}")
            self._callback(False, msg)

    def _observe(self, now: float) -> None:
        """Telemetry (the live pose, also while moving) and the passive per-axis checks."""
        dp = self._driver_pose()
        if dp is None:
            return
        prev = self._last_driver_pose
        for i in (0, 1):
            if self._unwrapped[i] is None or prev is None:
                self._unwrapped[i] = dp[i]
            else:
                self._unwrapped[i] += wrap180(dp[i] - prev[i]) if i == 0 else dp[i] - prev[i]
        self._last_driver_pose = dp
        self.telemetry = {"pan_deg": round(dp[0], 2), "tilt_deg": round(dp[1], 2), "t": self._status_t}
        on = self._on_air
        for i, w in enumerate(self.watch):
            if i == 1 and not self.paired:
                continue
            w.feed(now, on[i], self._unwrapped[i], self._chg_t[i])

    def _tick(self) -> None:
        now = time.time()
        self._faults(now)
        if self.lost is not None or self.dev is None:
            return
        self._observe(now)
        if self.link_down is not None:
            return
        with self._lock:
            want, zero_req = self._want, self._zero_req
            self._zero_req = False
            want_pc, self._pending = self._want_pc, False  # the head-link log: picked up = no longer replaceable
            dead = want != (0.0, 0.0) and now - self._want_t > WATCHDOG_S
            if dead:
                want = self._want = (0.0, 0.0)
        if dead:
            self.watchdog_stops += 1
            self.log(f"[edelkrone] watchdog: no joystick() for {WATCHDOG_S} s: stop")
        if want != (0.0, 0.0):
            if want != self._on_air or now - self._last_send >= REFRESH_S - 0.01:
                self._send(want, want_pc, "change" if want != self._on_air else "refresh")
        elif self._on_air != (0.0, 0.0) or zero_req:
            if self._send((0.0, 0.0), 0.0 if dead else want_pc, "watchdog" if dead else "stop"):
                for w in self.watch:
                    w.end()

    def _pump(self) -> None:
        while not self._closed:
            self._wake.clear()
            try:
                self._tick()
            except Exception as e:  # noqa: BLE001
                self.log(f"[edelkrone] pump error {e!r}")
            moving = self._on_air != (0.0, 0.0)
            self._wake.wait(max(0.005, REFRESH_S - (time.time() - self._last_send)) if moving else REFRESH_S)
