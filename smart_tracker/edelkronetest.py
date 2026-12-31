"""Offline self-test of the edelkrone head driver (smart_tracker/head_plugins/edelkrone.py). No Bluetooth: the
driver runs against a fake `edelkrone` SDK with the same surface (discover, connect(mac=, with_modules=,
timeout=) -> a device with info, status, status_updates.tap, connection_changes.tap, poll_position,
move.joystick, move.stop, is_connected, disconnect, and the SDK's reason codes on its exceptions).

    .venv/bin/python -m smart_tracker.edelkronetest

1. First connect: two HeadONEs alone are joined with with_modules (the upright one becomes pan), both
   addresses are remembered; a layout they already form is taken as it is; one HeadONE = pan only, tilt
   missing said plainly; more than two = refused (no guessing); none / held by the app = plain reasons.
2. Stored units: connect(mac=pan, with_modules=[tilt]) without a discover; a missing or refusing tilt unit
   is said plainly (HeadNotFound) and no other unit is tried.
3. Motion: joystick values clamped, NaN -> 0, |stick| under 0.001 -> 0 (no motion), signs applied, re-sent
   once per answer (~180 ms a call, never faster than REFRESH_S); joystick() and stop() return at once;
   stop() is what the head hears next; the watchdog stops it; air_rate at 32 deg/s per unit; pose only at
   rest.
4. Faults: a dissolved layout / silent tilt unit / dropped connection set lost (with the battery sentence)
   and stop the head; failed commands set LINK DOWN, then lost; no motion is sent after that.
5. The passive checks: the measured-speed line at full stick, the reversed-sign note, the slow-end line
   (not said where the expected motion is too small to see: under ~0.003).
6. The loader finds the shipped driver (python -m smart_tracker.heads edelkrone is the hardware check).
7. where_now(): "measured", the newest reading and its arrival time (a repeat while moving is not a new reading), at rest (= pose()) and while moving
   (when pose() is None); at= a past time: interpolated between the readings either side, never past the
   newest; None when stale, with the link down, lost, or before open().
"""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace

from .head import HeadNotFound
from .heads import HEAD_DIR, find


class FakeError(Exception):
    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason, self.message = reason, message or reason


class Feed:
    def __init__(self):
        self.cbs = []

    def tap(self, cb):
        self.cbs.append(cb)

    def emit(self, v):
        for cb in list(self.cbs):
            cb(v)


class Seen(SimpleNamespace):
    pass


A, B, C = "AA:00:00:00:7B:2D", "BB:00:00:00:22:33", "CC:00:00:00:99:01"


class FakeDevice:
    """A pan_tilt (or one-unit) HeadONE rig. Pose moves at `dps * joystick` (SDK units); readings 5 Hz.
    move.joystick() waits `answer_s` for the head's answer, as the SDK does (~180 ms measured)."""

    def __init__(self, sdk, mac, layout, axes, modules=()):
        self.sdk = sdk
        self.info = SimpleNamespace(name="HeadONE V2", mac=mac, firmware="1.2", radio_firmware="0.35",
                                    firmware_ok=True, layout=SimpleNamespace(name=layout.upper()), axes=axes)
        self._modules = [SimpleNamespace(adv_data=SimpleNamespace(mac=bytes.fromhex(m.replace(":", ""))))
                         for m in modules]
        self.status_updates, self.connection_changes = Feed(), Feed()
        self.layout, self.modules_responding = layout, (True if modules else None)
        self.pan, self.tilt = 10.0, 5.0
        self.cmd = (0.0, 0.0)
        self.sent: list[tuple[float, tuple]] = []
        self.stops = 0
        self.is_connected = True
        self.poll = None
        self.fail: str | None = None
        self.frozen = False  # the head does not move (slow end)
        self.answer_s = sdk.answer_s
        self.status = self._st()
        self.move = SimpleNamespace(joystick=self._joy, stop=self._stop)
        self._alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _st(self, moving=False):
        return SimpleNamespace(pose=SimpleNamespace(pan_deg=self.pan, tilt_deg=self.tilt if "tilt" in self.info.axes
                                                    else None),
                               layout=SimpleNamespace(name=self.layout.upper()), modules_responding=self.modules_responding,
                               is_moving=moving, battery_percent=80.0, activity=SimpleNamespace(name="IDLE"))

    def _joy(self, *, pan=0.0, tilt=0.0):
        if threading.current_thread().name != "edelkrone-pump":
            self.sdk.wrong_thread += 1
        if self.fail:
            raise FakeError(self.fail)
        self.sent.append((time.time(), (pan, tilt)))
        time.sleep(self.answer_s)  # the SDK call returns when the head has answered
        self.cmd = (pan, tilt)

    def _stop(self, *, settle=2.0):
        self.stops += 1
        self.cmd = (0.0, 0.0)

    def poll_position(self, *, every=0.25):
        self.poll = every

    def disconnect(self):
        self._alive = False
        self.is_connected = False

    def _run(self):
        dt = 0.2
        while self._alive:
            time.sleep(dt)
            if not self.frozen:
                self.pan += self.cmd[0] * self.sdk.dps * dt
                self.tilt += self.cmd[1] * self.sdk.dps * dt
            self.status = self._st(self.cmd != (0.0, 0.0))
            self.status_updates.emit(self.status)


class FakeSDK:
    def __init__(self, seen, *, upright=A, dps=48.0, fail_connect: dict | None = None, answer_s: float = 0.18):
        self.seen, self.upright, self.dps, self.answer_s = seen, upright, dps, answer_s
        self.fail_connect = fail_connect or {}
        self.discovers = 0
        self.connects: list[dict] = []
        self.devices: list[FakeDevice] = []
        self.wrong_thread = 0

    def discover(self, *, seconds=8.0, transport=None):  # keyword-only, as the SDK
        self.discovers += 1
        return list(self.seen)

    def connect(self, name=None, mac=None, *, with_modules=None, timeout=20.0, transport=None):
        self.connects.append({"mac": mac, "with_modules": with_modules})
        f = self.fail_connect.get("any")
        if f:
            raise FakeError(*f)
        macs = {s.mac for s in self.seen} | set(self.fail_connect.get("hidden_ok", ()))
        if mac not in macs:
            raise FakeError("not_found", f"{mac} was not seen in {timeout} s")
        if with_modules:
            missing = [m for m in with_modules if m not in macs]
            if missing:
                raise FakeError("not_found", f"these modules were not seen: {', '.join(missing)}. Seen: ...")
            pan = self.upright if self.upright in (mac, *with_modules) else mac
            other = [m for m in (mac, *with_modules) if m != pan]
            d = FakeDevice(self, pan, "pan_tilt", ["pan", "tilt"], other)
        else:
            s = next(s for s in self.seen if s.mac == mac)
            if s.layout.name == "PAN_TILT":
                d = FakeDevice(self, mac, "pan_tilt", ["pan", "tilt"], [B])
            else:
                d = FakeDevice(self, mac, "pan_only" if mac == self.upright else "tilt_only",
                               ["pan"] if mac == self.upright else ["tilt"])
        self.devices.append(d)
        return d


def seen(mac, layout="none", modules=()):
    return Seen(name="HeadONE V2", mac=mac, signal=-55, layout=SimpleNamespace(name=layout.upper()),
                modules=list(modules))


def driver(sdk, saved=None):
    info = find("edelkrone", HEAD_DIR)
    assert info.cls is not None, info.error
    logs: list[str] = []
    h = info.cls(saved, log=logs.append)
    h.sdk = sdk  # instance attribute: the class keeps the real SDK
    return h, logs


def until(cond, s=3.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < s:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def opened(sdk, saved=None):
    h, logs = driver(sdk, saved)
    h.open()
    return h, logs, sdk.devices[-1]


def check_first_connect() -> list[str]:
    bad = []
    sdk = FakeSDK([seen(B), seen(A)], upright=A)
    h, logs, d = opened(sdk)
    try:
        if sdk.connects != [{"mac": B, "with_modules": [A]}]:
            bad.append(f"first connect: {sdk.connects}")
        if h.remember() != {"pan": A, "tilt": B}:
            bad.append(f"first connect remembers {h.remember()} (pan must be the upright unit)")
        if not h.paired or "pan …7B2D + tilt …2233" not in h.describe():
            bad.append(f"first connect describe: {h.describe()}")
        if d.poll != 0.25:
            bad.append("poll_position not turned on")
        if not any("measured 2026-11-29: 32.3 deg/s per unit of stick at 0.003-0.6" in m for m in logs) or h.max_pan_dps != 32 or h.max_tilt_dps != 32:
            bad.append("the speed source line / 32 deg/s missing")
        if not until(lambda: h.pose() is not None):
            bad.append("no pose at rest")
        elif h.pose() != (350.0, 5.0):  # SDK pan 10 -> driver pan -10 % 360
            bad.append(f"pose conversion: {h.pose()}")
        if h.status().get("speed_source") != "measured 2026-11-29: 32.3 deg/s per unit of stick at 0.003-0.6":
            bad.append("status lacks the speed source")
    finally:
        h.close()
    # a layout they already form (e.g. made by the edelkrone app): taken as it is, tilt address from the SDK
    sdk = FakeSDK([seen(A, "pan_tilt", ["HeadONE V2"])])
    h, logs, d = opened(sdk)
    try:
        if sdk.connects != [{"mac": A, "with_modules": None}] or h.remember() != {"pan": A, "tilt": B}:
            bad.append(f"formed layout: {sdk.connects} {h.remember()}")
    finally:
        h.close()
    # one HeadONE: pan only, tilt missing said
    sdk = FakeSDK([seen(A)])
    h, logs, d = opened(sdk)
    try:
        if h.paired or "tilt unit not found" not in h.describe() or h.status()["tilt_note"] != "tilt unit not found":
            bad.append(f"one unit: {h.describe()}")
        h.joystick(0.5, 0.5)
        if not until(lambda: d.sent):
            bad.append("one unit: nothing sent")
        elif any(len(s[1]) != 2 or s[1][1] != 0.0 for s in d.sent) or h.air_rate()[1] != 0.0:
            bad.append(f"one unit: tilt sent {d.sent[-1]}")
        if not until(lambda: h.air_rate() != (0.0, 0.0), 0.5) or h.pose() is not None:  # once the head answered
            bad.append("one unit: pose while moving")
        h.stop()
    finally:
        h.close()
    # refused / plain reasons
    for units, part in (([seen(A), seen(B), seen(C)], "doesn't guess"),
                        ([], "no HeadONE unit was found"),
                        ([seen(A, "group_member")], "edelkrone app")):
        sdk = FakeSDK(units)
        h, logs = driver(sdk)
        try:
            h.open()
            bad.append(f"open with {len(units)} units did not refuse")
            h.close()
        except HeadNotFound as e:
            if part not in e.why or sdk.connects:
                bad.append(f"refusal {part!r}: {e.why!r} connects {sdk.connects}")
    sdk = FakeSDK([seen(A), seen(B)], fail_connect={"any": ("timed_out", "found but did not accept")})
    h, logs = driver(sdk)
    try:
        h.open()
        bad.append("timed_out did not raise")
    except HeadNotFound as e:
        if "edelkrone app" not in e.why:
            bad.append(f"timed_out reason: {e.why}")
    return bad


def check_stored() -> list[str]:
    bad = []
    sdk = FakeSDK([seen(A), seen(B)])
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        if sdk.discovers or sdk.connects != [{"mac": A, "with_modules": [B]}] or h.remember() != {"pan": A, "tilt": B}:
            bad.append(f"stored: discovers {sdk.discovers} connects {sdk.connects}")
    finally:
        h.close()
    # the stored tilt unit is gone, another HeadONE is there: never tried
    sdk = FakeSDK([seen(A), seen(C)])
    h, logs = driver(sdk, {"pan": A, "tilt": B})
    try:
        h.open()
        bad.append("stored tilt missing: no HeadNotFound")
        h.close()
    except HeadNotFound as e:
        if "tilt unit (…2233) wasn't found" not in e.why or "battery" not in e.why:
            bad.append(f"stored tilt missing reason: {e.why!r}")
        if any(c["mac"] == C or C in (c["with_modules"] or []) for c in sdk.connects) or sdk.discovers:
            bad.append(f"stored tilt missing: another unit was tried {sdk.connects}")
    sdk = FakeSDK([seen(A), seen(B)], fail_connect={"any": ("layout_refused", "not joined")})
    h, logs = driver(sdk, {"pan": A, "tilt": B})
    try:
        h.open()
        bad.append("layout_refused: no HeadNotFound")
    except HeadNotFound as e:
        if "did not join" not in e.why or "off and on" not in e.why:
            bad.append(f"layout_refused reason: {e.why!r}")
    return bad


def check_motion() -> list[str]:
    bad = []
    sdk = FakeSDK([seen(A), seen(B)])
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        t0 = time.perf_counter()
        h.joystick(2.0, float("nan"))
        dt_joy = time.perf_counter() - t0
        if not until(lambda: d.sent):
            return ["nothing sent after joystick()"]
        if d.sent[0][1] != (1.0, 0.0):
            bad.append(f"clamp / NaN: {d.sent[0][1]}")
        if not until(lambda: h.air_rate() == (32.0, 0.0), 0.5):
            bad.append(f"air_rate {h.air_rate()}")
        h.joystick(-0.4, 0.25)
        # keep feeding for 2 s: one send per answer, ~180 ms each (~5.5 per second), never two closer than REFRESH_S
        t1 = time.time()
        while time.time() - t1 < 2.0:
            h.joystick(-0.4, 0.25)
            time.sleep(0.05)
        times = [s[0] for s in d.sent if s[0] >= t1]
        n = len(times) / 2.0
        gaps = [b - a for a, b in zip(times, times[1:])]
        if not 4.5 <= n <= 6.5:
            bad.append(f"re-send rate {n:.1f}/s (want ~5.5: one per ~180 ms answer)")
        if gaps and min(gaps) < 0.17:
            bad.append(f"two sends {min(gaps) * 1e3:.0f} ms apart (faster than REFRESH_S)")
        if d.sent[-1][1] != (-0.4, 0.25):
            bad.append(f"signs: {d.sent[-1][1]}")
        if h.pose() is not None:
            bad.append("pose() while moving")
        t0 = time.perf_counter()
        h.stop()
        dt_stop = time.perf_counter() - t0
        if dt_joy > 0.001 or dt_stop > 0.001:
            bad.append(f"joystick() {dt_joy * 1e3:.2f} ms / stop() {dt_stop * 1e3:.2f} ms (must return at once)")
        if not until(lambda: d.sent[-1][1] == (0.0, 0.0), 0.5):
            bad.append("stop() did not put a zero on air")
        if not until(lambda: h.air_rate() == (0.0, 0.0), 0.5):  # once the head answered
            bad.append("air_rate after stop")
        if not until(lambda: h.pose() is not None):
            bad.append("no pose at rest after the stop")
        # under 0.001 (32 SDK counts): sent as 0, no motion
        n = len(d.sent)
        for _ in range(4):
            h.joystick(0.0009, -0.0005)
            time.sleep(0.05)
        if any(s[1] != (0.0, 0.0) for s in d.sent[n:]) or h.air_rate() != (0.0, 0.0):
            bad.append(f"|stick| < 0.001 moved: {d.sent[n:]} air {h.air_rate()}")
        h.joystick(0.001, 0.0)
        if not until(lambda: d.sent[-1][1] == (0.001, 0.0), 0.5):
            bad.append(f"stick 0.001 not sent: {d.sent[-1]}")
        h.stop()
        until(lambda: d.sent[-1][1] == (0.0, 0.0), 0.5)
        # the watchdog: one joystick() and no more
        h.joystick(0.3, 0.0)
        if not until(lambda: d.sent[-1][1] == (0.0, 0.0) and h.watchdog_stops == 1, 1.5):
            bad.append("the watchdog did not stop the head")
        if sdk.wrong_thread:
            bad.append(f"{sdk.wrong_thread} joystick calls from a thread other than the pump")
    finally:
        h.close()
    if d.stops < 1 or d.is_connected:
        bad.append("close() did not stop and disconnect")
    h.close()  # idempotent
    return bad


def check_faults() -> list[str]:
    bad = []
    for what in ("dissolve", "silent", "dropped"):
        sdk = FakeSDK([seen(A), seen(B)])
        h, logs, d = opened(sdk, {"pan": A, "tilt": B})
        try:
            h.joystick(0.5, 0.0)
            until(lambda: d.cmd != (0.0, 0.0))
            stops = d.stops
            if what == "dissolve":
                d.layout = "none"
            elif what == "silent":
                d.modules_responding = False
            else:
                d.is_connected = False
                d.connection_changes.emit(False)
            want = "Pan unit lost" if what == "dropped" else "Tilt unit lost: check it is on and its battery."
            for _ in range(30):
                h.joystick(0.5, 0.0)
                time.sleep(0.05)
                if h.lost:
                    break
            if not until(lambda: h.lost is not None, 2.5) or want not in h.lost:
                bad.append(f"{what}: lost = {h.lost!r}")
            n = len(d.sent)
            h.joystick(0.5, 0.0)
            time.sleep(0.3)
            if len(d.sent) != n or h.air_rate() != (0.0, 0.0) or h.pose() is not None:
                bad.append(f"{what}: motion after lost")
            if d.stops <= stops:
                bad.append(f"{what}: no stop sent when lost")
            if not any(want in m for m in logs):
                bad.append(f"{what}: not logged")
        finally:
            h.close()
    # failed commands: LINK DOWN, then lost after 3
    sdk = FakeSDK([seen(A), seen(B)])
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        events = []
        h.on_fault = lambda fault, msg: events.append(fault is not None)
        d.fail = "no_reply"
        h.joystick(0.5, 0.0)
        if not until(lambda: h.link_down is not None, 1.0):
            bad.append("no_reply: no LINK DOWN")
        d.fail = None
        if not until(lambda: h.link_down is None, 2.0) or not until(lambda: events == [True, False], 1.0):
            bad.append(f"LINK DOWN did not clear on a fresh reading (events {events})")
        d.fail = "no_reply"
        for _ in range(3):
            h.joystick(0.5, 0.0)
            until(lambda: h.link_down is not None, 1.0)
            until(lambda: h.link_down is None, 2.0)
        if h.lost is None and h.errors < 3:
            bad.append(f"repeated failures: errors {h.errors}, lost {h.lost!r}")
    finally:
        h.close()
    return bad


def check_watch() -> list[str]:
    bad = []
    sdk = FakeSDK([seen(A), seen(B)], dps=47.8)
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        t0 = time.time()
        while time.time() - t0 < 1.8:
            h.joystick(1.0, 0.0)
            time.sleep(0.05)
        h.stop()
        until(lambda: any("measured pan" in m for m in logs), 1.0)
        line = next((m for m in logs if "measured pan" in m), "")
        try:
            v = float(line.split("measured pan ")[1].split(" deg/s")[0])
        except (IndexError, ValueError):
            v = None
        if v is None or not 42 <= v <= 54 or "at stick 1.00" not in line or "OTHER way" in line:
            bad.append(f"measured line: {line!r}")
        if h.status()["measured_dps"]["pan"] is None:
            bad.append("status lacks the measured speed")
        # a short hold: no line
        n = len([m for m in logs if "measured" in m])
        t0 = time.time()
        while time.time() - t0 < 0.6:
            h.joystick(0.0, 1.0)
            time.sleep(0.05)
        h.stop()
        time.sleep(0.3)
        if len([m for m in logs if "measured" in m]) != n:
            bad.append("a short hold was measured")
        # the slow end: asked to move, the pose does not change -> said once
        d.frozen = True
        t0 = time.time()
        while time.time() - t0 < 1.6:
            h.joystick(0.03, 0.0)
            time.sleep(0.05)
        h.stop()
        said = [m for m in logs if "asked to move" in m]
        if len(said) != 1 or "pan" not in said[0] or "0.03" not in said[0]:
            bad.append(f"slow-end lines: {said}")
        # too slow to see in the window (0.002 x 32 deg/s x 1 s = 0.064 deg < 0.1): not said
        time.sleep(0.3)
        t0 = time.time()
        while time.time() - t0 < 1.6:
            h.joystick(0.002, 0.0)
            time.sleep(0.05)
        h.stop()
        said = [m for m in logs if "asked to move" in m]
        if len(said) != 1:
            bad.append(f"slow-end line at stick 0.002 (expected motion under 0.1 deg): {said[1:]}")
    finally:
        h.close()
    # reversed sign: the head turns the other way -> the note on the measured line
    sdk = FakeSDK([seen(A), seen(B)], dps=-47.8)
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        t0 = time.time()
        while time.time() - t0 < 1.8:
            h.joystick(-1.0, 0.0)
            time.sleep(0.05)
        h.stop()
        until(lambda: any("measured pan" in m for m in logs), 1.0)
        if not any("measured pan" in m and "OTHER way" in m for m in logs):
            bad.append(f"reversed sign not noted: {[m for m in logs if 'measured' in m]}")
    finally:
        h.close()
    return bad


def check_where() -> list[str]:
    bad = []
    sdk = FakeSDK([seen(A), seen(B)], dps=30.0)
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        if not until(lambda: h.pose() is not None):
            return ["no pose at rest"]
        w, p = h.where_now(), h.pose()
        if w is None or not w.measured or (w[0], w[1]) != p or not 0 <= time.time() - w[2] < 0.5:
            bad.append(f"where_now() at rest {w}, pose {p}")
        t0 = time.time()
        seen_moving = []
        while time.time() - t0 < 1.5:
            h.joystick(0.5, 0.0)  # fake: SDK pan grows 15 deg/s -> driver pan falls
            time.sleep(0.05)
            if h.pose() is None and (w := h.where_now()) is not None:
                seen_moving.append(w)
        h.stop()
        if len({round(x[0], 3) for x in seen_moving}) < 3:
            bad.append(f"where_now() while moving does not follow the readings: {seen_moving[-3:]}")
        elif any(not x.measured for x in seen_moving):
            bad.append("where_now() while moving is not measured")
        hist = list(h._hist)
        (ta, pa, qa), (tb, pb, qb) = hist[-6], hist[-5]
        mid = h.where_now(ta + (tb - ta) / 2)
        want = (pa + (((pb - pa) + 180) % 360 - 180) / 2) % 360
        if mid is None or abs(mid[0] - want) > 1e-4 or mid[2] != ta + (tb - ta) / 2:
            bad.append(f"where_now(at) between two readings: {mid}, want pan {want}")
        last = h.where_now()
        later = h.where_now(time.time() + 5.0)
        if later is None or later[2] != last[2] or later[:2] != last[:2]:
            bad.append(f"where_now(at) past the newest reading: {later} (newest {last})")
        h.link_down = "test"
        if h.where_now() is not None:
            bad.append("where_now() with the link down")
        h.link_down = None
        d._alive = False  # no more readings: stale after POSE_STALE_S
        time.sleep(1.3)
        if h.where_now() is not None:
            bad.append("where_now() with a stale reading")
        # a reading's time is when its pose first arrived: a repeat while moving is not a new reading, at rest it is
        st = lambda: SimpleNamespace(pose=SimpleNamespace(pan_deg=12.5, tilt_deg=0.0), is_moving=True)  # noqa: E731
        h._last_move_t = time.time()
        n0 = len(h._hist)
        h._on_status(st())
        h._on_status(st())
        if len(h._hist) != n0 + 1:
            bad.append(f"a repeated pose while moving went into the history again ({len(h._hist) - n0} entries)")
        h._last_move_t = 0.0
        h._on_status(SimpleNamespace(pose=SimpleNamespace(pan_deg=12.5, tilt_deg=0.0), is_moving=False))
        if len(h._hist) != n0 + 2:
            bad.append("a repeated pose at rest is not a fresh reading")
    finally:
        h.close()
    if h.where_now() is not None:
        bad.append("where_now() after close()")
    return bad


def check_move() -> list[str]:
    """move_by: the proportional loop on the readings (the fake SDK: no slow start, readings 5 a second, each
    call answered after 180 ms). It comes to rest near the target, ends with a zero on air and sends nothing
    after it; cancel and a link going down end it at once, also with a zero on air."""
    import importlib
    mod = importlib.import_module(find("edelkrone", HEAD_DIR).cls.__module__)
    bad = []
    sdk = FakeSDK([seen(A), seen(B)])
    h, logs, d = opened(sdk, {"pan": A, "tilt": B})
    try:
        if not until(lambda: h.pose() is not None):
            return ["no pose at rest before the move"]
        for pd, td in ((5.0, 0.0), (-3.0, 2.0)):
            m = h.move_by(pd, td)
            if not m.done or abs(m.turned[0] - pd) > mod.MOVE_TOL_DEG + 0.3 or abs(m.turned[1] - td) > mod.MOVE_TOL_DEG + 0.3:
                bad.append(f"move_by({pd}, {td}): done {m.done}, turned {m.turned}")
            if d.sent[-1][1] != (0.0, 0.0) or h._on_air != (0.0, 0.0):
                bad.append(f"move_by({pd}, {td}) left a command on air: {d.sent[-1]}, on air {h._on_air}")
            n = len(d.sent)
            time.sleep(0.8)
            if any(s[1] != (0.0, 0.0) for s in d.sent[n:]):
                bad.append(f"move_by({pd}, {td}): motion sent after it ended: {d.sent[n:]}")
            if len(m.trace) < 3 or m.start is None or m.end is None:
                bad.append(f"move_by({pd}, {td}): trace / start / end missing: {m}")
        # cancel half way
        flag = {"stop": False}
        threading.Timer(0.6, lambda: flag.update(stop=True)).start()
        m = h.move_by(20.0, 0.0, cancel=lambda: flag["stop"])
        if m.done or not until(lambda: d.sent[-1][1] == (0.0, 0.0) and h._on_air == (0.0, 0.0), 0.6):
            bad.append(f"cancel: done {m.done}, last sent {d.sent[-1]}, on air {h._on_air}")
        until(lambda: h.pose() is not None)
        # the link goes down during a move: the loop ends (no reading), nothing left on air
        threading.Timer(0.6, lambda: setattr(d, "fail", "timed_out")).start()
        m = h.move_by(20.0, 0.0)
        d.fail = None
        if m.done or h._on_air != (0.0, 0.0):
            bad.append(f"link down during a move: done {m.done}, on air {h._on_air}")
        if sdk.wrong_thread:
            bad.append(f"{sdk.wrong_thread} joystick calls from a thread other than the pump")
    finally:
        h.close()
    return bad


def check_drive() -> list[str]:
    """drive(deg/s) puts deg/s / MAX_DPS on the stick (clipped, under MIN_STICK = no motion); limits."""
    info = find("edelkrone", HEAD_DIR)
    if info.cls is None:
        return [f"loader: {info.error}"]
    h = info.cls(None, log=lambda m: None)
    got: list = []
    h.joystick = lambda p, t: got.append((p, t))
    bad = []
    for want, sent in (((16.0, -8.0), (0.5, -0.25)), ((64.0, -100.0), (1.0, -1.0)), ((0.0, 0.0), (0.0, 0.0))):
        got.clear()
        h.drive(*want)
        if got != [sent]:
            bad.append(f"drive{want}: joystick{got} not {sent}")
    lim = h.limits
    if lim.max_dps != (32.0, 32.0) or lim.min_dps != (0.032, 0.032) or lim.max_step != (None, None) \
            or lim.tilt_range is not None or lim.picture_delay_s != 0.35:
        bad.append(f"limits {lim}")
    return bad


def check_loader() -> list[str]:
    info = find("edelkrone", HEAD_DIR)
    if info.cls is None:
        return [f"loader: {info.error}"]
    h = info.cls(None, log=lambda m: None)
    bad = []
    if (h.name, h.label) != ("edelkrone", "edelkrone head") or "edelkrone app" not in h.not_found_hint:
        bad.append(f"identity: {h.name} {h.label} {h.not_found_hint}")
    if h.pose() is not None or h.air_rate() != (0.0, 0.0) or h.where_now() is not None:
        bad.append("an unopened driver reports a pose / rate / where_now")
    h.stop()
    h.close()
    return bad


def main() -> None:
    fails: list[str] = []
    for label, fn in (("first connect: join two / take a formed layout / one unit = pan only / refusals", check_first_connect),
                      ("stored units: re-join without discover; a missing / refusing tilt unit said, none guessed", check_stored),
                      ("motion: clamp, NaN, under 0.001 = 0, signs, re-send per ~180 ms answer, instant joystick/stop, watchdog, pose at rest", check_motion),
                      ("faults: dissolved layout / silent tilt / dropped link -> lost + stop; LINK DOWN; no motion after", check_faults),
                      ("passive checks: measured speed line, reversed sign note, slow end once", check_watch),
                      ("where_now: measured, at rest and while moving, at= interpolated, None when stale / down / closed", check_where),
                      ("drive(): deg/s / 32 on the stick; limits", check_drive),
                      ("move_by: the loop on the readings lands near the target, ends with a zero on air; cancel / link down end it", check_move),
                      ("loader: the shipped driver loads, identity, unopened driver is inert", check_loader)):
        b = fn()
        fails += b
        print(f"{'ok  ' if not b else 'FAIL'} {label}")
        for line in b[:10]:
            print("    " + line)
    print("ALL OK" if not fails else f"FAILED ({len(fails)})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
