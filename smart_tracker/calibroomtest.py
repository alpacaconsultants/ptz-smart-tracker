"""The calibration's room to move: is the safe zone big enough, the move that makes room, the way back.

    python -m smart_tracker.calibroomtest     (seconds; no hardware, no simulator)

Plain fakes: a head that turns at once (and further than asked, when told to), stopped by the safe zone where a real
one is; pictures that are only the head's angle, so the calibration's real steps and sweeps run on them.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np

from . import calibrate, picmath
from . import engine as engine_mod
from .calibrate import CalibrationError, Calibrator
from .head import Fault, HeadDriver, Limits, Moved, Where
from .safezone import SafeHead, pan_span, wrap180

W, H, PPD = 640, 360, 8.0
ONE_WAY = ((3 * 9.6 + 1.5) * 1.3 + 1, (3 * 5.4 + 1.5) * 1.3 + 1)  # by hand: 40.39 sideways, 24.01 up/down


class FakeHead(HeadDriver):
    def __init__(self, pan: float, tilt: float, over: float = 1.0, measured: bool = True, tilt_range=None,
                 max_step=(None, None)):
        super().__init__(None, lambda m: None)
        self.at, self.over, self.is_measured = [pan, tilt], over, measured
        self.asked: list[tuple[float, float]] = []   # every move_by
        self.poses = [(pan, tilt)]
        self.hook = lambda n: None                   # called with the move's number (1 = first) before it is made
        self._limits = Limits((30.0, 30.0), (0.1, 0.1), tilt_range, None, 0.3, max_step)

    limits = property(lambda self: self._limits)

    def joystick(self, pan, tilt): pass

    def drive(self, pan_dps, tilt_dps, *, ceiling=False): pass

    def stop(self): pass

    def air_rate(self): return 0.0, 0.0

    def where_now(self, at=None): return Where(self.at[0] % 360, self.at[1], time.time(), self.is_measured)

    def last_reported(self): return self.where_now()

    def wait_rest(self, timeout, cancel=lambda: False): return None if cancel() else self.where_now()

    def move_by(self, pan_deg=0.0, tilt_deg=0.0, *, take_s=None, cancel=lambda: False, via=None) -> Moved:
        self.asked.append((pan_deg, tilt_deg))
        self.hook(len(self.asked))
        start, t = self.where_now(), time.time()
        if cancel():
            return Moved((0.0, 0.0), start, None, (), False)
        dp, dt = pan_deg * self.over, tilt_deg * self.over
        if via is not None and via.zone is not None:  # stopped at the edge less the margin
            room = via.usable_room()
            right, left = room.pan_room(start.pan)
            dp = min(dp, max(0.0, right)) if dp > 0 else max(dp, -max(0.0, left))
            up, down = room.tilt[1] - start.tilt, start.tilt - room.tilt[0]
            dt = min(dt, max(0.0, up)) if dt > 0 else max(dt, -max(0.0, down))
        self.at = [self.at[0] - dp, self.at[1] + dt]
        self.poses.append((self.at[0], self.at[1]))
        return Moved((dp, dt), start, self.where_now(), ((t, 0.0, 0.0), (t + 0.1, dp, dt)), True)


class FakeCam:
    w, h, dups = W, H, None

    def latest(self): return np.zeros((H, W, 3), np.uint8), time.time(), 1

    def wait_next(self, seq, timeout):
        time.sleep(0.002)
        return None, 0.0, seq


class Cal(Calibrator):
    """The real run; a picture is the head's angle (_grab), and the delay is given."""
    detail = 200  # points the detail check finds

    def _grab(self, secs):
        g = np.zeros((H, W), np.float32)
        g[0, 0], g[0, 1] = self.head.where_now()[:2]
        self.grabs = getattr(self, "grabs", []) + [tuple(self.head.inner.at)]
        return g

    def _delay(self, fits, lg):
        return 0.1, 0.1, 0.0, 0.2


def fake_picmath(detail: int):
    pts = np.stack([np.linspace(0, W - 1, 200), np.linspace(0, H - 1, 200)], axis=1)[:detail]
    return SimpleNamespace(
        gray8=picmath.gray8, still_points=lambda a, b: pts, corners=lambda img: pts,
        pc_shift=lambda a, b: (PPD * wrap180(float(b[0, 0] - a[0, 0])), PPD * float(b[0, 1] - a[0, 1]), 1.0),
        follow=lambda a, b, p, guess, stats=None: (p, p + np.array(guess)),
        fit_rotation=lambda pairs, c, f0, angles: {"f": 458.0, "rms_px": 0.0, "n": 1})


def run(head: FakeHead, zone, margin: float = 7.5, detail: int = 200, cancel=lambda: False):
    """One calibration. -> what happened (the result None: cancelled)."""
    safe = SafeHead(head, log=lambda m: None, margin_deg=margin)
    safe.zone = zone
    log: list[str] = []
    cal = Cal(FakeCam(), safe, log=log.append, cancel=cancel)
    names = cal.steps()
    begun: list[str] = []
    calibrate.picmath = fake_picmath(detail)
    calibrate.time = SimpleNamespace(time=time.time, sleep=lambda s: None)
    try:
        res = cal.run(on_begin=begun.append)
    except KeyboardInterrupt:
        res = None
    finally:
        calibrate.picmath, calibrate.time = picmath, time
        safe._closed.set()
    return SimpleNamespace(res=res, cal=cal, names=names, begun=begun, log=log, asked=head.asked, at=tuple(head.at),
                           poses=head.poses)


def zone(tilt, pan) -> dict:
    return {"tilt": list(tilt), "pan": list(pan), "set": "test"}


def near(a, b, tol=0.05) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def expect(bad: list, ok, what: str) -> None:
    if not ok:
        bad.append(what)


def case_failed_run() -> list[str]:
    """The run of 2026-12-29: tilt 52.5 to 121.1, start 96, a head that turns too far."""
    bad: list[str] = []
    r = run(FakeHead(180.0, 96.0, over=1.25), zone((52.5, 121.1), (90.0, 270.0)))
    expect(bad, r.res.ok, f"rejected: {r.res.reason}")
    expect(bad, any("down" in b for b in r.begun) and any("left" in b for b in r.begun), f"ways: {r.begun}")
    expect(bad, near(r.asked[0], (-1.5, 0.0)) and len(r.asked) == 16, f"an extra move: {r.asked}")
    expect(bad, r.names == r.begun and r.names[0].startswith("Checking there's room"), f"steps {r.names} / {r.begun}")
    return bad


def case_just_big_enough() -> list[str]:
    """The smallest zone (+ 0.2 deg), the camera in the middle: only the shortfall, both axes at once, then back."""
    bad: list[str] = []
    pan, tilt = ONE_WAY[0] + 15.2, ONE_WAY[1] + 15.2
    z = zone((50.0, 50.0 + tilt), (100.0, 100.0 + pan))
    start = (100.0 + pan / 2, 50.0 + tilt / 2)
    r = run(FakeHead(*start), z)
    short = (ONE_WAY[0] - (pan / 2 - 7.5), ONE_WAY[1] - (tilt / 2 - 7.5))
    expect(bad, r.res.ok, f"rejected: {r.res.reason}")
    expect(bad, near(r.asked[0], (short[0], -short[1])), f"room move {r.asked[0]}, missing {short}")
    expect(bad, near(r.asked[-1], (-short[0], short[1])) and near(r.at, start), f"not back: {r.asked[-1]}, {r.at}")
    expect(bad, len(r.asked) == 18, f"{len(r.asked)} moves, not 18")
    lo, hi = np.min(r.poses, axis=0), np.max(r.poses, axis=0)
    expect(bad, lo[0] >= 107.5 - 1e-6 and hi[0] <= 92.5 + pan + 1e-6 and lo[1] >= 57.5 - 1e-6
           and hi[1] <= 42.5 + tilt + 1e-6, f"outside the usable zone: {lo} {hi}")
    expect(bad, len(r.cal.moves) == 16 and {m.axis for m in r.cal.moves} == {"pan", "tilt"}
           and all(abs(m.trace[-1][1]) < 1e-9 or abs(m.trace[-1][2]) < 1e-9 for m in r.cal.moves),
           f"the room move or the return is in the delay's moves ({len(r.cal.moves)})")
    expect(bad, near(r.cal.grabs[0], (start[0] - short[0], start[1] - short[1])), "detail not checked on the view used")
    return bad


def case_too_small() -> list[str]:
    """Too small on either axis: refused before any move, by the run and by the engine's check."""
    bad: list[str] = []
    pan, tilt = ONE_WAY[0] + 15, ONE_WAY[1] + 15
    for name, p, t, small in (("pan", pan - 0.2, 90.0, True), ("tilt", 180.0, tilt - 0.2, True),
                              ("less than two margins", 14.0, 10.0, True), ("just enough", pan + 0.1, tilt + 0.1, False)):
        z = zone((50.0, 50.0 + t), (100.0, 100.0 + p))
        head = FakeHead(100.0 + p / 2, 50.0 + t / 2)
        r = run(head, z)
        expect(bad, (not r.res.ok and not r.asked and "room" in r.res.reason) == small,
               f"{name}: {r.res.ok} {r.res.reason!r}, {len(r.asked)} moves")
        safe = SafeHead(head, log=lambda m: None, margin_deg=7.5)  # its zone not applied yet, as in the engine
        safe._closed.set()
        E = engine_mod.Engine
        e = SimpleNamespace(task={"step": "cal", "sub": {}}, head=safe, cal_zone=lambda z=z: z)
        e._room_needed = lambda e=e: E._room_needed(e)
        engine_mod.W.cam, engine_mod.W.head = FakeCam(), head
        try:
            got = E._zone_too_small(e)
        finally:
            engine_mod.W.cam = engine_mod.W.head = None
        expect(bad, got == small, f"{name}: the engine's check says {got}")
        if got:
            s = e.task["sub"]
            expect(bad, s["need"] == [56, 40] and s["have"] == [int(pan_span(z) + 1e-6), int(t)], f"{name}: {s}")
    return bad


def case_plenty() -> list[str]:
    bad: list[str] = []
    r = run(FakeHead(180.0, 90.0), zone((20.0, 160.0), (60.0, 300.0)))
    expect(bad, r.res.ok and len(r.asked) == 16, f"{r.res.reason!r}, {len(r.asked)} moves")
    expect(bad, any("up" in b for b in r.begun) and any("left" in b for b in r.begun), f"ways: {r.begun}")
    return bad


def case_pan() -> list[str]:
    """Pan alone, a zone across 0 / 360 (320 to 60: usable 327.5 to 52.5, 85 wide): the way and the shift."""
    bad: list[str] = []
    for pose, sign, shift in ((0.0, -1, 0.0), (30.0, 1, 0.0), (13.0, 1, 0.0), (355.0, -1, 0.0),
                              (325.0, -1, -2.5), (55.0, 1, 2.5), (327.0, -1, 0.0)):  # past the line: in first, if by > 1 deg
        safe = SafeHead(FakeHead(pose, 90.0), log=lambda m: None, margin_deg=7.5)
        safe._closed.set()
        safe.zone = zone((20.0, 160.0), (320.0, 60.0))
        p = Calibrator(FakeCam(), safe)._plan((pose, 90.0), PPD, W, H)["pan"]
        expect(bad, p["sign"] == sign and abs(p["shift"] - shift) < 1e-6 and abs(p["have"] - 85) < 1e-6,
               f"pan {pose}: way {p['sign']}, shift {p['shift']:.2f}, room {p['have']:.1f}")
    # 330 to 30 (usable 45 wide): neither way fits from 5 or 355; the smaller move wins
    for pose, sign, shift in ((5.0, 1, -(ONE_WAY[0] - 27.5)), (355.0, -1, ONE_WAY[0] - 27.5)):
        r = run(FakeHead(pose, 90.0), zone((20.0, 160.0), (330.0, 30.0)))
        expect(bad, r.res.ok and near(r.asked[0], (shift, 0.0)) and abs(wrap180(r.at[0] - pose)) < 0.05,
               f"pan {pose}: {r.res.reason!r}, first move {r.asked[:1]}, want {shift:.2f}, ends {r.at}")
        expect(bad, any(("right" if sign > 0 else "left") in b for b in r.begun), f"pan {pose}: {r.begun}")
    return bad


def tight(**kw) -> tuple[FakeHead, dict]:
    """A head that has to make room first, and its zone."""
    return FakeHead(130.0, 70.0, **kw), zone((50.0, 92.0), (100.0, 160.0))


def case_endings() -> list[str]:
    """Stop: no way back. Any other ending: back, and a way back that fails changes nothing."""
    bad: list[str] = []
    for when, moves in (("during the room move", 1), ("in a sweep", 5)):
        head, z = tight()
        stop = []
        head.hook = lambda n: stop.append(1) if n == moves else None
        r = run(head, z, cancel=lambda: bool(stop))
        expect(bad, r.res is None and len(r.asked) == moves, f"stop {when}: {r.res}, {len(r.asked)} moves")
    head, z = tight()
    stop = []
    r_move = head.move_by
    head.move_by = lambda *a, **k: (r_move(*a, **k), stop.append(1))[0]  # Stop just after the room move
    r = run(head, z, cancel=lambda: bool(stop))
    expect(bad, r.res is None and len(r.asked) == 1, f"stop after the room move: {r.res}, {len(r.asked)} moves")

    head, z = tight()
    r = run(head, z, detail=5)
    expect(bad, r.res.detail and "detail" in r.res.reason and len(r.asked) == 2 and near(r.at, (130.0, 70.0)),
           f"too little detail: {r.res.reason!r}, {r.asked}, at {r.at}")

    def broken(n, at, e):
        if n == at:
            raise e
    head, z = tight()
    head.hook = lambda n: broken(n, 4, CalibrationError("test"))
    r = run(head, z)
    expect(bad, r.res.reason == "test" and near(r.at, (130.0, 70.0)), f"failed in a sweep: {r.res.reason!r}, at {r.at}")

    head, z = tight()
    head.hook = lambda n: broken(n, 18, RuntimeError("test"))
    r = run(head, z)
    expect(bad, r.res.ok and len(r.asked) == 18 and any("could not go back" in m for m in r.log),
           f"the way back fails: {r.res.ok} {r.res.reason!r}, {len(r.asked)} moves")

    head, z = tight()

    def fault(n):
        if n == 4:
            head.fault = Fault("lost", "LOST", "test", "the head is gone", "", "", "", "", "")
            raise CalibrationError("test")
    head.hook = fault
    r = run(head, z)
    expect(bad, r.res.reason == "test" and len(r.asked) == 4, f"a fault: {len(r.asked)} moves")

    head, z = tight(over=0.0)  # a head that does not turn: two tries, then the plain reason
    r = run(head, z)
    expect(bad, "couldn't move" in r.res.reason and not r.cal.moves, f"a stuck head: {r.res.reason!r}, {r.asked}")
    return bad


def case_kinds() -> list[str]:
    """No safe zone; a head not measured while it moves; one with a largest step."""
    bad: list[str] = []
    r = run(FakeHead(180.0, 28.0), None)
    expect(bad, r.res.ok and len(r.asked) == 16, f"no zone: {r.res.reason!r}, {len(r.asked)} moves")
    r = run(FakeHead(180.0, 28.0, tilt_range=(5.0, 51.0)), None)  # its own travel, no margin: 23 each way
    expect(bad, r.res.ok and near(r.asked[0], (0.0, -(ONE_WAY[1] - 23.0))), f"own travel: {r.res.reason!r}, {r.asked[:1]}")
    z = zone((50.0, 50.2 + ONE_WAY[1]), (100.0, 100.2 + ONE_WAY[0]))  # too small with the margin
    r = run(FakeHead(100.1, 50.1, measured=False), z)
    expect(bad, r.res.ok and len(r.asked) == 16, f"not measured: {r.res.reason!r}, {len(r.asked)} moves")
    expect(bad, near(r.cal.room_needed(), ONE_WAY, 1e-6), f"not measured: needs {r.cal.room_needed()}")
    head, z = tight(max_step=(9.6, 2.0))
    r = run(head, z)
    expect(bad, r.res.ok and all(abs(p) <= 9.6 + 1e-6 and abs(t) <= 2.0 + 1e-6 for p, t in r.asked)
           and near(r.at, (130.0, 70.0)), f"largest step: {r.res.reason!r}, {r.asked[:4]}, at {r.at}")
    return bad


def main() -> None:
    fails = 0
    for fn in (case_failed_run, case_just_big_enough, case_too_small, case_plenty, case_pan, case_endings, case_kinds):
        b = fn()
        fails += len(b)
        print(f"{'ok  ' if not b else 'FAIL'} {fn.__name__[5:].replace('_', ' ')}")
        for line in b:
            print("    " + line)
    print("ALL OK" if not fails else f"FAILED ({fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
