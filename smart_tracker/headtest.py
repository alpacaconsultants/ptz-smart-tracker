"""Offline self-test of the head interface (no hardware, no serial port opened).

    .venv/bin/python -m smart_tracker.tests headtest

1. The sim heads: the stick's max speed through the safe zone's wrapper; the live kind's move_by (the loop on its
   readings) lands on its target, a stall ends it; the rest-only kind's where_now() is worked out.
2. The controller's tilt band comes from the head's room().
3. The loader (smart_tracker/heads.py): a good driver file, a broken one, one without class Head, one whose
   Head is not a HeadDriver or lacks a required method, a driver that is not installed (the "No head
   found" reason, never a traceback), the built-ins. Nothing is opened except the sim head.
4. The app imports without pyserial.
"""

from __future__ import annotations

import os
import sys


def check_where_sim() -> list[str]:
    import time as _t
    from .sim import SimHead
    h = SimHead(ladder=False, pan0=10.0, tilt0=20.0, live=False)  # the rest-only kind: its estimate
    bad = []
    w = h.where_now()
    if w is None or w.measured or (round(w[0], 6), round(w[1], 6)) != (10.0, 20.0):
        bad.append(f"sim where_now() at rest: {w}")
    t0 = _t.time()
    while _t.time() - t0 < 1.0:
        h.joystick(0.5, 0.5)  # 12.1 deg/s right, 1.95 deg/s up
        _t.sleep(0.05)
    w = h.where_now()
    h.stop()
    dt = (w[2] - t0) if w else 1.0
    want = ((10.0 - 12.1 * dt) % 360.0, 20.0 + 1.95 * dt)
    if w is None or w.measured or abs(((w[0] - want[0]) + 180) % 360 - 180) > 0.05 or abs(w[1] - want[1]) > 0.05:
        bad.append(f"sim where_now() while moving: {w}, want about {want}")
    t1 = _t.time()
    while h.pose() is None and _t.time() - t1 < 2.0:
        _t.sleep(0.02)
    w, p = h.where_now(), h.pose()
    if p is None or w is None or (round(w[0], 6), round(w[1], 6)) != (round(p[0], 6), round(p[1], 6)):
        bad.append(f"sim where_now() at rest after the move: {w}, pose {p}")
    h.link_down = "test"
    if h.where_now() is not None:
        bad.append("sim where_now() with the link down is not None")
    return bad


def check_stick_scale() -> list[str]:
    """The stick's max speed (settings.json stickMaxPanDps / stickMaxTiltDps, the same cap on both here,
    smart_tracker/stick.py) on the sim heads, through the safe zone's wrapper: full stick puts the max speed on air
    (continuous) or the fastest step not above it (laddered; the slowest when even that is faster), the head's top
    where the max is above it or 0; half the stick's travel is half of it (continuous); along the stick the steps keep
    their order from the slowest (laddered)."""
    from .safezone import SafeHead
    from .sim import SimHead
    from .stick import Stick, shape
    bad = []
    for ladder, live in ((True, False), (False, False), (False, True)):
        h = SimHead(ladder=ladder, live=live, log=lambda *_: None)
        m = h._speed_map()
        got: list = []
        h.joystick = lambda p, t: got.append((p, t))
        st = Stick(SafeHead(h, log=lambda *_: None), on_take=lambda: None, on_end=lambda: None, refuse=lambda: None,
                   log=lambda *_: None)
        for cap in (20.0, 22.0, 18.0, 3.0, 0.1, 30.0, 0.0):
            st.settings["stickMaxPanDps"] = st.settings["stickMaxTiltDps"] = cap
            want = []
            for k in (0, 1):
                top = m.top[k]
                if cap <= 0 or cap >= top:
                    want.append(top)
                elif ladder:
                    want.append(max([v for v in m.dps[k] if v <= cap], default=m.dps[k][0]))
                else:
                    want.append(cap)
            st.update(1.0, -1.0)
            full = m.to_rate(*got[-1])
            ramp = []
            for i in range(1, 101):
                st.update(0.2 + 0.8 * i / 100, 0.0)
                ramp.append(m.to_rate(*got[-1])[0])
            kind = f"sim ladder={ladder} live={live} stick max {cap}"
            if any(abs(a - b) > 1e-9 for a, b in zip(full, want)):
                bad.append(f"{kind}: full stick {full} not {tuple(want)}")
            if ramp != sorted(ramp) or (ladder and ramp[0] != m.dps[0][0]):
                bad.append(f"{kind}: along the stick {ramp[:3]} ... {ramp[-3:]}")
            if not ladder and abs(ramp[49] - shape(0.6) * want[0]) > 1e-9:
                bad.append(f"{kind}: half the stick's travel {ramp[49]} not {shape(0.6) * want[0]}")
            st.update(0, 0)
        st.close()
    return bad


def check_live_moves() -> list[str]:
    """The live sim head (reports its angle while it moves, the edelkrone's slow start): move_by is the
    proportional loop on its readings. A 2 deg jog and a 10 deg step (pan and tilt) come to rest within the
    tolerance of the target; a head that does not move ends the move as a stall (stopped, not done, turned 0);
    every move ends with nothing on air; the trace is its readings."""
    import time as _t
    from . import sim
    from .sim import SimHead
    bad = []
    h = SimHead(live=True, pan0=100.0, tilt0=28.0)
    _t.sleep(0.4)
    for pd, td in ((2.0, 0.0), (10.0, 0.0), (0.0, -2.0), (-10.0, 3.0)):
        o = list(h.off)
        m = h.move_by(pd, td)
        true = (h.off[0] - o[0], h.off[1] - o[1])
        if not m.done or abs(true[0] - pd) > sim.LIVE_TOL_DEG or abs(true[1] - td) > sim.LIVE_TOL_DEG:
            bad.append(f"live move_by({pd}, {td}): done {m.done}, turned {true} (tolerance {sim.LIVE_TOL_DEG})")
        if abs(m.turned[0] - true[0]) > 0.05 or abs(m.turned[1] - true[1]) > 0.05:
            bad.append(f"live move_by({pd}, {td}): says it turned {m.turned}, it turned {true}")
        if h.air_rate() != (0.0, 0.0) or h._cmd != (0.0, 0.0):
            bad.append(f"live move_by({pd}, {td}): left {h.air_rate()} on air")
        if len(m.trace) < 4 or any(b[0] <= a[0] for a, b in zip(m.trace, m.trace[1:])):
            bad.append(f"live move_by({pd}, {td}): the trace is not its readings: {m.trace[:3]}")
    # a stall: the head hears the commands but does not turn
    h._motors = lambda want, dt: (0.0, 0.0)
    t0 = _t.time()
    m = h.move_by(5.0, 0.0)
    took = _t.time() - t0
    if m.done or abs(m.turned[0]) > 0.05 or h.air_rate() != (0.0, 0.0):
        bad.append(f"live move_by on a head that does not turn: done {m.done}, turned {m.turned}, air {h.air_rate()}")
    if not sim.LIVE_STALL_S <= took <= sim.LIVE_STALL_S + 2.0:
        bad.append(f"live stall ended after {took:.1f} s (want about {sim.LIVE_STALL_S} s and the rest)")
    return bad


def check_tilt_band() -> list[str]:
    """The controller's band helpers read the head's room().tilt; None = no limit."""
    from .controller import Spike
    bad = []

    from .head import Room

    class H:
        tilt_range = (5.0, 51.0)

        def room(self):
            return Room(None, self.tilt_range)
    sp = object.__new__(Spike)
    sp.head = H()
    for t, inside, clamp in ((4.9, False, 5.0), (5.0, True, 5.0), (28.0, True, 28.0), (51.0, True, 51.0),
                             (51.1, False, 51.0)):
        if sp._tilt_inside(t) != inside or sp._tilt_clamp(t) != clamp:
            bad.append(f"tilt band (5, 51): {t} -> inside {sp._tilt_inside(t)} clamp {sp._tilt_clamp(t)}")
    H.tilt_range = None
    if not sp._tilt_inside(80.0) or sp._tilt_clamp(80.0) != 80.0:
        bad.append("tilt band None: 80 must be inside and unclamped")
    return bad


GOOD = """
from smart_tracker.head import HeadDriver, HeadNotFound, Limits, Moved, Where

class Head(HeadDriver):
    name = "good"
    label = "test head"
    limits = Limits((10.0, 10.0), (0.1, 0.1), None, None, 0.3)
    def joystick(self, pan, tilt): pass
    def drive(self, pan_dps, tilt_dps, *, ceiling=False): pass
    def move_by(self, pan_deg=0.0, tilt_deg=0.0, *, take_s=None, cancel=None, via=None):
        return Moved((0.0, 0.0), None, None, (), True)
    def stop(self): pass
    def where_now(self, at=None): return Where(1.0, 2.0, 0.0, True)
    def last_reported(self): return Where(1.0, 2.0, 0.0, True)
    def wait_rest(self, timeout, cancel=None): return Where(1.0, 2.0, 0.0, True)
    def air_rate(self): return (0.0, 0.0)
"""
NOT_FOUND = GOOD + """
    def open(self):
        raise HeadNotFound("nowhere", "switched off")
"""
FILES = {
    "good": GOOD,
    "absent": NOT_FOUND.replace('name = "good"', 'name = "absent"'),
    "broken": "def oops(:\n",
    "raises": "raise RuntimeError('boom at import')\n",
    "noclass": "class Zoom:\n    pass\n",
    "notdriver": "class Head:\n    def joystick(self, p, t): pass\n",
    "nodrive": GOOD.replace("    def drive(self, pan_dps, tilt_dps, *, ceiling=False): pass\n", ""),
}


def check_loader() -> list[str]:
    import tempfile
    from pathlib import Path

    from . import heads
    from .head import HeadNotFound
    bad = []
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        for k, src in FILES.items():
            (folder / f"{k}.py").write_text(src)
        (folder / "README.md").write_text("not a driver")
        (folder / "_private.py").write_text("raise SystemExit('must not be loaded')")
        got = {i.key: i for i in heads.list_heads(folder)}
        want_ok = {"sim", "good", "absent"}
        for k, i in got.items():
            if (i.cls is not None) != (k in want_ok):
                bad.append(f"loader: {k} cls={i.cls} error={i.error}")
        if "_private" in got or "README" in got:
            bad.append("loader: listed a _private file or the README")
        for k, part in (("broken", "SyntaxError"), ("raises", "boom at import"), ("noclass", "no class Head"),
                        ("notdriver", "not a HeadDriver"), ("nodrive", "has no drive")):
            err = got[k].error or ""
            if part not in err:
                bad.append(f"loader: {k}: error {err!r} does not say {part!r}")
        by_path = heads.find(str(folder / "good.py"))
        if by_path.cls is None or by_path.key != "good":
            bad.append(f"loader: by path: {by_path}")
        missing = heads.find("edelkrone", folder)
        if missing.cls is not None or "not installed" not in (missing.error or ""):
            bad.append(f"loader: missing driver: {missing}")
        h = heads.find("good", folder).cls({"x": 1}, log=lambda m: None)
        if h.describe() != "test head" or h.remember() != {"x": 1} or h.wait_rest(0)[:2] != (1.0, 2.0) \
                or h.room() != (None, None):
            bad.append("loader: good driver defaults (describe / remember)")
        for target, where in (("absent", "nowhere"), ("edelkrone", "this Mac")):
            try:
                old = os.environ.get("SMART_TRACKER_HEADS")
                os.environ["SMART_TRACKER_HEADS"] = d
                heads.open_head(target, None, log=lambda m: None)
                bad.append(f"loader: open_head({target}) did not raise")
            except HeadNotFound as e:
                if e.where != where:
                    bad.append(f"loader: open_head({target}): where {e.where!r}")
            except Exception as e:  # noqa: BLE001
                bad.append(f"loader: open_head({target}) raised {type(e).__name__}: {e} (not HeadNotFound)")
            finally:
                if old is None:
                    os.environ.pop("SMART_TRACKER_HEADS", None)
                else:
                    os.environ["SMART_TRACKER_HEADS"] = old
        for k in ("sim", heads.DEFAULT):  # the built-in and the default head load
            i = heads.find(k, heads.HEAD_DIR)
            if i.cls is None:
                bad.append(f"loader: {k}: {i.error}")
    return bad


def check_no_serial() -> list[str]:
    """The interface, the loader, the sim and the callers import with no pyserial (only a driver may need it)."""
    import subprocess
    code = ("import sys; sys.modules['serial'] = None; "
            "import smart_tracker.head, smart_tracker.head_kit, smart_tracker.heads, smart_tracker.sim, smart_tracker.controller, smart_tracker.calibrate, "
            "smart_tracker.engine, smart_tracker.smart_tracker; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return [] if r.returncode == 0 and r.stdout.strip() == "ok" else [f"no-pyserial import: {r.stderr.strip()[-300:]}"]


def main() -> None:
    fails: list[str] = []
    for fn, label in ((check_stick_scale, "the stick's max speed on the sim heads (laddered, continuous, live) through "
                                          "the safe zone: full stick = the max (or the step not above it), in order"),
                      (check_live_moves, "live sim head: move_by lands a 2 and a 10 deg move within the tolerance, a "
                                         "stall ends it, nothing left on air"),
                      (check_tilt_band, "controller tilt band from the head's room() (and none when None)"),
                      (check_loader, "head loader: good / broken / no class / not a driver / missing method / not "
                                     "installed / by path / built-ins"),
                      (check_where_sim, "sim where_now(): the rest-only kind worked out from the rest pose, the rest "
                                        "pose at rest, the commanded travel while moving"),
                      (check_no_serial, "smart_tracker.head / head_kit / heads / sim / callers import without pyserial")):
        b = fn()
        fails += b
        print(f"{'ok  ' if not b else 'FAIL'} {label}")
        for line in b[:10]:
            print("    " + line)
    print("ALL OK" if not fails else f"FAILED ({len(fails)} differences)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
