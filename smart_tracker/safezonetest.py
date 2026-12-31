"""Stop and the safe zone on the simulated head (UI-OVERHAUL-PLAN.md section 6; smart_tracker/safezone.py).

    python -m smart_tracker.safezonetest [case ...]     (~2 min; no hardware: sim head, sim camera)

Every motion source is given the SafeHead and driven at the zone's edge: the stick, the jog
(arrow keys / on-screen arrows), the follow (a stand-in detector that always sees the subject at
the right of the picture, so the follow keeps turning right) and the calibration. On a head that
reports its pose while moving (like the edelkrone) the head must stop within EDGE_TOL_DEG of the
edge; on one that reports only at rest (the plain sim) the clamp
can only act on the last rest pose: the move that started inside runs on, the next one outward is
refused and one back in is allowed (the flagged limitation). Then Stop from every state: following,
the calibration, a jog, the stick, and while the head is being looked for.

The measured guard (HEAD-WHERE-PLAN.md): a head whose where_now() is "measured" is stopped on each of the
four edges at the edge minus the margin (0 and 2 deg), with one line per stop (the angle at the stop
command and once still); moving back and the other axis stay allowed; a command further out is refused.
An estimated head keeps today's rule: the margin does not apply to it.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

from . import engine as engine_mod
from .controller import Goal
from .head import Where
from .safezone import SafeHead, pan_inside
from .sim import SimCamera, SimHead, SimScene

# never the operator's saved file: Engine() saves to engine.STATE_FILE (2026-11-29 this suite overwrote
# smart-tracker.json); a throwaway one instead, its .bak copies with it
engine_mod.STATE_FILE = engine_mod.Path(tempfile.mkdtemp(prefix="safezonetest-")) / "smart-tracker.json"

FOLLOW_BOX = Goal("box", where="track", track=True)  # smart_tracker/commands.py: follow {"object": "box"}

EDGE_TOL_DEG = 2.0   # the edelkrone-like sim reports every 5 ms; at 24 deg/s plus its 0.3 s command latency ~7 deg
LAT_OVERSHOOT = 8.0  # pan: up to max speed x the sim head's LAT_S (commands act 0.3 s late) past the edge


class MovingPoseHead(SimHead):
    """A sim head that reports its pose while it moves (like the edelkrone head)."""

    def pose(self):
        return (self.pan0 - self.off[0]) % 360, self.tilt0 + self.off[1]


class MeasuredHead(SimHead):
    """A sim head whose where_now() is MEASURED (its true angle, at rest and while moving, like the
    edelkrone's readings) and whose commands act at once (LAT_S 0), so the stop point can be checked
    to a fraction of a degree."""

    LAT_S = 0.0

    def where_now(self, at=None):
        if self.link_down is not None or self.lost is not None:
            return None
        return Where((self.pan0 - self.off[0]) % 360, self.tilt0 + self.off[1], time.time(), True)


class FakeDetector:
    """Always sees one "box" at the right of the picture (so the follow keeps turning right). The one-list
    contract of smart_tracker/detector.py Detector (a command borrows the list; no idle list to give back to)."""
    last_ms, classes, idle = 1.0, [], None

    def set_classes(self, classes):
        self.classes = list(classes)

    def ticket(self):
        return 1

    def borrow(self, ticket, classes):
        self.set_classes(classes)
        return True

    def give_back(self, ticket):
        return False

    def detect(self, frame, expect=None):
        if expect is not None and list(expect) != self.classes:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w * 0.80, h * 0.45, w * 0.90, h * 0.55
        return [{"label": "box", "conf": 0.9, "box": (x1, y1, x2, y2), "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2}]


def zone_around(head, right: float, left: float, down: float, up: float) -> dict:
    """A zone from the head's start pose: degrees of room to the right, left, down, up."""
    p = head.wait_rest(0)
    return {"pan": [(p[0] - right) % 360, (p[0] + left) % 360], "tilt": [p[1] - down, p[1] + up], "set": "test"}


def outside_by(zone: dict, pose) -> float:
    """How far (deg) the pose is outside the zone (0 inside)."""
    r, l = pan_inside(zone, pose[0])
    lo, hi = zone["tilt"]
    return max(0.0, -r, -l, lo - pose[1], pose[1] - hi)


def rest(head, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = head.wait_rest(0)
        if p is not None and head.air_rate() == (0.0, 0.0):
            time.sleep(0.4)
            p = head.wait_rest(0)
            if p is not None:
                return p
        time.sleep(0.05)
    return head.wait_rest(0)


def light_spike(cam, head):
    """The real tracking controller with a stand-in detector and no MobileSAM warm-up."""
    from . import controller
    from .controller import Spike
    controller.Picker.warm = lambda self: None
    controller.SETTINGS_PATH = engine_mod.Path(tempfile.gettempdir()) / f"safezonetest-settings-{os.getpid()}.json"
    sp = Spike(cam, FakeDetector(), head, candidates=False)
    sp.say = lambda m: None
    sp.stick.log = lambda m: None
    return sp


def world(moving_pose: bool):
    # the rest-only kind's dynamics (commands act LAT_S late, no slow start): these cases are about what the
    # head reports (while moving, or only at rest), whichever kind the simulated head is by default
    raw = (MovingPoseHead if moving_pose else SimHead)(ladder=False, live=False)
    safe = SafeHead(raw, log=lambda m: None)
    cam = SimCamera(SimScene(texture=True), raw, pinhole=True)
    cam.start()
    return raw, safe, cam


# ---- every motion source at the edge ----------------------------------------------------

def case_stick(moving_pose: bool) -> list[str]:
    from .stick import Stick
    raw, safe, cam = world(moving_pose)
    z = zone_around(safe, right=10, left=10, down=5, up=5)
    safe.zone = z
    st = Stick(safe, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None, log=lambda m: None)
    t0 = time.time()
    while time.time() - t0 < 2.5:  # full right
        st.update(1.0, 0.0)
        time.sleep(0.05)
    st.update(0.0, 0.0)
    p = rest(safe)
    bad = []
    out = outside_by(z, p)
    if moving_pose and out > EDGE_TOL_DEG + LAT_OVERSHOOT:
        bad.append(f"stick (pose while moving): {out:.1f} deg past the edge")
    if not moving_pose:  # the limitation: the first move ran on; the next one outward is refused
        t0, before = time.time(), p
        while time.time() - t0 < 1.0:
            st.update(1.0, 0.0)
            time.sleep(0.05)
        st.update(0.0, 0.0)
        p2 = rest(safe)
        if out > 0 and abs(((p2[0] - before[0] + 180) % 360) - 180) > 0.5:
            bad.append(f"stick (pose at rest only): moved further out after the head reported past the edge "
                       f"({before[0]:.1f} -> {p2[0]:.1f})")
        t0 = time.time()
        while time.time() - t0 < 0.6:  # back in: allowed
            st.update(-1.0, 0.0)
            time.sleep(0.05)
        st.update(0.0, 0.0)
        p3 = rest(safe)
        if abs(((p3[0] - p2[0] + 180) % 360) - 180) < 1.0:
            bad.append("stick (pose at rest only): moving back in was refused")
        print(f"     note: pose at rest only: the first move ended {out:.1f} deg past the edge (the limitation)")
    st.close()
    cam.close()
    return bad


def case_jog(moving_pose: bool) -> list[str]:
    raw, safe, cam = world(moving_pose)
    sp = light_spike(cam, safe)
    z = zone_around(safe, right=10, left=10, down=5, up=5)
    safe.zone = z
    bad = []
    for dp, dt in ((40, 0), (0, 20), (-40, 0), (0, -20)):
        sp.jog(dp, dt)
        if sp._job is not None:
            sp._job.join(timeout=12)
        p = rest(safe)
        out = outside_by(z, p)
        if moving_pose and out > EDGE_TOL_DEG + LAT_OVERSHOOT:
            bad.append(f"jog {dp:+d}/{dt:+d}: {out:.1f} deg past the edge")
    sp.close()
    cam.close()
    return bad


def case_follow() -> list[str]:
    raw, safe, cam = world(True)
    sp = light_spike(cam, safe)
    z = zone_around(safe, right=12, left=12, down=6, up=6)
    safe.zone = z
    worst = 0.0
    msg = sp.go(FOLLOW_BOX)
    t0 = time.time()
    while time.time() - t0 < 8.0:
        p = safe.wait_rest(0)
        if p is not None:
            worst = max(worst, outside_by(z, p))
        time.sleep(0.05)
    sp.cancel("test")
    p = rest(safe)
    sp.close()
    cam.close()
    bad = []
    if not msg.startswith('"box"'):
        bad.append(f"follow: the command was not taken ({msg})")
    if worst > EDGE_TOL_DEG + LAT_OVERSHOOT:
        bad.append(f"follow: {worst:.1f} deg past the edge")
    r, _ = pan_inside(z, p[0])
    if r > 4.0:
        bad.append(f"follow: never reached the right edge ({r:.1f} deg short; did it turn at all?)")
    return bad


def case_calibration() -> list[str]:
    from .calibrate import Calibrator
    raw = SimHead(ladder=True)
    raw.off = [-30.0, 0.0]  # left of the room's centre: the sweep to the right goes towards it
    safe = SafeHead(raw, log=lambda m: None)
    cam = SimCamera(SimScene(texture=True), raw, pinhole=True)
    cam.start()
    time.sleep(0.5)
    # 8 deg of room to the left, 40 to the right: the sideways sweep must go right and stay inside
    z = zone_around(safe, right=40, left=8, down=5, up=20)
    safe.zone = z
    worst = [0.0]
    done = threading.Event()

    def watch():
        while not done.is_set():
            p = raw.pose()
            if p is not None:
                worst[0] = max(worst[0], outside_by(z, p))
            time.sleep(0.02)
    threading.Thread(target=watch, daemon=True).start()
    cal = Calibrator(cam, safe, log=lambda m: None)
    need = cal.room_needed()
    begun: list[str] = []
    res = cal.run(on_begin=begun.append)
    done.set()
    cam.close()
    bad = []
    if not any("right" in b for b in begun):
        bad.append(f"calibration: the sideways sweep did not go right ({begun})")
    if worst[0] > 0.5:
        bad.append(f"calibration: {worst[0]:.1f} deg outside the zone")
    if not res.ok:
        bad.append(f"calibration inside the zone was rejected: {res.reason}")
    if not (39 <= need[0] <= 42 and 23 <= need[1] <= 25):
        bad.append(f"room needed {need[0]:.1f} x {need[1]:.1f} deg, not about 40.4 x 24")
    return bad


def case_setting_zone() -> list[str]:
    """While a zone is being set, the old one does not apply (the engine sets zone None)."""
    raw, safe, cam = world(True)
    z = zone_around(safe, right=2, left=2, down=2, up=2)
    safe.zone = None  # the user is setting a new zone
    p0 = safe.wait_rest(0)
    t0 = time.time()
    while time.time() - t0 < 1.0:
        safe.joystick(1.0, 0.0)
        time.sleep(0.05)
    safe.stop()
    p = rest(safe)
    cam.close()
    if outside_by(z, p) < 5.0:
        return [f"with no zone in force the head did not drive past the old one ({p0} -> {p})"]
    return []


# ---- Stop from every state ----------------------------------------------------------------

def _engine(moving_pose=True):
    raw, safe, cam = world(moving_pose)
    e = engine_mod.Engine()
    engine_mod.W.head, engine_mod.W.cam = raw, cam
    e.adopt_head()
    e.live = True
    sp = light_spike(cam, e.head)
    sp.hold = e.hold_reason
    e.spike = sp
    return e, raw, cam


def _stopped_within(raw, secs=1.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < secs:
        if raw.air_rate() == (0.0, 0.0):
            return True
        time.sleep(0.02)
    return False


def case_stop() -> list[str]:
    bad = []
    e, raw, cam = _engine()
    sp = e.spike
    # following
    sp.go(FOLLOW_BOX)
    time.sleep(2.0)
    e.stop("test: following")
    if not _stopped_within(raw) or sp.state != "idle":
        bad.append(f"stop while following: head {raw.air_rate()}, state {sp.state}")
    # a jog
    sp.jog(60, 0)
    time.sleep(0.5)
    e.stop("test: jog")
    if not _stopped_within(raw):
        bad.append("stop during a jog: the head kept moving")
    # the stick
    sp.stick.update(1.0, 0.0)
    time.sleep(0.3)
    e.stop("test: stick")
    if not _stopped_within(raw) or sp.stick.active:
        bad.append("stop while the stick drives: it kept driving")
    # the calibration (the engine's stop event is its cancel)
    from .calibrate import Calibrator
    e._stop_evt.clear()
    e.moving_by_itself = "the calibration"
    cal = Calibrator(cam, e.head, log=lambda m: None, cancel=e._stop_evt.is_set)
    box = {}

    def go():
        try:
            res = cal.run()
            box["res"] = "stopped" if e._stop_evt.is_set() else res  # as the engine reads it
        except KeyboardInterrupt:
            box["res"] = "stopped"
    th = threading.Thread(target=go, daemon=True)
    th.start()
    time.sleep(3.0)
    if sp.go(FOLLOW_BOX).startswith('"box"'):
        bad.append("a command was taken while the calibration moved the head")
    e.stop("test: calibration")
    th.join(timeout=6)
    e.moving_by_itself = None
    if th.is_alive() or box.get("res") != "stopped" or not _stopped_within(raw):
        bad.append(f"stop during the calibration: {box.get('res')!r}, head {raw.air_rate()}")
    sp.close()
    cam.close()
    # while the head is being looked for: a driver whose open() takes 2 s
    drv = engine_mod.Path(tempfile.mkdtemp()) / "slowhead.py"
    drv.write_text("import time\nfrom smart_tracker.sim import SimHead\n\nclass Head(SimHead):\n"
                   "    name = 'slowhead'\n\n    def open(self):\n        time.sleep(2.0)\n")
    engine_mod.W.head, engine_mod.W.head_key = None, str(drv)
    e2 = engine_mod.Engine()
    sim_before = engine_mod.SIM
    engine_mod.SIM = False
    try:
        e2.look_for_head()
        time.sleep(0.3)
        state_then = e2.head_state
        e2.stop("test: looking")
        t0 = time.time()
        while e2.head_state == "looking" and time.time() - t0 < 10:
            time.sleep(0.1)
    finally:
        engine_mod.SIM = sim_before
    if state_then != "looking" or e2.head_state != "found":
        bad.append(f"stop while looking for the head: {state_then} -> {e2.head_state}")
    return bad


def case_no_picking() -> list[str]:
    """While the safe zone or the calibration is being set up nothing about picking a target is drawn or
    usable (U1): the picture is the camera's own (no boxes, crosshair, lock, grid), no candidates, no lock."""
    import cv2
    import numpy as np
    raw, safe, cam = world(True)
    sp = light_spike(cam, safe)
    frame = (np.random.default_rng(1).random((360, 640, 3)) * 255).astype(np.uint8)
    dets = [{"label": "box", "conf": 0.9, "box": (100, 100, 200, 200), "cx": 150, "cy": 150}]
    sp.crosshair_t = time.time()
    sp.cands = [{"box": (300, 100, 400, 200), "label": "box", "conf": 0.9}]
    bad = []
    drawn = sp._annotate(frame.copy(), dets)
    ok, plain = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if drawn == plain.tobytes():
        bad.append("with picking allowed nothing was drawn (the check can't tell)")
    sp.picking = lambda: False
    if sp._annotate(frame.copy(), dets) != plain.tobytes():
        bad.append("setting up: the picture still has overlays (boxes, crosshair, grid or lock)")
    if sp._cand_wanted():
        bad.append("setting up: the candidate boxes are still looked for")
    msg = sp.lock_at(0.5, 0.5, "click")
    if sp.lock is not None or not msg.startswith("refused"):
        bad.append(f"setting up: click-to-lock was taken ({msg})")
    sp.close()
    cam.close()
    return bad


def case_moving_truth() -> list[str]:
    """The engine's "moving" (the page, the commands) is true only while a motion command is in force or the
    head reports motion, not merely because the head has no pose (U3)."""
    class NoPose(SimHead):
        def pose(self):
            return None
    raw = NoPose(ladder=False)
    e = engine_mod.Engine()
    engine_mod.W.head = raw
    e.adopt_head()
    bad = []
    if e.head_view()["moving"]:
        bad.append("a head at rest with no pose is shown as moving")
    raw.joystick(0.5, 0.0)
    if not e.head_view()["moving"]:
        bad.append("a head with a motion command in force is not shown as moving")
    raw.stop()
    engine_mod.W.head = None
    return bad


# ---- the measured guard ----------------------------------------------------------------------

def _room(zone: dict, pose, word: str) -> float:
    """Degrees of room from this pose to the named edge (negative: past it)."""
    r, l = pan_inside(zone, pose[0])
    lo, hi = zone["tilt"]
    return {"right": r, "left": l, "upper": hi - pose[1], "lower": pose[1] - lo}[word]


def _drive(safe, cmd, secs, until=None) -> None:
    t0 = time.time()
    while time.time() - t0 < secs:
        safe.joystick(*cmd)
        time.sleep(0.1)
        if until and until():
            return


def case_measured(margin: float) -> list[str]:
    bad = []
    tol = {"pan": 0.6, "tilt": 0.35}  # speed x (one watcher tick + the sim's step): 7.3 deg/s pan, 3.9 tilt
    for word, cmd, axis, other in (("right", (0.3, 0.0), 0, (0.3, 1.0)), ("left", (-0.3, 0.0), 0, (-0.3, -1.0)),
                                   ("upper", (0.0, 1.0), 1, (0.3, 1.0)), ("lower", (0.0, -1.0), 1, (-0.3, -1.0))):
        raw = MeasuredHead(ladder=False, live=False)  # an ideal measured head: commands act at once
        logs: list[str] = []
        safe = SafeHead(raw, log=logs.append, margin_deg=margin)
        safe.zone = z = zone_around(raw, 6, 6, 3, 3)
        name = "pan" if axis == 0 else "tilt"
        what = f"margin {margin:g}, {word} edge"
        line = lambda: next((m for m in logs if m.startswith(f"safe zone: stopped {name} at the {word} edge")), None)  # noqa: B023, E731
        _drive(safe, cmd, 3.0, until=lambda: safe._cmd[axis] == 0.0)  # noqa: B023
        if safe._cmd[axis] != 0.0:
            bad.append(f"{what}: not stopped within 3 s")
            continue
        # a command further out, with the other axis: the edge's axis stays put, the other one moves
        p0 = raw.where_now()
        _drive(safe, other, 0.5)
        p1 = raw.where_now()
        if abs(wrap(p1[axis] - p0[axis])) > 0.05:
            bad.append(f"{what}: moved further out after the stop ({p0[axis]:.2f} -> {p1[axis]:.2f})")
        if abs(wrap(p1[1 - axis] - p0[1 - axis])) < 0.5:
            bad.append(f"{what}: the other axis was stopped too ({p0[1 - axis]:.2f} -> {p1[1 - axis]:.2f})")
        safe.stop()
        t0 = time.time()
        while line() is None and time.time() - t0 < 2.0:
            time.sleep(0.05)
        ln = line()
        if ln is None:
            bad.append(f"{what}: no stop line ({logs[-3:]})")
            continue
        try:
            at = float(ln.split("): ")[1].split(" at the stop command")[0])
            still = float(ln.split(" at the stop command, ")[1].split(" once still")[0])
        except (IndexError, ValueError):
            bad.append(f"{what}: stop line not as expected: {ln!r}")
            continue
        pose_at = (at, p0[1]) if axis == 0 else (p0[0], at)
        room = _room(z, pose_at, word)
        if not margin - tol[name] <= room <= margin + 0.05:
            bad.append(f"{what}: stopped with {room:.2f} deg of room (want the margin, {margin:g})")
        if f"margin {margin:g} deg" not in ln or "once still" not in ln or "deg on after the stop" not in ln:
            bad.append(f"{what}: stop line {ln!r}")
        if abs(still - p1[axis]) > 0.05 and axis == 0:
            bad.append(f"{what}: 'once still' {still} is not where it stopped ({p1[axis]:.2f})")
        # moving back in is allowed
        _drive(safe, (-cmd[0], -cmd[1]), 0.5)
        p2 = raw.where_now()
        if abs(wrap(p2[axis] - p1[axis])) < 1.0:
            bad.append(f"{what}: moving back in was refused ({p1[axis]:.2f} -> {p2[axis]:.2f})")
        safe.stop()
        safe.close()
        print(f"     {ln}")
    return bad


def wrap(d: float) -> float:
    return ((d + 180.0) % 360.0) - 180.0


def case_estimated_today() -> list[str]:
    """An estimated head (the plain sim, rest-only): today's rule, the margin does not apply."""
    bad = []
    raw = SimHead(ladder=False, live=False)  # the rest-only kind is the estimated head
    safe = SafeHead(raw, log=lambda m: None, margin_deg=5.0)
    safe.zone = zone_around(raw, 1, 1, 1, 1)  # 1 deg of room on every side, well inside a 5 deg margin
    if safe.measured() is not None:
        bad.append("the sim head's where_now() counts as measured")
    safe.joystick(0.3, 0.0)
    if raw.air_rate() == (0.0, 0.0):
        bad.append("estimated head: a move 1 deg inside the edge was refused (the margin applied?)")
    safe.stop()
    rest(raw)
    safe.zone = zone_around(raw, -1, 3, 1, 1)  # now 1 deg past the right edge
    safe.joystick(0.3, 0.0)
    if raw.air_rate() != (0.0, 0.0):
        bad.append("estimated head: a move further out from past the edge was allowed")
    safe.joystick(-0.3, 0.0)
    if raw.air_rate() == (0.0, 0.0):
        bad.append("estimated head: moving back in was refused")
    safe.stop()
    safe.close()
    return bad


CASES = [
    ("measured guard: stops at the edge, margin 0", lambda: case_measured(0.0)),
    ("measured guard: stops at the edge minus the margin, margin 2", lambda: case_measured(2.0)),
    ("estimated guard: today's rule, no margin", case_estimated_today),
    ("no target picking while setting up", case_no_picking),
    ("moving only while a motion is in force", case_moving_truth),
    ("stick at the edge (pose while moving)", lambda: case_stick(True)),
    ("stick at the edge (pose at rest only: the limitation)", lambda: case_stick(False)),
    ("jog at the edges (pose while moving)", lambda: case_jog(True)),
    ("follow at the edge", case_follow),
    ("calibration inside the zone", case_calibration),
    ("no zone while setting one", case_setting_zone),
    ("stop from every state", case_stop),
]


def main() -> None:
    only = sys.argv[1:]
    fails = 0
    for name, fn in CASES:
        if only and not any(o in name for o in only):
            continue
        t0 = time.time()
        try:
            bad = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            bad = [f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"]
        print(f"{'ok  ' if not bad else 'FAIL'} {name} ({time.time() - t0:.0f} s)", flush=True)
        for b in bad:
            print("     " + b)
        fails += bool(bad)
    print("ALL OK" if not fails else f"{fails} case(s) FAILED")
    sys.stdout.flush()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
