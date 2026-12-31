"""Small helpers a head driver composes (HEAD-INTERFACE-PLAN.md): not part of the head interface the app
talks to (smart_tracker/head.py). A driver picks what fits its head.

    Ladder(pan_dps, tilt_dps)   a head with discrete speeds: deg/s -> a stick value on its ladder and back
    DeadReckoning               the angle of a head that reports only at rest: its last rest pose + the speeds since
    Linear(max_pan, max_tilt)   a head with continuous speeds: deg/s = stick value x its top speed
    timed_move(head, ...)       move_by() for a head that is silent while it moves: a speed held for deg / speed
    measured_move(head, ...)    move_by() for a head that reports its angle while it moves: a proportional loop
    poll_rest(rest, ...)        wait until a head's own "at rest" test says where it is
"""

from __future__ import annotations

import bisect
import math
import threading
import time
from collections import deque
from typing import Callable

from .head import Fault, Moved, Where, never


# A head with discrete speeds: the joystick range 0..1 is split into len(dps) equal bins, bin k
# drives at dps[k]. A rate maps to the fastest speed not above it (positioning: no overshoot) or,
# nearest=True (the follow), to the closest one, and comes back as the joystick value in the middle
# of that speed's bin.
def ladder_joystick(rate: float, dps: tuple[float, ...], nearest: bool = False) -> float:
    if rate == 0:
        return 0.0
    if nearest:
        if abs(rate) < dps[0] / 2:
            return 0.0
        i = min(range(len(dps)), key=lambda k: abs(dps[k] - abs(rate)))
    else:
        i = 0
        for k, s in enumerate(dps):
            if s <= abs(rate):
                i = k
    return (1 if rate > 0 else -1) * (i + 0.5) / len(dps)


def ladder_index(mag: float, n: int) -> int:
    """|joystick| in (0, 1] -> the bin (0..n-1) of an n-speed ladder."""
    return min(n - 1, max(0, math.ceil(mag * n) - 1))


def ladder_rate(j: float, dps: tuple[float, ...]) -> float:
    """A joystick value -> the deg/s of its bin (0 for 0)."""
    if not j:
        return 0.0
    sgn = (j > 0) - (j < 0)
    return sgn * dps[ladder_index(abs(j), len(dps))]


class DeadReckoning:
    """The estimate for a head that reports its angle only at rest (where_now() of such a head): the last rest
    pose plus the speeds on air since, integrated as a step function (HEAD-WHERE-PLAN.md). The driver feeds it:

        rate(t, pan_dps, tilt_dps)   what is on air from time t on (air_rate(): pan > 0 = camera right)
        rest(t, pan, tilt)           a pose reported at rest (pose() conventions)

    and asks travel(t0, t1) (deg, pan right +, tilt up +) or at(t) (pose conventions; None before the first
    rest pose). Thread-safe."""

    def __init__(self, maxlen: int = 600):
        self._lock = threading.Lock()
        self._rates: deque[tuple[float, float, float]] = deque(maxlen=maxlen)  # (t, pan dps, tilt dps) on air from t
        self._rest: tuple[float, float, float] | None = None

    def rate(self, t: float, pan_dps: float, tilt_dps: float) -> None:
        with self._lock:
            if self._rates and (self._rates[-1][1], self._rates[-1][2]) == (pan_dps, tilt_dps):
                return
            self._rates.append((t, float(pan_dps), float(tilt_dps)))

    def rest(self, t: float, pan: float, tilt: float) -> None:
        with self._lock:
            self._rest = (t, pan, tilt)

    def travel(self, t0: float, t1: float) -> tuple[float, float]:
        """Travel on air between t0 and t1 (deg; pan right +, tilt up +): the step function of the rates
        (each one held until the next, the last one until now; nothing before the first)."""
        with self._lock:
            return self._travel(list(self._rates), t0, t1, time.time())

    @staticmethod
    def _travel(rs: list, t0: float, t1: float, now: float) -> tuple[float, float]:
        p = q = 0.0
        i = max(0, bisect.bisect_right([r[0] for r in rs], t0) - 1)  # the samples before that add nothing
        for (ta, pr, tr), tb in zip(rs[i:], [r[0] for r in rs[i + 1:]] + [now]):
            dt = min(tb, t1) - max(ta, t0)
            if dt > 0:
                p, q = p + pr * dt, q + tr * dt
        return p, q

    def at(self, t: float) -> tuple[float, float] | None:
        """The estimated pose at time t (pose() conventions), None before the first rest pose."""
        with self._lock:
            if self._rest is None:
                return None
            tb, pan, tilt = self._rest
            rs, now = list(self._rates), time.time()
        if t >= tb:
            dp, dq = self._travel(rs, tb, t, now)
        else:
            dp, dq = self._travel(rs, t, tb, now)
            dp, dq = -dp, -dq
        return (pan - dp) % 360.0, tilt + dq  # pan right + lowers the pose pan


def link_down_fault(reason: str) -> Fault:
    """The radio link to the head is down (it comes back by itself): motion refused until then."""
    return Fault("refusing", "LINK DOWN", reason, plain="the radio link to the head is lost", until="until it is back",
                 advice="wait for the radio link to come back",
                 said="radio link to the head lost, motion refused until it is back", word="link lost",
                 hint="Motion refused until it is back.")


def lost_fault(reason: str) -> Fault:
    """The driver's connection to the head is gone for good: Smart Tracker closes it and looks for the head again."""
    return Fault("lost", "LOST", reason, plain="the head's connection was lost", until="until it is found again",
                 advice="wait while Smart Tracker looks for it again", said="the connection to the head was lost",
                 word="connection lost", hint="Looking for it again…")


class Ladder:
    """Discrete speeds, slowest first per axis (deg/s). The stick range 0..1 is split into one equal bin per
    speed; a speed comes back as the stick value in the middle of its bin. `to_stick(nearest=True)` gives the
    closest speed (0 below half the slowest), otherwise the fastest one not above the request."""

    def __init__(self, pan_dps: tuple[float, ...], tilt_dps: tuple[float, ...]):
        self.dps = (tuple(pan_dps), tuple(tilt_dps))

    @property
    def top(self) -> tuple[float, float]:
        return self.dps[0][-1], self.dps[1][-1]

    @property
    def bottom(self) -> tuple[float, float]:
        return self.dps[0][0], self.dps[1][0]

    def to_stick(self, pan_dps: float, tilt_dps: float, nearest: bool = False) -> tuple[float, float]:
        return ladder_joystick(pan_dps, self.dps[0], nearest), ladder_joystick(tilt_dps, self.dps[1], nearest)

    def to_rate(self, pan: float, tilt: float) -> tuple[float, float]:
        return ladder_rate(pan, self.dps[0]), ladder_rate(tilt, self.dps[1])

    def stick_scale(self, max_dps: float) -> tuple[float, float]:
        """HeadDriver.stick_scale for these steps: per axis the top of the bin of the fastest step not above
        max_dps (the slowest step when even that is faster), as a fraction of the stick; 1.0 when the top step
        is not above it. A full stick times this lands in that bin (a hair under its top edge), and the bins
        below keep their order, each stretched by 1 / the factor."""
        def one(d: tuple[float, ...]) -> float:
            if max_dps >= d[-1]:
                return 1.0
            i = max([k for k, s in enumerate(d) if s <= max_dps], default=0)
            return (i + 1) / len(d) * (1.0 - 1e-9)
        return one(self.dps[0]), one(self.dps[1])


class Linear:
    """Continuous speeds: deg/s = stick value x the top speed of the axis, the stick clipped to -1..1."""

    def __init__(self, max_pan_dps: float, max_tilt_dps: float, min_dps: tuple[float, float] = (0.0, 0.0)):
        self.top = (max_pan_dps, max_tilt_dps)
        self.bottom = min_dps

    def to_stick(self, pan_dps: float, tilt_dps: float, nearest: bool = False) -> tuple[float, float]:
        c = lambda x: max(-1.0, min(1.0, x))  # noqa: E731
        return c(pan_dps / self.top[0]), c(tilt_dps / self.top[1])

    def to_rate(self, pan: float, tilt: float) -> tuple[float, float]:
        return pan * self.top[0], tilt * self.top[1]

    def stick_scale(self, max_dps: float) -> tuple[float, float]:
        """HeadDriver.stick_scale for continuous speeds: max_dps / the top (never under the slowest), at most 1."""
        return tuple(min(1.0, max(max_dps, self.bottom[k]) / self.top[k]) if self.top[k] > 0 else 1.0 for k in (0, 1))


def poll_rest(rest: Callable[[], tuple[float, float] | None], timeout: float, cancel: Callable[[], bool] = never,
              every: float = 0.05) -> tuple[float, float] | None:
    """Ask `rest` (a head's own "at rest, and where?": (pan, tilt) or None) every `every` s until it answers,
    for at most `timeout` s or until cancel(); then once more."""
    t0 = time.time()
    while time.time() - t0 < timeout and not cancel():
        p = rest()
        if p is not None:
            return p
        time.sleep(every)
    return rest()


def speed_for(speeds, k: int, deg: float, secs: float, max_s: float) -> tuple[float, float]:
    """(stick value with the sign of deg, its speed in deg/s) on axis k (0 pan, 1 tilt) for a move of |deg|
    taking about `secs`: the fastest speed not above |deg|/secs; if that would take more than max_s, the
    nearest speed; if still, the fastest (the move is then cut at max_s)."""
    def pair(v: float) -> tuple[float, float]:
        return (v, 0.0) if k == 0 else (0.0, v)

    def cand(rate: float, nearest: bool) -> tuple[float, float]:
        j = speeds.to_stick(*pair(rate), nearest=nearest)[k]
        return j, abs(speeds.to_rate(*pair(j))[k]) if j else 0.0

    d = abs(deg)
    for j, r in (cand(d / secs, False), cand(d / secs, True), (1.0, abs(speeds.to_rate(*pair(1.0))[k]))):
        if j and r and d / r <= max_s:
            return math.copysign(abs(j), deg), r
    return math.copysign(1.0, deg), abs(speeds.to_rate(*pair(1.0))[k])


def timed_move(head, pan_deg: float, tilt_deg: float, *, take_s: float | None, cancel: Callable[[], bool],
               speeds, rest: Callable[[], tuple[float, float] | None], via=None,
               free_dps: tuple[float, float] = (20.0, 4.0), max_s: float = 2.0, take_resend_s: float = 0.04,
               free_resend_s: float = 0.08, rest_timeout_s: float = 4.0) -> Moved:
    """move_by() for a head that reports its angle only at rest: open loop, pan first, then tilt, each a speed
    held for deg / speed (re-sent while it runs), then stop; at the end, the rest pose.

    With take_s (the calibration's steps): the speed for a move taking about take_s (`speed_for`), held for at
    most max_s, re-sent every take_resend_s. Without (a jog, a glance): free_dps (the fastest speed not above
    it), no time limit, re-sent every free_resend_s. `speeds` (Ladder / Linear) maps deg/s to the head's stick;
    `rest` is the head's own rest test (pose at rest or None). The commands go to `via` (the safe zone's
    wrapper, when there is one), default `head`. The trace: the corners of the commanded speeds."""
    via = via if via is not None else head
    p0 = rest()
    start = Where(p0[0], p0[1], time.time(), True) if p0 is not None else None
    trace: list[tuple[float, float, float]] = []
    at = [0.0, 0.0]
    cancelled = False
    for k, deg in ((0, pan_deg), (1, tilt_deg)):
        if not deg:
            continue
        if cancel():
            cancelled = True
            break

        def pair(v: float, k=k) -> tuple[float, float]:
            return (v, 0.0) if k == 0 else (0.0, v)
        if take_s is not None:
            j, r = speed_for(speeds, k, deg, take_s, max_s)
            dur = min(max_s, abs(deg) / r)
            rate = math.copysign(r, deg)
            every = take_resend_s
        else:
            j = speeds.to_stick(*pair(free_dps[k] if deg > 0 else -free_dps[k]))[k]
            rate = speeds.to_rate(*pair(j))[k]
            dur = abs(deg / rate) if rate else 0
            every = free_resend_s
        js = pair(j)
        t_on = time.time()
        try:
            while time.time() - t_on < dur:
                if cancel():
                    cancelled = True
                    break
                via.joystick(*js)
                time.sleep(every)
        finally:
            via.stop()
        t_off = time.time()
        trace.append((t_on, at[0], at[1]))
        at[k] += rate * (t_off - t_on)
        trace.append((t_off, at[0], at[1]))
        if cancelled:
            break
    p1 = None if cancelled else poll_rest(rest, rest_timeout_s, cancel)
    end = Where(p1[0], p1[1], time.time(), True) if p1 is not None else None
    if start is not None and end is not None:
        turned = (-(((end.pan - start.pan) + 180.0) % 360.0 - 180.0), end.tilt - start.tilt)
    else:
        turned = (at[0], at[1])
    return Moved(turned, start, end, tuple(trace), not cancelled and end is not None)


def _turned(a, b) -> tuple[float, float]:
    """From angle a to angle b (pose conventions) as (pan right +, tilt up +)."""
    return -(((b[0] - a[0]) + 180.0) % 360.0 - 180.0), b[1] - a[1]


def measured_move(head, pan_deg: float, tilt_deg: float, *, cancel: Callable[[], bool], gain: float, tol_deg: float,
                  stall_s: float, stall_eps_deg: float, rest: Callable[[], tuple[float, float] | None], via=None,
                  tick_s: float = 0.05, rest_timeout_s: float = 3.0) -> Moved:
    """move_by() for a head that reports its angle while it moves: a proportional loop on its newest reading
    (head.where_now()). Every tick: remaining = target - reading per axis; done when both are within tol_deg;
    otherwise the speed gain x remaining, clipped to the head's limits (max_dps, and not below min_dps), sent with
    drive(). It ends inside the tolerance (done), on cancel, when the head can't say where it is (a fault), or on
    a stall: no axis came stall_eps_deg nearer for stall_s (stop, done False). It always ends with stop(), then
    waits for the head's rest (`rest`, its own test). No model of the head's speed-up: the loop sees what the head
    reports. The trace is the head's readings (t, pan right +, tilt up +, from the start), up to the rest."""
    via = via if via is not None else head
    lim = head.limits
    w0 = head.where_now()
    if w0 is None:
        return Moved((0.0, 0.0), None, None, (), False)
    goal = (pan_deg, tilt_deg)
    trace: list[tuple[float, float, float]] = [(w0.t, 0.0, 0.0)]

    def note(w) -> tuple[float, float]:
        d = _turned((w0.pan, w0.tilt), (w.pan, w.tilt))
        if w.t > trace[-1][0]:
            trace.append((w.t, d[0], d[1]))
        return d

    done = False
    best, best_t = abs(pan_deg) + abs(tilt_deg), time.time()
    try:
        while True:
            if cancel():
                break
            w = head.where_now()
            if w is None:  # the head can't say where it is (link down, lost): a fault
                break
            d = note(w)
            rem = (goal[0] - d[0], goal[1] - d[1])
            if abs(rem[0]) <= tol_deg and abs(rem[1]) <= tol_deg:
                done = True
                break
            dist = abs(rem[0]) + abs(rem[1])
            now = time.time()
            if dist < best - stall_eps_deg:
                best, best_t = dist, now
            elif now - best_t >= stall_s:  # a stall: no progress for stall_s
                break
            sp = []
            for k in (0, 1):
                if abs(rem[k]) <= tol_deg:
                    sp.append(0.0)
                    continue
                v = min(lim.max_dps[k], max(lim.min_dps[k], gain * abs(rem[k])))
                sp.append(math.copysign(v, rem[k]))
            via.drive(sp[0], sp[1])
            time.sleep(tick_s)
    finally:
        via.stop()
    # the coast to rest: the readings go on into the trace until the head says it is at rest
    t0, p1 = time.time(), None
    while time.time() - t0 < rest_timeout_s and not cancel():
        w = head.where_now()
        if w is not None:
            note(w)
        p1 = rest()
        if p1 is not None:
            break
        time.sleep(tick_s)
    w = head.where_now()
    if w is not None:
        note(w)
    end = Where(p1[0], p1[1], time.time(), True) if p1 is not None else None
    turned = _turned((w0.pan, w0.tilt), (end.pan, end.tilt)) if end is not None else (trace[-1][1], trace[-1][2])
    return Moved(turned, w0, end, tuple(trace), done and end is not None)
