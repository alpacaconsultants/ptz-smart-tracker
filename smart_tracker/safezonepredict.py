"""The safe zone's predicted rest point, checked without a head (smart_tracker/safezone.py, Limits.stop_s).

    python -m smart_tracker.safezonepredict          (~20 s; no hardware, no threads: a modelled head on a virtual clock)

The real SafeHead (its clamp and one look of its watch loop, _watch_once) in front of a modelled edelkrone head:
- the driver sends one call at a time: a new speed goes out only when the call in flight is answered (calls take
  CALL_S, 0.09-0.29 s measured 2026-12-03, and a worst case of 0.30 s); the head gets it 0.03 s into the call,
  the driver's air_rate() changes when the call is answered;
- the head: dead time then a first-order lag (the test rig's: pan 0.055-0.07 s, tau 0.05 s), 32 deg/s top;
- readings every 0.18-0.25 s while moving, each describing the angle 0.05 s before its time stamp;
- the motion source (the follow) sends drive() 25 times a second; the watch loop looks every 0.05 s.

Cases (pan, towards the right edge; the margin is 7.5 deg as on the rig):
1. the two incidents of 2026-12-03 (ANALYSIS-2.md 5a): speed at the margin line 22.7 deg/s with the command at
   32, and 24.9 deg/s with the command at 27.5; replayed as they happened (no stopping time: today's rule) and
   with the predicted rest point;
2. a sweep of approach speeds 2-32 deg/s, from far away at speed and from rest close to the edge, random reading
   gaps and call times (many seeds) plus the worst case of each: the worst rest point must stay inside the edge;
3. slow approaches (4-8 deg/s): where they come to rest against the margin line, today and now, and how long
   they take to get within 0.5 deg of their rest point.
"""

from __future__ import annotations

import random
import sys

from . import safezone as sz
from .head import HeadDriver, Limits, Moved, Room, Where
from .head_plugins.edelkrone import MAX_DPS, MIN_STICK, STOP_S

EDGE = 75.4          # pose pan of the zone's right edge (the 2026-12-03 rig: margin line 82.9)
LEFT = 300.0
MARGIN = 7.5
DT = 0.002           # simulation step (s)
SOURCE_S, WATCH_S = 0.04, sz.WATCH_S
ARRIVE_S = 0.03      # a call's value reaches the head this long after it goes out


class Clock:
    t = 1000.0

    def time(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:  # never called (no watch thread runs here)
        raise RuntimeError("no sleeping on the virtual clock")


CLOCK = Clock()


class ModelHead(HeadDriver):
    """The modelled edelkrone (see the module docstring). Pose pan grows to the LEFT; drive(pan > 0) turns right."""

    name = "model"

    def __init__(self, rng: random.Random, pos: float, vel_dps: float, stop_s, gap=(0.18, 0.25),
                 call=(0.09, 0.29), dead=0.07, tau=0.05):
        super().__init__(None, lambda m: None)
        self.rng, self.gap, self.call, self.dead, self.tau = rng, gap, call, dead, tau
        self._stop_s = stop_s
        self.pos, self.vel = pos, vel_dps          # vel: deg/s to the right (+ = pose pan falling)
        self.want = vel_dps                        # what drive() asked last (driver deg/s)
        self.on_air = vel_dps                      # the driver's idea of what is on air (answered calls)
        self.applied = [(-1e9, vel_dps)]           # (time the head got it, value)
        self.call_end = CLOCK.t + rng.uniform(0.0, call[1])
        self.pending: float | None = None          # the value of the call in flight
        self.last_send = CLOCK.t
        self.next_read = CLOCK.t + rng.uniform(0.0, gap[1])
        self.trail = [(CLOCK.t, pos)]              # (t, pos) for the lateness of readings
        self.last = Where(pos, 0.0, CLOCK.t, True)

    # -- the contract ---------------------------------------------------------------
    @property
    def limits(self) -> Limits:
        return Limits((MAX_DPS, MAX_DPS), (MIN_STICK * MAX_DPS, MIN_STICK * MAX_DPS), None, None, 0.35, (None, None),
                      self._stop_s)

    def room(self) -> Room:
        return Room(None, None)

    def joystick(self, pan: float, tilt: float) -> None:
        self.drive(pan * MAX_DPS, tilt * MAX_DPS)

    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        self.want = max(-MAX_DPS, min(MAX_DPS, pan_dps))

    def stop(self) -> None:
        self.want = 0.0

    def move_by(self, *a, **k) -> Moved:
        raise NotImplementedError

    def where_now(self, at=None) -> Where | None:
        return self.last

    def last_reported(self) -> Where | None:
        return self.last

    def wait_rest(self, timeout, cancel=None):
        return self.last

    def air_rate(self) -> tuple[float, float]:
        return self.on_air, 0.0

    # -- the model ------------------------------------------------------------------
    def step(self) -> None:
        now = CLOCK.t
        if now >= self.call_end:  # the call in flight is answered: the next goes out (the driver's pump)
            if self.pending is not None:
                self.on_air, self.pending = self.pending, None
            if self.want != self.on_air or now - self.last_send >= 0.18:
                self.pending, self.last_send = self.want, now
                self.applied.append((now + ARRIVE_S, self.want))
                self.call_end = now + self.rng.uniform(*self.call)
            else:
                self.call_end = now + DT
        u = 0.0
        for t, v in self.applied:  # the value the head works towards: the newest it got, dead time ago
            if t <= now - self.dead:
                u = v
        self.vel += (u - self.vel) * (DT / self.tau)
        self.pos -= self.vel * DT
        self.trail.append((now, self.pos))
        if len(self.trail) > 400:
            del self.trail[:200]
        if now >= self.next_read:  # a reading: the angle 0.05 s ago, stamped now
            then = now - 0.05
            p = min(self.trail, key=lambda x: abs(x[0] - then))[1]
            self.last = Where(p % 360.0, 0.0, now, True)
            self.next_read = now + self.rng.uniform(*self.gap)


def run(seed: int, start_room: float, v_start: float, v_cmd: float, predict: bool, gap=(0.18, 0.25),
        call=(0.09, 0.29), until_s: float = 30.0) -> dict:
    """One approach: the head starts `start_room` deg inside the margin line moving at v_start, the source asks
    v_cmd to the right until the head has come to rest. -> rest past the edge (deg, + = outside), past the margin
    line, the speed at the line and the time to settle within 0.5 deg of the rest point."""
    rng = random.Random(seed)
    CLOCK.t = 1000.0 + rng.random()
    head = ModelHead(rng, EDGE + MARGIN + start_room, v_start, STOP_S if predict else (None, None), gap, call)
    safe = sz.SafeHead.__new__(sz.SafeHead)  # no watch thread: the loop below calls _watch_once
    HeadDriver.__init__(safe, None, lambda m: None)
    safe._inner, safe.margin_deg, safe.zone = head, MARGIN, {"pan": [EDGE, LEFT], "tilt": [-90.0, 90.0]}
    safe._cmd, safe._req, safe._req_t, safe._kind = (0.0, 0.0), (0.0, 0.0), 0.0, ("joystick",)
    safe._lock, safe._refused, safe._stops = sz.threading.RLock(), None, []
    t0, next_src, next_watch, v_line = CLOCK.t, CLOCK.t, CLOCK.t, None
    still_since, trace = None, []
    while CLOCK.t - t0 < until_s:
        if CLOCK.t >= next_src:
            safe.drive(v_cmd, 0.0)
            next_src += SOURCE_S
        if CLOCK.t >= next_watch:
            safe._watch_once()
            next_watch += WATCH_S
        head.step()
        if v_line is None and head.pos <= EDGE + MARGIN:
            v_line = head.vel
        trace.append((CLOCK.t, head.pos))
        if abs(head.vel) < 1e-3 and head.on_air == 0.0 and CLOCK.t - t0 > 0.5:
            still_since = still_since or CLOCK.t
            if CLOCK.t - still_since > 0.5:
                break
        else:
            still_since = None
        CLOCK.t += DT
    rest = head.pos
    settle = next((t - t0 for t, p in trace if abs(p - rest) <= 0.5), None)
    return {"past_edge": EDGE - rest, "past_line": EDGE + MARGIN - rest, "v_line": v_line, "settle_s": settle,
            "stopped": still_since is not None}


def main() -> None:
    sz.time = CLOCK  # the safe zone's clock is the virtual one (its threading stays real)
    fails: list[str] = []
    print(f"edelkrone stop_s (pan, tilt) = {STOP_S} s; margin {MARGIN} deg; edge at {EDGE}, margin line at "
          f"{EDGE + MARGIN}")
    worst_call = (0.29, 0.30)

    print("\n1. The two incidents (start 15 deg inside the line at the line speed; 40 seeds + worst-case calls):")
    print("   case                         rule        worst past edge   worst past line   median past line"
          " (random timing; measured on the rig: +11.1 / +9.9)   (+ = outside)")
    for name, v_line, v_cmd in (("06:16:00 22.7 deg/s, cmd 32", 22.7, 32.0), ("06:20:48 24.9 deg/s, cmd 27.5", 24.9, 27.5)):
        for predict in (False, True):
            rs = [run(s, 15.0, v_line, v_cmd, predict) for s in range(40)]
            rs += [run(s, 15.0, v_line, v_cmd, predict, gap=(0.25, 0.25), call=worst_call) for s in range(40, 60)]
            we, wl = max(r["past_edge"] for r in rs), max(r["past_line"] for r in rs)
            ml = sorted(r["past_line"] for r in rs[:40])[20]
            print(f"   {name:29s} {'predicted' if predict else 'today    '}   {we:+7.1f} deg       {wl:+7.1f} deg"
                  f"        {ml:+6.1f} deg")
            if predict and we > 0:
                fails.append(f"incident {name}: rest {we:.1f} deg past the edge")

    print("\n2. Approach speeds 2-32 deg/s, predicted rest point (worst over 30 seeds random + 15 worst-case timing):")
    print("   speed   from far at speed: worst past edge / line   from rest, 0.5-12 deg inside the line: worst past edge")
    for v in (2, 4, 6, 8, 12, 16, 20, 24, 28, 32):
        far = [run(s, 40.0, float(v), float(v), True) for s in range(30)]
        far += [run(s, 40.0, float(v), float(v), True, gap=(0.25, 0.25), call=worst_call) for s in range(30, 45)]
        near = [run(s, d, 0.0, float(v), True, call=c) for s in range(6) for d in (0.5, 2.0, 5.0, 12.0)
                for c in ((0.09, 0.29), worst_call)]
        fe, fl = max(r["past_edge"] for r in far), max(r["past_line"] for r in far)
        ne = max(r["past_edge"] for r in near)
        print(f"   {v:4d}    {fe:+7.2f} / {fl:+6.2f} deg                         {ne:+7.2f} deg")
        if fe > 0 or ne > 0:
            fails.append(f"{v} deg/s: rest past the edge (far {fe:.2f}, near {ne:.2f})")
        if not all(r["stopped"] for r in far + near):
            fails.append(f"{v} deg/s: did not come to rest in 30 s")

    print("\n3. Slow approaches, today against predicted (median over 20 seeds; - = inside the line):")
    print("   speed   today: rest vs line, settle     predicted: rest vs line, settle")
    for v in (4, 6, 8):
        a = sorted((run(s, 30.0, float(v), float(v), False) for s in range(20)), key=lambda r: r["past_line"])[10]
        b = sorted((run(s, 30.0, float(v), float(v), True) for s in range(20)), key=lambda r: r["past_line"])[10]
        print(f"   {v:4d}    {a['past_line']:+6.2f} deg, {a['settle_s']:5.2f} s          "
              f"{b['past_line']:+6.2f} deg, {b['settle_s']:5.2f} s")
        if b["past_line"] < -0.5:
            fails.append(f"{v} deg/s: predicted rest {-b['past_line']:.2f} deg before the line (stopped early)")

    print()
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        sys.exit(1)
    print("PASS: every predicted rest point inside the edge; slow approaches end within 0.5 deg of the margin line")


if __name__ == "__main__":
    main()
