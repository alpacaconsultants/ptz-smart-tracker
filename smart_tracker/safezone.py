"""The safe zone: the one place the head's motion is limited (UI-OVERHAUL-PLAN.md section 6).

`SafeHead` is a head driver (smart_tracker/head.py HeadDriver) that holds the open driver and is what every motion
source is given instead of it: the follow and the lock-on (smart_tracker/controller.py), the stick and the arrow keys /
on-screen arrows (smart_tracker/stick.py, Spike.jog) and the calibration (smart_tracker/calibrate.py). It forwards every call of
the interface to the driver explicitly (the Decorator pattern); joystick(), drive() and move_by() go through the
clamp below (move_by hands the driver this wrapper, so the driver's own move commands are clamped too).

The zone is in the head's own numbers (degrees; pan grows to the camera's LEFT, tilt grows UP):

    {"tilt": [low, high], "pan": [right edge, left edge], "set": "<date>"}

(pan: the value at the rightmost edge first, so for a head whose pan never wraps it is [low, high];
pan is compared modulo 360, so a zone across 0 / 360 works too.)

The rule, on every motion command and again every WATCH_S while a command is in force:

    take the newest angle the head itself reported (HeadDriver.last_reported()); at or past an edge, the part of
    the command that moves further out is dropped (sent as 0); the part that moves back in, or along the edge, is
    kept. With a zone set and no report yet, all motion is refused (we can't tell in from out).

joystick(pan > 0) / drive(pan > 0) turn the camera RIGHT, which lowers the reported pan; tilt > 0 turns it UP,
which raises the reported tilt (the HeadDriver contract).

What that means for each head follows from what it reports, not from a branch here:
- A head that reports its angle while it moves: its newest reading is at most a fraction of a
  second old, so a move is stopped at the edge while it runs: full speed up to there, then a hard stop; no
  slow-down, no allowance for the stopping distance or the reading's age (2026-11-29).
  Unless its driver says how long it runs on after a stop (Limits.stop_s, per axis): then the zone judges by the
  PREDICTED rest point instead (2026-12-03: a head measured while moving twice ran 10-11 deg past the line at
  23-25 deg/s, ANALYSIS-2.md 5a). A new speed acts only stop_s after the newest reading, so until then the head
  runs on at the outward speed already sent (on air, or sent and maybe still in flight), whatever is asked now:

      room left = room from the newest reading - margin - speed sent x (reading's age + stop_s)
      outward speed asked now <= room left / stop_s          (outward_cap)

  so the head slows smoothly into the margin line (the speed falls in proportion to the room left) and is
  dropped to 0 once the cap is below the head's slowest speed: where the committed run-on ends at the line. This is the stopping-distance rule of safety standards (ISO 13855
  S = K x T + C: approach speed x overall stopping time + a fixed allowance, here the margin) applied as speed
  scaling, as in speed-and-separation monitoring (ISO/TS 15066) and soft travel limits in motion control. Moving
  back in is never limited. The watch loop below re-judges every WATCH_S between readings, only ever slowing a
  command; once the motion source has not sent for WATCHDOG_S it stops the head instead of re-sending (so it never
  keeps a driver's watchdog alive for a source that went quiet). A head whose driver gives no stop_s keeps the
  rule above exactly.
- A head that reports only at rest: its newest report is the rest pose from before the move, so a
  move that starts inside the zone is not stopped at the edge while it lasts (LIMITATION, flagged and not worked
  around); the next command after it has stopped and reported a pose outside is clamped (further out refused,
  back in allowed). There is no prediction of where a moving head is.

Two things look at whether the head's angle is measured while it moves (HeadDriver.where_now().measured), both
because only then is there a reading at the moment of a stop: the margin (`margin_deg`, settings.json's
safeZoneMarginDeg, handed in by the engine; default 0: an edge at 90 with margin 1 stops at 89) applies to such a
head only, and every stop of such a head logs one line once it is still: the axis, the edge, the angle at the stop
command and the angle once still (how far it ran on: the number to tune the margin with).

While the user is setting a zone the old one does not apply (the engine sets zone None then). room() is the
driver's own room narrowed to the zone: the controller's search rows plan with it. usable_room() is that less the
margin in force at the zone's edges: the calibration's sweeps plan with it.

Unknown until the submission head is on the rig: whether its angle zero survives a power cycle. If
it does not, a saved zone is wrong after a restart; `zone_needs_setting_again()` below is the
place where such a "zone needs setting again" state would be decided (today: never).
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from .head import WATCHDOG_S, Fault, HeadDriver, Limits, Moved, Room, Where, never

WATCH_S = 0.05
# a stopped axis of a measured head counts as still when its angle has not moved STILL_EPS_DEG for STILL_S
# (readings come every 0.25 s at rest); the stop's line is logged then, or after STILL_GIVE_UP_S regardless
STILL_S, STILL_EPS_DEG, STILL_GIVE_UP_S = 0.6, 0.05, 5.0
EDGE_WORDS = {(0, 1): "right", (0, -1): "left", (1, 1): "upper", (1, -1): "lower"}  # (axis, direction) -> edge


def wrap180(d: float) -> float:
    return ((d + 180.0) % 360.0) - 180.0


def pan_span(zone: dict) -> float:
    """The zone's width in pan (deg), right edge to left edge."""
    lo, hi = zone["pan"]
    return (hi - lo) % 360.0 if hi != lo else 0.0


def pan_inside(zone: dict, pan: float) -> tuple[float, float]:
    """(degrees of room to the right, degrees of room to the left) from this pose pan; negative = past that edge."""
    return Room(tuple(zone["pan"]), None).pan_room(pan)


def outward_cap(room: float, margin: float, rate_out: float, age: float, stop_s: float) -> float:
    """The fastest outward speed (deg/s, >= 0) to ask now so the head comes to rest `margin` inside the edge (the
    module docstring): room = degrees from the newest reading to the edge (negative past it), rate_out = the
    outward speed already sent (deg/s; inward counts as 0), age = the reading's age (s), stop_s = the driver's
    stopping time (s, > 0). A new speed acts only stop_s after the reading, so the head runs on at rate_out until
    then whatever is asked now (the committed run-on); the room left after that is shared out over another
    stop_s, so the speed falls in proportion to the room left and reaches 0 where the run-on ends at the line."""
    left = room - margin - max(0.0, rate_out) * (max(0.0, age) + stop_s)
    return left / stop_s if left > 0.0 else 0.0


def zone_needs_setting_again(zone: dict | None, head) -> bool:
    """Would the saved zone be wrong for the head as it is now? The place for the submission head's
    power-cycle question (plan section 6): not known yet, so never."""
    return False


class SafeHead(HeadDriver):
    """A head driver with the safe zone clamp in front of it (see the module docstring)."""

    def __init__(self, inner: HeadDriver, log=print, margin_deg: float = 0.0):
        """inner: the open driver. margin_deg: how far inside its edges a head whose angle is measured while it
        moves is stopped (deg; the engine hands in settings.json's safeZoneMarginDeg)."""
        super().__init__(None, log)
        self._inner = inner
        self.margin_deg = max(0.0, float(margin_deg))
        self.zone: dict | None = None
        self._cmd = (0.0, 0.0)  # what was sent on (after the clamp)
        self._req, self._req_t = (0.0, 0.0), 0.0  # what the motion source asked last, and when
        self._kind: tuple = ("joystick",)  # how _cmd was asked: ("joystick",) or ("drive", ceiling)
        self._lock = threading.RLock()
        self._refused: str | None = None
        self._stops: list[dict] = []  # stops of a measured head waiting for it to be still (their line)
        self._closed = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="safezone").start()

    @property
    def inner(self) -> HeadDriver:
        return self._inner

    # -- the interface, forwarded ----------------------------------------------------------
    name = property(lambda self: self._inner.name)
    label = property(lambda self: self._inner.label)

    def open(self) -> None:
        self._inner.open()

    def close(self) -> None:
        self._closed.set()
        self._inner.close()

    def describe(self) -> str:
        return self._inner.describe()

    def remember(self) -> dict:
        return self._inner.remember()

    def status(self) -> dict:
        return self._inner.status()

    @property
    def limits(self) -> Limits:
        return self._inner.limits

    def where_now(self, at: float | None = None) -> Where | None:
        return self._inner.where_now(at)

    def last_reported(self) -> Where | None:
        return self._inner.last_reported()

    def wait_rest(self, timeout: float, cancel: Callable[[], bool] = never) -> Where | None:
        return self._inner.wait_rest(timeout, cancel)

    def air_rate(self) -> tuple[float, float]:
        return self._inner.air_rate()

    def stick_scale(self, max_dps: float) -> tuple[float, float]:
        return self._inner.stick_scale(max_dps)

    @property
    def fault(self) -> Fault | None:
        return self._inner.fault

    on_fault = property(lambda self: self._inner.on_fault, lambda self, v: setattr(self._inner, "on_fault", v))
    link_log = property(lambda self: self._inner.link_log, lambda self, v: setattr(self._inner, "link_log", v))

    # -- the room the motion sources plan with ---------------------------------------------
    def room(self) -> Room:
        """The driver's room narrowed to the zone: tilt the overlap of the driver's travel and the zone's tilt,
        pan the zone's pan (none without a zone)."""
        r, z = self._inner.room(), self.zone
        if z is None:
            return r
        lo, hi = z["tilt"]
        if r.tilt is not None:
            lo, hi = max(lo, r.tilt[0]), min(hi, r.tilt[1])
        return Room(tuple(z["pan"]), (lo, hi) if lo <= hi else (hi, hi))

    def stop_margin(self) -> float:
        """The margin in force (as _basis()): margin_deg for a head measured while it moves, else 0."""
        return self.margin_deg if self.measured() is not None else 0.0

    def usable_room(self) -> Room:
        """room() with the margin in force taken off each edge of the zone (not off the driver's own travel). A pan
        zone no wider than two margins is one point: its edges must not pass each other, modulo 360 that is a huge
        zone."""
        r, z, m = self._inner.room(), self.zone, self.stop_margin()
        if z is None:
            return r
        span = pan_span(z)
        mid = z["pan"][0] + span / 2
        pan = (z["pan"][0] + m, z["pan"][1] - m) if span > 2 * m + 1e-6 else (mid, mid)
        lo, hi = z["tilt"][0] + m, z["tilt"][1] - m
        if r.tilt is not None:
            lo, hi = max(lo, r.tilt[0]), min(hi, r.tilt[1])
        return Room(pan, (lo, hi) if lo <= hi else (hi, hi))

    # -- what it judges by ------------------------------------------------------------------
    def measured(self) -> tuple[float, float] | None:
        """(pan, tilt) when the head's angle is measured while it moves (where_now().measured); None otherwise."""
        try:
            w = self._inner.where_now()
        except Exception:  # noqa: BLE001 - a driver error is "unknown" here
            w = None
        return (w.pan, w.tilt) if w is not None and w.measured else None

    def _judged(self) -> tuple[tuple[float, float] | None, float, bool]:
        """(the newest angle the head reported, the margin, measured while moving?)."""
        return self._basis()[:3]

    def _basis(self) -> tuple:
        """(pose, margin, live, predict): _judged() plus, for a measured head whose driver gives Limits.stop_s,
        what the predicted rest point needs as a dict (age, air, stop_s, min_dps, max_dps); else predict None."""
        try:
            w = self._inner.last_reported()
        except Exception:  # noqa: BLE001
            w = None
        live = self.measured() is not None
        pose = (w.pan, w.tilt) if w is not None else None
        predict = None
        if live and w is not None:
            try:
                lim = self._inner.limits
                stop_s = tuple(getattr(lim, "stop_s", (None, None)) or (None, None))
                if any(x is not None and x > 0 for x in stop_s):
                    air, k = tuple(self._inner.air_rate()), lim.max_dps
                    sent = self._cmd if self._kind[0] != "joystick" else (self._cmd[0] * k[0], self._cmd[1] * k[1])
                    # the outward speed already sent, per axis: on air, or sent on and maybe still in flight
                    air = tuple(a if abs(a) >= abs(c) else c for a, c in zip(air, sent))
                    predict = {"age": max(0.0, time.time() - w.t), "air": air,
                               "stop_s": stop_s, "min_dps": lim.min_dps, "max_dps": lim.max_dps}
            except Exception:  # noqa: BLE001 - a driver error: judge as without a stopping time
                predict = None
        return pose, (self.margin_deg if live else 0.0), live, predict

    # -- the clamp ----------------------------------------------------------------------
    def clamp(self, pan: float, tilt: float, pose=None, margin: float = 0.0, predict: dict | None = None,
              stick: bool = False) -> tuple[tuple[float, float], str | None]:
        """(pan, tilt) with the parts that leave the zone dropped, and why (None: nothing dropped; a part only slowed
        is not a why). pose: the angle to judge by (default: the newest the head reported). An edge counts as
        reached `margin` degrees inside it. predict (_basis()): judge an axis with a stopping time by its
        predicted rest point instead (outward_cap); stick: pan / tilt are joystick values (-1..1, speed taken as
        value x max_dps), else deg/s."""
        z = self.zone
        if z is None or (pan == 0.0 and tilt == 0.0):
            return (pan, tilt), None
        p = pose if pose is not None else self._judged()[0]
        if p is None:
            return (0.0, 0.0), "the head has not said where it is, so it can't be kept inside the safe zone"
        right_room, left_room = pan_inside(z, p[0])
        lo, hi = z["tilt"]
        rooms = ((right_room, left_room), (hi - p[1], p[1] - lo))  # per axis: (room for +, room for -)
        words = (("right", "left"), ("up", "down"))
        out, why = [pan, tilt], []
        for i in (0, 1):
            c = out[i]
            if c == 0.0:
                continue
            k = 0 if c > 0 else 1
            room = rooms[i][k]
            s = predict["stop_s"][i] if predict is not None else None
            if s is None or s <= 0:  # today's rule: at or past the line, dropped (today's exact comparisons)
                if (room <= margin) if i == 0 else (p[1] >= hi - margin if c > 0 else p[1] <= lo + margin):
                    why.append(words[i][k])
                    out[i] = 0.0
                continue
            d = 1.0 if c > 0 else -1.0
            cap = outward_cap(room, margin, d * predict["air"][i], predict["age"], s)
            if cap < predict["min_dps"][i]:
                why.append(words[i][k])
                out[i] = 0.0
                continue
            cap_cmd = cap / predict["max_dps"][i] if stick and predict["max_dps"][i] > 0 else cap
            if abs(c) > cap_cmd:
                out[i] = d * cap_cmd
        return (out[0], out[1]), ("at the edge of the safe zone (" + ", ".join(why) + ")") if why else None

    def joystick(self, pan: float, tilt: float) -> None:
        self._command(("joystick",), pan, tilt)

    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        """A speed (deg/s), clamped like joystick(): only the signs matter to the zone."""
        self._command(("drive", ceiling), pan_dps, tilt_dps)

    def move_by(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, *, take_s=None, cancel=never, via=None) -> Moved:
        """The driver's move, its motion commands through this clamp (the driver is handed this wrapper)."""
        return self._inner.move_by(pan_deg, tilt_deg, take_s=take_s, cancel=cancel, via=self)

    def stop(self) -> None:
        with self._lock:
            self._cmd = (0.0, 0.0)
            self._req, self._req_t = (0.0, 0.0), time.time()
            self._inner.stop()

    def _send(self, kind: tuple, pan: float, tilt: float) -> None:
        if kind[0] == "drive":
            self._inner.drive(pan, tilt, ceiling=kind[1])
        else:
            self._inner.joystick(pan, tilt)

    def _later(self, msg: str) -> None:
        """A log line said once the lock is released (_flush_log): the log is a file, and the motion sources'
        commands wait on this lock, so no file write is made while holding it."""
        self.__dict__.setdefault("_out", []).append(msg)

    def _flush_log(self) -> None:
        q = self.__dict__.get("_out")
        while q:
            try:
                self.log(q.pop(0))
            except Exception:  # noqa: BLE001 - another thread took it, or the log failed: never raises here
                break

    def _command(self, kind: tuple, pan: float, tilt: float) -> None:
        try:
            self._command_locked(kind, pan, tilt)
        finally:
            self._flush_log()

    def _command_locked(self, kind: tuple, pan: float, tilt: float) -> None:
        with self._lock:
            self._req, self._req_t = (pan, tilt), time.time()
            if self.zone is None or (pan == 0.0 and tilt == 0.0):
                (cp, ct), why, p, live = (pan, tilt), None, None, False
            else:
                p, margin, live, predict = self._basis()
                (cp, ct), why = self.clamp(pan, tilt, pose=p, margin=margin, predict=predict,
                                           stick=kind[0] == "joystick")
            self._note(why)
            if live and p is not None:
                self._stopped((pan, tilt), (cp, ct), p)
            self._cmd, self._kind = (cp, ct), kind
            if cp == 0.0 and ct == 0.0:
                if (pan, tilt) != (0.0, 0.0):
                    self._inner.stop()
                return
            self._send(kind, cp, ct)

    def _note(self, why: str | None) -> None:
        if why != self._refused:
            self._refused = why
            if why:
                self._later(f"safe zone: {why}: that part of the move dropped")

    # -- the measured stop and its line ---------------------------------------------------
    def _stopped(self, req: tuple[float, float], out: tuple[float, float], m: tuple[float, float]) -> None:
        """A measured head: an axis that was moving towards an edge (the last command) and is dropped now is
        a stop at that edge; it is followed until the head is still, then logged (caller holds the lock)."""
        z = self.zone
        now = time.time()
        for i in (0, 1):
            d = (req[i] > 0) - (req[i] < 0)
            was = (self._cmd[i] > 0) - (self._cmd[i] < 0)
            if d == 0 or out[i] != 0.0 or was != d or z is None:
                continue
            word = EDGE_WORDS[(i, d)]
            edge = (z["pan"][0] if d > 0 else z["pan"][1]) if i == 0 else (z["tilt"][1] if d > 0 else z["tilt"][0])
            for old in [s for s in self._stops if s["i"] == i]:
                self._stop_line(old, old["last"], "stopped again before it was still")
            self._stops.append({"i": i, "d": d, "word": word, "edge": edge, "margin": self.margin_deg,
                                "at": m[i], "t": now, "last": m[i], "chg_t": now})

    def _stop_line(self, s: dict, still: float | None, note: str = "") -> None:
        self._stops.remove(s)
        axis = "pan" if s["i"] == 0 else "tilt"
        diff = (lambda a, b: wrap180(a - b)) if s["i"] == 0 else (lambda a, b: a - b)
        # outward = towards the edge: pan right lowers the pose pan, tilt up raises the tilt
        out = (lambda a, b: -diff(a, b)) if (s["i"] == 0) == (s["d"] > 0) else diff
        head = (f"safe zone: stopped {axis} at the {s['word']} edge ({s['edge']:.1f}, margin {s['margin']:g} deg): "
                f"{s['at']:.1f} at the stop command")
        if still is None:
            self._later(f"{head}; where it ended is unknown ({note or 'the head stopped reporting'})")
            return
        on, past = round(out(still, s["at"]), 1) + 0.0, round(out(still, s["edge"]), 1) + 0.0  # + 0.0: no "-0.0"
        self._later(f"{head}, {still:.1f} once still: {on:.1f} deg on after the stop, ended {abs(past):.1f} deg "
                 f"{'past' if past > 0 else 'inside'} the edge" + (f" ({note})" if note else ""))

    def _settle(self) -> None:
        """Pending measured stops: logged once their axis has been still for STILL_S (caller holds the lock)."""
        now = time.time()
        m = self.measured()
        for s in list(self._stops):
            if m is None:
                if now - s["t"] > STILL_GIVE_UP_S:
                    self._stop_line(s, None)
                continue
            a = m[s["i"]]
            moved = wrap180(a - s["last"]) if s["i"] == 0 else a - s["last"]
            if abs(moved) > STILL_EPS_DEG:
                s["last"], s["chg_t"] = a, now
            if now - s["chg_t"] >= STILL_S:
                self._stop_line(s, a)
            elif now - s["t"] > STILL_GIVE_UP_S:
                self._stop_line(s, a, f"still moving {STILL_GIVE_UP_S:.0f} s after the stop")

    def _watch(self) -> None:
        """Between two commands: the head at or past an edge (by its newest report) while the last command still
        moves out there -> send the command again with that part dropped (the drivers keep the last command
        running until their watchdog, so this is what stops a move at the edge)."""
        while not self._closed.is_set():
            time.sleep(WATCH_S)
            try:
                self._watch_once()
            finally:
                self._flush_log()

    def _watch_once(self) -> None:
        """One look of the watch loop. With a stopping time (predict) the source's last request is judged again
        (the predicted rest point moves on between readings) and the result only ever slows what is on; without
        one this is today's rule on what was sent."""
        with self._lock:
            if self._stops:
                self._settle()
            cmd = self._cmd
            if self.zone is None or cmd == (0.0, 0.0):
                return
            p, margin, live, predict = self._basis()
            if p is None:
                return
            if predict is None:
                (cp, ct), why = self.clamp(*cmd, pose=p, margin=margin)
            else:
                (rp, rt), why = self.clamp(*self._req, pose=p, margin=margin, predict=predict,
                                           stick=self._kind[0] == "joystick")
                # never faster than what is on, never a different way (the next source command may speed up)
                cp = rp if abs(rp) < abs(cmd[0]) and rp * cmd[0] >= 0 else cmd[0] if rp * cmd[0] >= 0 else 0.0
                ct = rt if abs(rt) < abs(cmd[1]) and rt * cmd[1] >= 0 else cmd[1] if rt * cmd[1] >= 0 else 0.0
            if (cp, ct) != cmd:
                self._note(why)
                if live:
                    self._stopped(cmd, (cp, ct), p)
                self._cmd = (cp, ct)
                if cp == 0.0 and ct == 0.0:
                    self._inner.stop()
                elif predict is not None and time.time() - self._req_t > WATCHDOG_S:
                    self._cmd = (0.0, 0.0)  # the source went quiet: stop, never keep the driver's watchdog alive
                    self._inner.stop()
                else:
                    self._send(self._kind, cp, ct)
