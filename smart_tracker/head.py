"""The head interface: HeadDriver, the class every head driver fills in (HEAD-INTERFACE-PLAN.md). The interface
only: the helpers a driver may compose (speed steps, an estimate, the two kinds of move) are in smart_tracker/head_kit.py.

Drivers are loaded by smart_tracker/heads.py from smart_tracker/head_plugins/; the contract and its rules are written in
examples/head_plugins/template.py. Smart Tracker speaks to a head only in degrees and degrees per second:

    joystick(pan, tilt)          a human stick, -1..1 (pan > 0 = camera turns RIGHT, tilt > 0 = UP), re-sent
    stick_scale(max_dps)         the factor per axis for the stick values so full stick is at most max_dps
    drive(pan_dps, tilt_dps)     turn at this speed (the closest the head has; ceiling=True: never faster), re-sent
    move_by(pan_deg, tilt_deg)   turn by this much and come to rest (blocks), -> Moved: what the head says it did
    stop()                       stop now
    where_now(at=None)           where it is, at rest and while moving (measured, or worked out by the driver)
    last_reported()              the newest angle the head itself reported (never worked out)
    wait_rest(timeout)           block until it is at rest and has said where
    air_rate()                   the deg/s on air now
    limits                       facts: speeds, travel, picture delay, the largest step it does in one move
    sent(since)                  optional: the speed commands as they went out to the head (time, deg/s)
    room()                       where it may point (the safe zone's wrapper narrows it)
    fault / on_fault             why it refuses motion or has lost its connection, in its own words
    link_log                     optional: set by Smart Tracker while a run is recorded; the driver hands it one dict
                                 per link event (logs/head-<stamp>.csv, smart_tracker/controller.py HeadLinkLog); None = idle
    status()                     its own diagnostics, opaque to the app

Every driver has its own watchdog: if joystick() / drive() is not re-sent for WATCHDOG_S the head is stopped.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal, NamedTuple

WATCHDOG_S = 0.5


class Where(NamedTuple):
    """An angle of the head (where_now()): pan / tilt in pose()'s conventions (pan grows to the camera's LEFT,
    in [0, 360); tilt grows UP), t = the time (time.time()) the angle was valid, measured = True when the head
    reported it, False when the driver worked it out."""
    pan: float
    tilt: float
    t: float
    measured: bool


@dataclass(frozen=True)
class Limits:
    """Facts about a head (HeadDriver.limits), per axis (pan, tilt)."""
    max_dps: tuple[float, float]               # fastest speed, any speed cap applied
    min_dps: tuple[float, float]               # slowest speed that moves the head
    tilt_range: tuple[float, float] | None     # pose tilt the head's own moves stay inside, None = none known
    level_tilt: float | None                   # pose tilt at which the camera looks level, None = unknown
    picture_delay_s: float                     # command -> picture delay when the camera's is not measured
    max_step: tuple[float | None, float | None] = (None, None)  # the largest step it does in one move (deg), None = no limit
    # how long the head runs on at its speed after a stop is asked, counted from the time of its newest reading
    # (Where.t): the reading's lateness + the longest wait before a command goes out + dead time + lag (s); the
    # distance it runs on is this x its speed. Used by the safe zone (smart_tracker/safezone.py) for a head measured
    # while it moves, to stop or slow it so it comes to rest inside the zone. None = not known: the safe zone
    # judges by the newest reading alone (no allowance for the run-on).
    stop_s: tuple[float | None, float | None] = (None, None)


class Room(NamedTuple):
    """Where the head may point (HeadDriver.room()): pan (right edge, left edge) in pose degrees, compared modulo
    360, None = anywhere; tilt (low, high), None = no limit known."""
    pan: tuple[float, float] | None
    tilt: tuple[float, float] | None

    def pan_room(self, pan: float) -> tuple[float, float]:
        """(degrees of room to the right, to the left) from this pose pan; negative = past that edge; inf without
        a pan limit."""
        if self.pan is None:
            return math.inf, math.inf
        lo, hi = self.pan
        span = (hi - lo) % 360.0 if hi != lo else 0.0
        off = (pan - lo) % 360.0  # 0 at the right edge, growing to the left
        if off > span + (360.0 - span) / 2:  # nearer the right edge from outside it
            off -= 360.0
        return off, span - off


@dataclass(frozen=True)
class Moved:
    """What move_by() did, from the head's own account."""
    turned: tuple[float, float]                       # deg, pan right +, tilt up +
    start: Where | None                               # where it started (None: the head could not say)
    end: Where | None                                 # where it came to rest (None: the head could not say)
    trace: tuple[tuple[float, float, float], ...]     # (t, pan right +, tilt up +) from the start: the head's account
    done: bool                                        # False: cut short (cancel, a fault, refused, stalled)


@dataclass(frozen=True)
class Fault:
    """Why the head refuses motion, or has lost its connection (HeadDriver.fault): the driver's own words, which
    the app shows as they are (each where it says)."""
    kind: Literal["refusing", "lost"]  # refusing: motion refused until it clears; lost: close the driver, look again
    label: str      # the state word (logs, the tracking state): "LINK DOWN", "BRIDGED"
    reason: str     # what happened, technically (the log)
    plain: str      # what is wrong, in plain words: "the radio link to the head is lost"
    until: str      # how long motion is refused: "until it is back"
    advice: str     # what to do, said after a refused command: "wait for the radio link to come back"
    said: str       # the log line when it starts, after the label: "radio link to the head lost, motion refused ..."
    word: str       # the page's word for the head's state: "link lost"
    hint: str       # the page's short line under it: "Motion refused until it is back."

    @property
    def sentence(self) -> str:
        """The page's and the commands' sentence: "The radio link to the head is lost: motion refused until it is
        back." """
        return f"{self.plain[:1].upper()}{self.plain[1:]}: motion refused {self.until}."


def never() -> bool:
    return False


class HeadNotFound(Exception):
    """open() failed: where it looked and why, in plain words (the "No head found" box)."""

    def __init__(self, where: str, why: str):
        super().__init__(why)
        self.where, self.why = where, why


class HeadDriver(ABC):
    """The head interface (see the module docstring). A driver writes the abstract members; the rest has a default
    here that depends on no kind of head."""

    name = "abstract"   # the key in smart-tracker.json / on the command line
    label = "head"      # "Smart Tracker looked for the <label> on <where>"
    not_found_hint = "Check the head is switched on and connected to this Mac."
    # after open(): how long the video input / zoom may be gone (s); a head whose opening can reset
    # a board the camera shares says how long here
    input_grace_s = 0.0
    # the fault (None = none) and its callback: on_fault(fault, msg) is called (set by Smart Tracker) on a thread of
    # the driver's own when the fault changes (_fault_changed), msg = the driver's line about the change
    fault: Fault | None = None
    on_fault: Callable[[Fault | None, str], None] | None = None
    # the head link's event log (optional): Smart Tracker sets a callable while a tracking run is recorded and None
    # after; a driver that keeps one calls it with one dict per event (keys from HeadLinkLog.COLUMNS, missing = empty),
    # cheap, never blocking. A driver that ignores it logs nothing (the default).
    link_log: Callable[[dict], None] | None = None

    def __init__(self, saved: dict | None = None, log=print):
        """No I/O here: open() connects. saved = what remember() returned last time."""
        self.saved, self.log, self.telemetry = dict(saved or {}), log, {}

    # -- lifecycle ----------------------------------------------------------------------------------------
    def open(self) -> None:
        """Connect and get ready; may block. Raises HeadNotFound(where, why)."""

    def close(self) -> None:
        self.stop()

    def describe(self) -> str:
        """One line for the terminal ("Head found: ...", the summary's Head row)."""
        return self.label

    def remember(self) -> dict:
        """Saved under "heads": {name: ...} in smart-tracker.json, handed back as `saved`."""
        return dict(getattr(self, "saved", None) or {})

    def no_pose(self, wait_s: float) -> HeadNotFound:
        """open() worked but the head did not say where it is within wait_s: where and why, for the "No head
        found" box."""
        return HeadNotFound("this Mac", f"{self.describe()} answered, but the head didn't report where it is "
                                        f"within {wait_s:.0f} s (switched off, or out of range?)")

    # -- facts --------------------------------------------------------------------------------------------
    @property
    @abstractmethod
    def limits(self) -> Limits:
        """Facts about the head (speeds, travel, picture delay, the largest step it does in one move)."""

    def sent(self, since: float) -> list[tuple[float, float, float]]:
        """The speed commands as they went out to the head after `since` (time.time()), oldest first:
        (t, pan deg/s, tilt deg/s; + = camera right / up). [] = this driver does not keep them (the default)."""
        return []

    def room(self) -> Room:
        """Where the head may point: its own tilt travel, no pan limit (the safe zone narrows both)."""
        return Room(None, self.limits.tilt_range)

    def stop_margin(self) -> float:
        """How far inside the safe zone's edges the head is stopped now (deg): 0 without the safe zone's wrapper."""
        return 0.0

    def usable_room(self) -> Room:
        """room() less stop_margin() at the safe zone's edges: where the head can really get to (the calibration)."""
        return self.room()

    # -- motion -------------------------------------------------------------------------------------------
    @abstractmethod
    def joystick(self, pan: float, tilt: float) -> None:
        """A human stick, -1..1 each (+ = camera right / up), the driver's own curve. Re-sent at least every
        WATCHDOG_S. Returns at once."""

    def stick_scale(self, max_dps: float) -> tuple[float, float]:
        """For a top speed on the human stick (deg/s; smart_tracker/stick.py asks once per axis's cap and uses that axis):
        the factor (0..1] per axis that joystick() values are multiplied by, so that full stick puts at most
        max_dps on air (the head's own top where that is lower) and the curve below keeps its shape. Never so low
        that the head's slowest speed is out of reach.
        This default is for continuous speeds (deg/s = stick x the top speed); a head with speed steps answers
        with the top of the bin of its fastest step not above max_dps (smart_tracker/head_kit.py Ladder.stick_scale)."""
        lim = self.limits
        return tuple(min(1.0, max(max_dps, lim.min_dps[k]) / lim.max_dps[k]) if lim.max_dps[k] > 0 else 1.0
                     for k in (0, 1))

    @abstractmethod
    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        """Turn at this speed (deg/s; + = camera right / up): the closest speed the head has, with ceiling=True
        never a faster one than asked. Re-sent at least every WATCHDOG_S. Returns at once."""

    @abstractmethod
    def move_by(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, *, take_s: float | None = None,
                cancel: Callable[[], bool] = never, via: "HeadDriver | None" = None) -> Moved:
        """Turn by this much (deg; pan + = camera right, tilt + = up) and come to rest. Blocks. take_s: aim to
        take about this long. cancel: checked all the time; True ends the move (stopped, done=False). via: the
        head the motion commands go through (the safe zone's wrapper hands itself in), default this one.
        Whatever the head needs to do it safely is the driver's (smart_tracker/head_kit.py has two ways). Returns what
        the head says it did."""

    @abstractmethod
    def stop(self) -> None:
        """Stop now. Any thread, returns at once, never raises; cheap when already stopped."""

    # -- position -----------------------------------------------------------------------------------------
    @abstractmethod
    def where_now(self, at: float | None = None) -> Where | None:
        """Where are you now? At rest and while moving; `at` (a time.time() in the recent past): where it was
        then (never past its newest reading). Where.measured says whether the head reported it. None = unknown."""

    @abstractmethod
    def last_reported(self) -> Where | None:
        """The newest angle the head itself reported (never worked out; it may be old: a head that reports only
        at rest gives its last rest report). None: it never reported."""

    @abstractmethod
    def wait_rest(self, timeout: float, cancel: Callable[[], bool] = never) -> Where | None:
        """Block until the head is at rest and has said where (at most timeout s; 0 = only ask now); None when it
        has not by then (or on cancel)."""

    @abstractmethod
    def air_rate(self) -> tuple[float, float]:
        """deg/s on air now (+ = right / up); (0, 0) at rest."""

    # -- health -------------------------------------------------------------------------------------------
    def _fault_changed(self, msg: str) -> None:
        cb = self.on_fault
        if cb:
            threading.Thread(target=cb, args=(self.fault, msg), daemon=True, name="on-fault").start()

    def status(self) -> dict:
        """The driver's own diagnostics, best effort; opaque to the app (shown as they come)."""
        return {}
