"""Head driver template for Smart Tracker. THE ONE TO COPY to drive your pan/tilt head.

This file is the one place the head contract and its rules are written down. The base class it fills in is
`smart_tracker.head.HeadDriver` (the interface only); the helpers a driver may compose are in `smart_tracker/head_kit.py`. The
drivers in smart_tracker/head_plugins/ are worked examples: one for a head that reports its angle while it moves
(continuous speeds), one for a head that reports it only at rest (speed steps, timed moves).

1. Copy this file into smart_tracker/head_plugins/ and rename it. The file name is
   the head's key in smart-tracker.json ("my_head.py" -> "my_head").
2. Fill in the members marked "write this" for your head.
3. Check it, it never moves the head:  .venv/bin/python -m smart_tracker.heads my_head
4. Choose it: ./smart-tracker --head my_head (saved as "head" in smart-tracker.json).

Smart Tracker speaks to a head only in degrees, degrees per second and seconds (time.time()). Everything your
head needs to make that happen (speed steps, timed blind moves, a slow start, its radio's faults) stays in your
driver: Smart Tracker never knows why your head behaves as it does.

Conventions:
- Motion: pan > 0 = the camera turns RIGHT, tilt > 0 = it turns UP (joystick, drive, move_by, air_rate).
- Angles (Where): pan grows to the camera's LEFT, in [0, 360); tilt grows UP.
- Where(pan, tilt, t, measured): t = when the angle was valid; measured = True when the head reported it,
  False when your driver worked it out.

What you write:
- open(): connect; may block (seconds), runs on a background thread. When the head isn't there, raise
  HeadNotFound(where, why) in plain words: they go into the "No head found" box. Do nothing at import time or in
  __init__ (driver files are loaded more than once); __init__ gets `saved` (what remember() returned last time)
  and `log`.
- limits: a Limits(max_dps, min_dps, tilt_range, level_tilt, picture_delay_s, max_step), per axis (pan, tilt):
  the fastest and slowest speeds (any speed cap applied), the tilt travel your head's own moves must stay
  inside (None = none known), the tilt at which the camera looks level (None = unknown), the command-to-picture
  delay to use while the camera's is not measured, and the largest step move_by does in one move when asked to
  take a given time (None = no limit; the calibration sizes its steps with it).
- joystick(pan, tilt): a human stick, -1..1 each, your own curve. Clamp; a value that is not a finite number is 0.
- stick_scale(max_dps) (optional): the factor per axis the app multiplies stick values by so that full stick
  puts at most max_dps on air (settings.json stickMaxPanDps / stickMaxTiltDps: called once per axis's cap, only
  that axis's factor used). The default suits continuous speeds; with speed steps return smart_tracker/head_kit.py
  Ladder.stick_scale.
- drive(pan_dps, tilt_dps, ceiling=False): turn at this speed: the closest your head has (ceiling=True: never a
  faster one than asked). smart_tracker/head_kit.py Ladder maps deg/s onto speed steps, Linear onto a continuous range.
- Both are re-sent at least every 0.5 s while motion is wanted; when they aren't, stop the head (your watchdog).
  Both return at once (well under 1 ms): never wait for the head there; send from a thread of your own if its
  library blocks. Refuse motion silently while your head can't be driven (see fault).
- move_by(pan_deg, tilt_deg, take_s=None, cancel=..., via=None) -> Moved: turn by this much and come to rest;
  blocks. take_s: aim to take about this long. cancel(): checked all the time; True ends the move. Send the
  motion through `via` (the safe zone hands itself in) when it is given. Whatever your head needs to do it safely
  is yours. Return what the head says it did: turned (pan right +, tilt up +), start, end (at rest), trace ((t,
  pan, tilt) from the start, the head's own account: its readings, or the speeds you commanded), done (False:
  cut short). The two ways in smart_tracker/head_kit.py: measured_move (a proportional loop on your readings, for a head
  that reports its angle while it moves) and timed_move (a speed held for deg / speed, for one that doesn't).
- stop(): from any thread, idempotent, never raises; "stop" is the next thing the head hears. Callers call it on
  every frame while the subject sits still: make it cheap when stopped.
- where_now(at=None): where it is now, at rest and while moving; `at` (a recent past time): where it was then,
  never past your newest reading. A head that reports its angle while moving answers with its readings
  (measured); one that reports only at rest works it out from its last rest pose and the speeds on air since
  (smart_tracker/head_kit.py DeadReckoning). None = unknown (no reading yet, link down, lost). Fast: called every frame.
- last_reported(): the newest angle your head itself reported, however old; never worked out. The safe zone
  judges by it: a head that reports while moving is stopped at the zone's edge, one that reports only at rest
  is clamped by its rest pose from before a move.
- wait_rest(timeout, cancel=...): block until the head is at rest and has said where; None if not within
  timeout (0 = only ask now).
- air_rate(): the deg/s on air now; (0, 0) at rest or when it can't be driven.
- close(): stop, then release the link. Idempotent; at most a few seconds. It must also work after a loss.

What you may write (defaults in HeadDriver):
- fault: None, or a Fault (smart_tracker/head.py) in your own words: kind "refusing" (motion refused until it clears:
  its label, reason, plain words, how long, advice, and the page's word and hint) or "lost" (the connection is
  gone for good: Smart Tracker closes your driver and looks for the head again with a new one).
  smart_tracker/head_kit.py has the usual two (link_down_fault, lost_fault). When it changes, call
  self._fault_changed(msg) (msg = your line about the change).
- room(): where the head may point (default: its tilt travel, no pan limit).
- describe(), remember(), status() (your own diagnostics: shown as they come, never read by the app),
  no_pose(wait_s), name, label, not_found_hint, input_grace_s.
- Packages your driver imports go into the same Python environment Smart Tracker runs in
  (ptz-smart-tracker/.venv: .venv/bin/pip install <package>).
"""

from __future__ import annotations

from smart_tracker.head import HeadDriver, HeadNotFound, Limits, Moved, Where, never


class Head(HeadDriver):
    name = "my_head"                  # the key: the file name without .py
    label = "My head"                 # "Smart Tracker looked for the My head on ..."
    not_found_hint = "Check the head is switched on and connected to this Mac."

    @property
    def limits(self) -> Limits:
        """Write this: your head's speeds, travel and picture delay."""
        return Limits(max_dps=(30.0, 30.0), min_dps=(0.1, 0.1), tilt_range=None, level_tilt=None,
                      picture_delay_s=0.35, max_step=(None, None))

    def describe(self) -> str:
        """One line for the terminal: "Head found: <this>"."""
        return self.label

    def open(self) -> None:
        """Write this: connect and get ready. May block. Raise HeadNotFound(where, why) if the head isn't there."""
        raise HeadNotFound("this Mac", "the template is not a driver")

    def joystick(self, pan: float, tilt: float) -> None:
        """Write this: -1..1 each, + = camera right / up. Returns at once."""
        raise NotImplementedError

    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        """Write this: deg/s, + = camera right / up; the closest speed you have. Returns at once."""
        raise NotImplementedError

    def move_by(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, *, take_s: float | None = None,
                cancel=never, via=None) -> Moved:
        """Write this: turn by this much and come to rest (e.g. return smart_tracker.head_kit.measured_move(self, ...))."""
        raise NotImplementedError

    def stop(self) -> None:
        """Write this: stop now. Any thread, returns at once, never raises."""
        raise NotImplementedError

    def where_now(self, at: float | None = None) -> Where | None:
        """Write this: where it is (at `at`, default now), at rest and while moving, or None."""
        raise NotImplementedError

    def last_reported(self) -> Where | None:
        """Write this: the newest angle the head reported, or None."""
        raise NotImplementedError

    def wait_rest(self, timeout: float, cancel=never) -> Where | None:
        """Write this: at rest and where, within timeout, or None."""
        raise NotImplementedError

    def air_rate(self) -> tuple[float, float]:
        """Write this: deg/s on air now, (0, 0) at rest."""
        raise NotImplementedError

    def close(self) -> None:
        """Stop, then release the link. Idempotent."""
        self.stop()

    def remember(self) -> dict:  # optional: saved under "heads": {"my_head": {...}} for next time
        return {}

    def status(self) -> dict:  # optional: your diagnostics, shown as they come
        return {}
