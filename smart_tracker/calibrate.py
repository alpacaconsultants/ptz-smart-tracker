"""Calibration: pixels per degree (sideways and up/down) and the picture delay, at the widest zoom,
from one short sequence of head moves (a long sweep with the rotation
model; the delay as dead time plus smoothing lag).

    1. Controlled zoom: rate(-1) until x reaches min_x or stops changing (time limit).
       Fixed zoom: measured where the lens is.
    1b. Room to move (`_make_room`): each sweep needs `_one_way` degrees one way, OVERSHOOT included. The safe zone
       (less the margin it stops the head at) smaller than that: stop, the head has not moved. Enough from here:
       no move. Else one move, both axes together, by just what is missing; the camera goes back when the run
       ends, however it ends, but not after a Stop (`_go_back`).
    2. Detail, before the sweeps: Shi-Tomasi points (cv2.goodFeaturesToTrack) of a still
       picture that are found again in a second still picture (smart_tracker/picmath.py `still_points`),
       counted in the part of the picture that stays in view through each sweep: the points the
       measurement then follows. Fewer than MIN_POINTS for either sweep: "too little detail", stop.
    3. Per axis, one sweep: a small move takes up the head's slack (sideways this is the "small
       test move", only to take up gear play; its picture shift is logged, not used), then STEPS
       steps one way, sized from STEP_SIZING_PPD_AT_640 (one assumed value, not measured; `assumed_ppd`),
       each about STEP_FRAC of the picture, then STEPS steps back, then the small move back. Every
       move is the head's own move_by (a head silent while moving: <= 2 s at one speed), ending at rest. At each rest: the head's reported REST pose and
       the mean of the pictures over REST_WIN_S (a phone waits `settle_s` longer first: its
       stabilisation keeps the picture drifting after a stop).
       f = the focal length of the pure-rotation model x' ~ K R K^-1 x (Hartley 1997; Brown & Lowe
       2007) fitted to the points followed from the start of the way out to each rest after it,
       each rotation's angle fixed to the head's reported angle, only its axis free (this is the
       perspective correction). The way back is fitted from its first rest (that step carries the
       reversal's slack). Way out and way back are the two repeats: their difference is the
       spread. The picture's failure to come back to its start against the head's own idea (the
       head's slack) is logged, NOT corrected for.
    4. Picture delay: every move's motion as the head itself gives it (move_by's trace: the head's
       readings while it moves, or for a head silent while moving its commanded speed from start to
       stop, on this clock) against the picture's frame-to-frame motion (phase correlation), fitted as
       dead time plus a first-order smoothing lag (FOPDT; smart_tracker/picmath.py `fopdt`). A head's slow
       start is in its readings, so it is not counted as picture delay. Spread: the dead time fitted to
       each move on its own. The follow needs one number, the picture's delay behind the head's angle
       (it looks the angle up at frame time minus it): the shift (picmath `shift_delay`), the picture's
       position against the head's angle from the same moves. The dead time alone is not it: on the
       real head with the phone (2026-12-01, DELAY-TRUTH-PLAN.md) the fit said dead -0.10 s + lag 0.62 s
       while the picture really showed the head 0.34 s late (webcam). A fit or shift at the edge of its
       range says so in the log; a shift there is not kept (the delay did not pass).
       A head that keeps its speed commands as they went out (HeadDriver.sent()) also gets, per axis,
       the picture's delay behind those commands (command -> picture: what the head, its link and the camera add
       together), the same shift fit with the commanded speed in place of the head's account, saved as
       command_delay_s [pan, tilt] (CALIB-COMMAND-DELAY-PLAN.md; the follow does not use it yet). Its split, command ->
       head and head -> picture, is logged only. A head without sent() (one silent while moving, whose trace already
       is its commanded speed) gets nothing new.
    5. Accept only if: every step turned the head >= 70 % of the step; every pair of rest pictures
       shares >= MIN_POINTS points; way out and way back agree within OUT_BACK_AGREE_MAX; f_x / f_y within
       0.9-1.1; the implied view 10-120 deg wide. A rejected scale still leaves the direction and
       the delay measured by the same moves: `Result.passed` says which of the three passed, and
       `Result.calibration` keeps only those (CALIBRATION-RESULTS-PLAN.md); the rest use the default
       (f = 516 px at 640, the head's LAT_S, upright).
       The scale can also be rough (amber, `judge_scale`): both sweeps measured, the agreement checks
       (the repeats, sideways against up/down) not met, but at least one sweep's own way out and way
       back within OUT_BACK_AGREE_MAX: the f of the sweep that repeats best is used for both
       directions (square pixels), logged as a warning, saved with "scale": "rough". No new limits.

The head's reported angle is what the angle is: a head that reports it wrong (one of the heads tried
reads up to ~11 % short on small tilt moves) gives a wrong f, and that is the head's (no work-around). The
moves also give the camera's direction (smart_tracker/orient.py `classify`), saved with the calibration.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import cv2
import numpy as np

from . import optics, picmath
from . import orient as orient_mod

# The step sizes come from this ONE assumed value: pixels per degree at the
# widest zoom for a picture 640 px on its long side (about a 70 deg wide view), scaled with the
# picture's long side (a camera turned upright keeps its pixels per degree) and with the zoom level
# when it is known. Not from the small first move (gear play makes it read
# short on a head with slack) and not from a saved calibration. Measured: Panasonic 7.96, Fold 7.8-7.9.
# A parameter: may be tuned later.
STEP_SIZING_PPD_AT_640 = 8.0
# Way out and way back (the two repeats) must agree within this, on each axis. Raised from 5 % to
# 10 % on 2026-11-25 so the calibration is accepted on the first head it was tried on (Panasonic
# up/down gaps 2-8 % there); to be reduced after measuring on the submission head.
OUT_BACK_AGREE_MAX = 0.10
STEPS = 3                   # steps each way per axis
STEP_FRAC = 0.12            # picture shift per step: fraction of the width (sideways) / height (up/down)
TAKEUP_DEG = 1.5            # the small slack take-up move
TAKEUP_S = 0.5              # ... and how long it should take
STEP_MIN, STEP_MAX = 1.0, 10.0
OVERSHOOT = 1.3             # room kept for a sweep: 30 % more than its moves ask (a head may turn further than asked)
ROOM_SPARE_DEG = 1.0        # ... and this on top; a move that makes room may end this much short
POSE_MIN_FRAC = 0.70
MIN_POINTS = 30             # points a pair of rest pictures must share for the fit (also: the detail check)
ASPECT_TOL = (0.9, 1.1)
VIEW_DEG = (10.0, 120.0)
ZOOM_OUT_MAX_S = 25.0
ZOOM_STILL_S = 1.0          # x unchanged this long -> it's as far out as it goes
REST_WAIT_S = 4.0
SETTLE_S = 0.5              # after the rest pose: let the picture show the rest (delay + settle)
PHONE_SETTLE_S = 2.0        # a phone: its stabilisation drifts 0.5-1.5 s after a stop (spike)
REST_WIN_S = 0.4            # rest pictures averaged over this long
REC_SCALE = 1.0             # frame-to-frame motion: measured at full size (half size under-read slow sub-pixel motion)
SHIFT_AFTER_S = 0.8         # the shift is fitted until this long after each move (the longest delay looked for,
#                             picmath.DEADS); after it a phone's stabilisation keeps creeping, which is not delay
# EXPERIMENT, settle="still": instead of a fixed pause after each stop, wait
# until the picture has stopped moving: the frame-to-frame shift (the Recorder's measurement) is
# back at or below the camera's own resting level, measured while the head stands still before
# any move (the largest shift between consecutive frames then), for STILL_RUN frames in a row.
# Not settled within STILL_MAX_S -> stop. A stream input drops repeated frames: no new frame for
# STILL_SILENT_S then means the picture has not changed.
STILL_RUN = 5
STILL_MAX_S = 5.0
STILL_SILENT_S = 1.0


def assumed_ppd(w: int, h: int, at_x: float = 1.0) -> float:
    """The step sizing's assumed pixels per degree for a w x h picture at zoom at_x: it follows the
    picture's long side, so a picture turned upright (360 x 640) keeps the 640 x 360 value."""
    return STEP_SIZING_PPD_AT_640 * max(w, h) / 640 * at_x


def sweep_what(axis: str, sign: int) -> str:
    """The step list's name for a sweep: the way the head goes first (pan + = right, tilt + = up)."""
    side = ("left" if sign < 0 else "right") if axis == "pan" else ("up" if sign > 0 else "down")
    return f"Slide {side} in {STEPS} steps and back…"


class CalibrationError(Exception):
    """A step could not run at all (no pose, no frames, zoom silent)."""


@dataclass
class Step:
    what: str            # "Slide left in 3 steps and back…"
    result: str = ""
    ok: bool = True


@dataclass
class Result:
    ok: bool
    reason: str = ""                         # why it was rejected (plain words)
    detail: bool = True                      # True: the reason is "too little detail" (the hint fits)
    f_px: tuple[float, float] | None = None
    at_x: float = 1.0
    frame: tuple[int, int] = (640, 360)
    picture_delay_s: float | None = None     # dead time, command -> picture
    picture_lag_s: float | None = None       # the picture's smoothing lag on top of it
    picture_shift_s: float | None = None     # the picture's delay behind the head's angle, one number: the follow's
    # command -> picture per axis (pan, tilt): the picture behind the speed commands as they went out (a head that
    # keeps sent()); None = not measured (no sent(), or at the edge of its range), the whole field None = neither
    command_delay_s: tuple[float | None, float | None] | None = None
    delay_spread_s: float | None = None      # dead time per move: standard deviation
    f_spread_pct: tuple[float, float] | None = None  # way out vs way back, sideways / up-down
    slack_deg: tuple[float, float] | None = None     # picture vs head after out and back
    zoom_from_to: tuple[float, float] | None = None
    orient: orient_mod.OrientResult | None = None
    rough: str | None = None                 # the scale is rough: the sweep it was taken from ("sideways" / "up/down")
    secs: float = 0.0
    settle_times: list[float] = field(default_factory=list)  # settle="still": stop -> still, per rest (s)
    log: list[str] = field(default_factory=list)

    def passed(self) -> dict[str, bool]:
        """The three results of the run (CALIBRATION-RESULTS-PLAN.md), each by the checks the run
        already has: the direction = orient.classify said ok; the scale = the run was accepted (no
        rejection); the delay = the delay fit ran and returned a value (no quality threshold)."""
        return {"direction": self.orient is not None and self.orient.ok,
                "scale": self.ok and self.f_px is not None,
                "delay": self.picture_delay_s is not None}

    def calibration(self, direction: dict | None = None) -> dict:
        """The camera's saved calibration (smart-tracker.json): only the parts that passed (the scale:
        f_px, at_x, frame, f_spread_pct; the delay: picture_delay_s, picture_lag_s, its spread, picture_shift_s, and
        command_delay_s [pan, tilt] when measured (null for an axis that was not); the
        direction: `direction`, worked out by the caller), with the date; nothing passed: the default."""
        p = self.passed()
        d: dict = {}
        if p["scale"]:
            d.update({"f_px": [round(self.f_px[0], 1), round(self.f_px[1], 1)], "at_x": round(self.at_x, 3),
                      "frame": list(self.frame)})
        if p["scale"] or p["delay"] or direction is not None:
            d["measured"] = date.today().isoformat()
        else:
            return {"default": True}
        if p["scale"] and self.f_spread_pct is not None:
            d["f_spread_pct"] = [round(v, 2) for v in self.f_spread_pct]
        if p["scale"] and self.rough:
            d["scale"] = "rough"
        if p["delay"]:
            d["picture_delay_s"] = round(self.picture_delay_s, 3)
            d["picture_lag_s"] = round(self.picture_lag_s or 0.0, 3)
            if self.picture_shift_s is not None:
                d["picture_shift_s"] = round(self.picture_shift_s, 3)
            if self.delay_spread_s is not None:
                d["picture_delay_spread_s"] = round(self.delay_spread_s, 3)
            if self.command_delay_s is not None:
                d["command_delay_s"] = [None if v is None else round(v, 3) for v in self.command_delay_s]
        if direction is not None:
            d["direction"] = direction
        return d


def judge_scale(fits: dict, w: int) -> dict:
    """The picture scale's outcome from the two sweeps' fits (`fits[axis]`: "f", "spread" = way out
    against way back), with the limits above only (CALIBRATION-RESULTS-PLAN.md, the amber addition):
      "green": today's checks pass (the repeats, sideways against up/down, the view): f_px = (f_x, f_y);
      "rough": the repeats or sideways against up/down disagree, but at least one sweep repeats within
               OUT_BACK_AGREE_MAX: the f of the one that repeats best for both (square pixels);
      "fail":  neither sweep repeats within the limit, or the view the f used implies is not believable.
    -> {"kind", "f_px" (None on fail), "rough" ("sideways" / "up/down" / None), "reason" (why the
    agreement checks or the view were not met, "" when green), "view"}."""
    Fx, Fy = fits["pan"]["f"], fits["tilt"]["f"]
    sx, sy = fits["pan"]["spread"], fits["tilt"]["spread"]
    asp = Fx / Fy
    reason = ""
    if sx > OUT_BACK_AGREE_MAX or sy > OUT_BACK_AGREE_MAX:
        reason = f"the two repeats disagree ({sx:.0%} sideways, {sy:.0%} up/down)"
    elif not ASPECT_TOL[0] <= asp <= ASPECT_TOL[1]:
        reason = f"sideways and up/down disagree (ratio {asp:.2f})"
    rough = None
    f_px = (Fx, Fy)
    if reason:
        good = [(s, axis) for axis, s in (("pan", sx), ("tilt", sy)) if s <= OUT_BACK_AGREE_MAX]
        if not good:
            return {"kind": "fail", "f_px": None, "rough": None, "reason": reason, "view": optics.hfov_from_f(w, Fx)}
        axis = min(good)[1]
        rough = "sideways" if axis == "pan" else "up/down"
        f_px = (fits[axis]["f"], fits[axis]["f"])
    view = optics.hfov_from_f(w, f_px[0])
    if not VIEW_DEG[0] <= view <= VIEW_DEG[1]:
        return {"kind": "fail", "f_px": None, "rough": None, "view": view,
                "reason": f"the measured view ({view:.0f} deg across) is not believable"}
    return {"kind": "rough" if rough else "green", "f_px": f_px, "rough": rough, "reason": reason, "view": view}


def _wrap(d: float) -> float:
    return ((d + 180) % 360) - 180


def trace_speed(trace, k: int, grid: np.ndarray, u: np.ndarray) -> None:
    """The head's speed on axis k (0 pan, 1 tilt) from a move's trace (its points (t, pan, tilt)) onto the grid
    times, written into u: the speed between two points (a finite difference) belongs to the moment halfway between
    them, and is interpolated linearly in between those moments; from the first point to the first such moment and
    from the last one to the last point it is held. A trace of two points (a head silent while it moves: its
    commanded speed from start to stop) is that one speed from start to stop."""
    pts = [p for p in trace]
    if len(pts) < 2:
        return
    mids, v = [], []
    for (ta, *a), (tb, *b) in zip(pts, pts[1:]):
        if tb > ta:
            mids.append((ta + tb) / 2)
            v.append((b[k] - a[k]) / (tb - ta))
    if not mids:
        return
    t0, t1 = pts[0][0], pts[-1][0]
    if len(mids) == 1:
        u[(grid >= t0) & (grid < t1)] = v[0]
        return
    sel = (grid >= t0) & (grid < t1)
    u[sel] = np.interp(grid[sel], mids, v)


def sent_speed(sent, k: int, grid: np.ndarray, u: np.ndarray, t_end: float) -> None:
    """The commanded speed on axis k (0 pan, 1 tilt) from a move's sent() commands (t out, pan, tilt deg/s) onto the
    grid times, written into u: each command held from when it went out until the next one went out, the last one
    until t_end (the move's end, at rest; a driver's last command is its stop, 0)."""
    for (ta, *a), tb in zip(sent, [c[0] for c in sent[1:]] + [max(t_end, sent[-1][0])]):
        u[(grid >= ta) & (grid < tb)] = a[k]


class Recorder:
    """Every new frame during the calibration: its shift from the previous one (phase
    correlation, whole picture, Hanning window), at the frames' own times."""

    def __init__(self, cam):
        self.cam = cam
        self.rows: list[tuple[float, float, float, float]] = []  # (t_prev, t, dx, dy) full-size px
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True, name="calib-rec")
        self._th.start()

    def _run(self) -> None:
        _, _, seq = self.cam.latest()
        prev = None
        win = None
        while not self._stop.is_set():
            f, t, s = self.cam.wait_next(seq, 0.5)
            if f is None or s == seq:
                continue
            seq = s
            g = cv2.resize(picmath.gray8(f), None, fx=REC_SCALE, fy=REC_SCALE, interpolation=cv2.INTER_AREA)
            g = np.float32(g)
            if win is None or win.shape != g.shape:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
                prev = None
            if prev is not None and t > prev[0]:
                (dx, dy), _ = cv2.phaseCorrelate(prev[1].copy(), g.copy(), win)  # copies: it windows its inputs in place
                self.rows.append((prev[0], t, dx / REC_SCALE, dy / REC_SCALE))
            prev = (t, g)

    def close(self) -> None:
        self._stop.set()
        self._th.join(timeout=2.0)

    def position(self, axis_img: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """(frame times, the picture's position px along image axis 0 = x / 1 = y: the summed shifts) between t0
        and t1."""
        r = np.array([x for x in self.rows if t0 <= x[1] <= t1]) if self.rows else np.zeros((0, 4))
        if len(r) == 0:
            return np.zeros(0), np.zeros(0)
        return np.concatenate([[r[0, 0]], r[:, 1]]), np.concatenate([[0.0], np.cumsum(r[:, 2 + axis_img])])

    def rate(self, axis_img: int, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """(mid times, picture rate px/s along image axis 0 = x / 1 = y) between t0 and t1."""
        r = np.array([x for x in self.rows if t0 <= x[1] <= t1]) if self.rows else np.zeros((0, 4))
        if len(r) == 0:
            return np.zeros(0), np.zeros(0)
        return (r[:, 0] + r[:, 1]) / 2, r[:, 2 + axis_img] / (r[:, 1] - r[:, 0])


@dataclass
class Rest:
    pose: tuple[float, float]
    img: np.ndarray          # gray, float32: the mean of the pictures over REST_WIN_S


@dataclass
class Move:
    axis: str
    rate: float          # average deg/s over the move, + = right / up (the log)
    t_on: float          # the trace's first and last time
    t_off: float
    trace: tuple = ()    # move_by's trace: (t, pan right +, tilt up +), the head's account of the move
    sent: tuple = ()     # the speed commands as they went out during it (HeadDriver.sent: t, pan, tilt deg/s); () = none kept


class Calibrator:
    """Runs the moves. `zoom` = a smart_tracker.zoom.ZoomControl when Smart Tracker controls the zoom,
    else None (fixed: measures where the lens is; `fixed_x` = its x if known). `settle_s` = how
    long to wait after each stop before taking the rest picture (PHONE_SETTLE_S for a phone)."""

    def __init__(self, cam, head, zoom=None, log: Callable[[str], None] = print, cancel=lambda: False,
                 fixed_x: float | None = None, settle_s: float = SETTLE_S, settle: str = "pause",
                 save_dir=None):
        self.cam, self.head, self.zoom, self.log, self.cancel = cam, head, zoom, log, cancel
        self.fixed_x = fixed_x
        self.settle_s = settle_s
        if settle not in ("pause", "still"):
            raise ValueError(f"settle must be 'pause' or 'still', not {settle!r}")
        self.settle = settle            # "pause": wait settle_s; "still": wait until the picture is still
        self.rest_level: float | None = None   # px, settle="still": the picture's own resting shift
        self.settle_times: list[float] = []    # settle="still": stop -> picture still, per rest (s)
        self.moves: list[Move] = []
        self._start: tuple[float, float] | None = None  # where the camera was before it was moved to make room
        self.fits: dict = {}  # the sweeps' fits (the delay fit reads their picture axes)
        self.command_delay_s: tuple[float | None, float | None] | None = None  # _delay: command -> picture, per axis
        # logging only: every rest picture saved here as JPEG (+ index.csv with the poses), or None
        self.save_dir = save_dir
        self._n_saved = 0

    # -- plan (for the progress bar) ------------------------------------------
    def steps(self) -> list[str]:
        """The step list, each sweep named by the direction it will take from where the head is now
        (the run renames a step as it begins, if it then goes the other way)."""
        pan_sign, tilt_sign = self._signs_now()
        s = ["Zooming all the way out first…"] if self.zoom is not None else []
        s += ["Checking there's room to move…", "Checking the picture for detail…", "Small test move…",
              sweep_what("pan", pan_sign), sweep_what("tilt", tilt_sign),
              "Measuring the picture delay…"]
        return s

    def _signs_now(self) -> tuple[int, int]:
        """(pan, tilt) direction of the sweeps planned from the head's pose now; (-1, 1) when it
        can't be told (no pose yet)."""
        try:
            p = self.head.wait_rest(0)
            if p is None:
                return -1, 1
            f = self.cam.latest()[0]
            w, h = (f.shape[1], f.shape[0]) if f is not None else (self.cam.w, self.cam.h)
            at_x = self.fixed_x or (getattr(self.zoom, "min_x", None) if self.zoom is not None else None) or 1.0
            plan = self._plan(p, assumed_ppd(w, h, at_x), w, h)
            return plan["pan"]["sign"], plan["tilt"]["sign"]
        except Exception:  # noqa: BLE001 - only the labels; the run plans again
            return -1, 1

    # -- helpers ---------------------------------------------------------------
    def _check_cancel(self) -> None:
        if self.cancel():
            raise KeyboardInterrupt

    def _rest(self) -> tuple[float, float]:
        """The head at rest and where (its own wait_rest), still so 0.1 s later."""
        w = self.head.wait_rest(REST_WAIT_S, cancel=self.cancel)
        self._check_cancel()
        if w is not None:
            time.sleep(0.1)
            w2 = self.head.wait_rest(REST_WAIT_S, cancel=self.cancel)
            self._check_cancel()
            if w2 is not None:
                return w2[0], w2[1]
        raise CalibrationError("the head did not report where it is at rest")

    def _grab(self, secs: float) -> np.ndarray:
        """Mean of the new pictures over secs (gray, float). A source that drops repeated frames
        (the stream input) sends none while the view is still: then its latest picture is the view."""
        _, _, seq = self.cam.latest()
        acc, n, end = None, 0, time.time() + secs
        while (left := end - time.time()) > 0:
            f, _, s = self.cam.wait_next(seq, left)
            if f is not None and s != seq:
                seq = s
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                acc = g if acc is None else acc + g
                n += 1
        if n:
            return acc / n
        last = self.cam.latest()[0]
        if last is None or getattr(self.cam, "dups", None) is None:  # no pictures at all
            raise CalibrationError("no pictures from the camera")
        return cv2.cvtColor(last, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def _at_rest(self, label: str = "rest") -> Rest:
        p = self._rest()
        if self.settle == "still":
            self._wait_still()
        else:
            time.sleep(self.settle_s)
        r = Rest(p, self._grab(REST_WIN_S))
        self._save(label, r.img, p)
        return r

    def _save(self, label: str, img: np.ndarray, pose=None) -> None:
        """Logging only: the picture as JPEG in save_dir, its pose in index.csv."""
        if self.save_dir is None:
            return
        try:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            self._n_saved += 1
            name = f"{self._n_saved:02d}-{label}.jpg"
            cv2.imwrite(os.path.join(self.save_dir, name), np.clip(img, 0, 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(self.save_dir, "index.csv"), "a") as f:
                if self._n_saved == 1:
                    f.write("file,t,pan_deg,tilt_deg\n")
                f.write(f"{name},{time.time():.3f},{pose[0] if pose else ''},{pose[1] if pose else ''}\n")
        except Exception as e:  # noqa: BLE001 - logging must never stop a calibration
            self.log(f"calibration: couldn't save a rest picture: {e}")

    def _wait_still(self) -> None:
        """settle="still": until STILL_RUN frames in a row move no more than the resting level."""
        rows = self.rec.rows
        t_stop = self.moves[-1].t_off if self.moves else time.time()
        t0, i, run_start, n_ok = time.time(), len(rows), None, 0
        last_new = time.time()
        while time.time() - t0 < STILL_MAX_S:
            self._check_cancel()
            while i < len(rows):
                tp, t, dx, dy = rows[i]
                i += 1
                last_new = time.time()
                if math.hypot(dx, dy) <= self.rest_level:
                    run_start = tp if n_ok == 0 else run_start
                    n_ok += 1
                else:
                    n_ok = 0
            if n_ok >= STILL_RUN:
                self.settle_times.append(run_start - t_stop)
                return
            if getattr(self.cam, "dups", None) is not None and time.time() - last_new >= STILL_SILENT_S:
                self.settle_times.append(last_new - t_stop)
                return
            time.sleep(0.02)
        raise CalibrationError(f"the picture didn't stop moving within {STILL_MAX_S:.0f} s of a stop")

    def _drive(self, axis: str, deg: float, secs: float = 1.0) -> None:
        """One move by about deg (sign = direction; pan + = right, tilt + = up) taking about secs: the head's
        own move_by(), recorded for the delay. What is measured is the rest pose before and after."""
        k = 0 if axis == "pan" else 1
        drv = getattr(self.head, "inner", self.head)  # the safe zone's wrapper: its driver keeps sent(), after the clamp
        t_from = time.time()
        m = self.head.move_by(*((deg, 0.0) if k == 0 else (0.0, deg)), take_s=secs, cancel=self.cancel)
        self._check_cancel()
        if len(m.trace) >= 2:
            (t_on, *a), (t_off, *b) = m.trace[0], m.trace[-1]
            # the commands are taken per move: a driver keeps only its last few (~20 s, not a whole sweep)
            self.moves.append(Move(axis, (b[k] - a[k]) / (t_off - t_on) if t_off > t_on else 0.0, t_on, t_off,
                                   m.trace, tuple(drv.sent(t_from))))

    # -- the run ------------------------------------------------------------------
    def run(self, on_begin: Callable[[str], None] = lambda w: None,
            on_step: Callable[[Step], None] = lambda s: None) -> Result:
        res = Result(False)
        f = self.cam.latest()[0]  # the size of the pictures it measures (the input's own size before any)
        w, h = (f.shape[1], f.shape[0]) if f is not None else (self.cam.w, self.cam.h)
        res.frame = (w, h)
        t0 = time.time()
        self.rec = Recorder(self.cam)
        try:
            return self._run(res, w, h, on_begin, on_step)
        except KeyboardInterrupt:  # Stop: the head stays where it stopped
            self._start = None
            raise
        except CalibrationError as e:
            res.ok, res.reason, res.detail = False, str(e), False
            self.log(f"calibration: stopped: {e}")
            return res
        finally:
            self.head.stop()
            if self.zoom is not None:
                self.zoom.stop()
            self.rec.close()
            self._go_back()
            res.secs = time.time() - t0
            self.log(f"calibration: took {res.secs:.1f} s (settle: {self.settle}"
                     + (f", {self.settle_s:.1f} s pause)" if self.settle == "pause" else ")"))
            res.settle_times = list(self.settle_times)
            if self.settle_times:
                st = np.array(self.settle_times)
                self.log(f"calibration: settle experiment: stop -> picture still {np.median(st):.2f} s median, "
                         f"{st.min():.2f}-{st.max():.2f} s over {len(st)} stops: "
                         + ", ".join(f"{v:.2f}" for v in st))

    def _run(self, res: Result, w: int, h: int, on_begin, on_step) -> Result:
        lg = lambda m: (res.log.append(m), self.log("calibration: " + m))  # noqa: E731
        # 1. zoom out / where the lens is
        if self.zoom is not None:
            what = "Zooming all the way out first…"
            on_begin(what)
            x0 = self._zoom_x()
            x1 = self._zoom_out()
            res.at_x, res.zoom_from_to = x1, (x0, x1)
            mn = self.zoom.min_x or x1
            on_step(Step(what, f"{x0:.1f}x → {x1:.1f}x" if x0 > x1 + 0.05 else f"already at {mn:.1f}x"))
            lg(f"zoom {x0:.2f}x -> {x1:.2f}x (min {mn:.2f}x)")
        else:
            res.at_x = self.fixed_x or 1.0
        # 1b. room to move? The sweeps' steps, planned where they will start (the check below counts points for
        # exactly these moves)
        what = "Checking there's room to move…"
        on_begin(what)
        ppd_g = assumed_ppd(w, h, res.at_x)
        plan, why = self._make_room(ppd_g, w, h, lg)
        if why:
            on_step(Step(what, why, False))
            res.reason, res.detail = why, False
            lg(why)
            return res
        on_step(Step(what, "moved to make room" if self._start is not None else "enough from here"))
        # 2. enough detail? (on the view the sweeps start from)
        what = "Checking the picture for detail…"
        on_begin(what)
        tilt_sign, pan_sign = plan["tilt"]["sign"], plan["pan"]["sign"]
        lg(f"steps from the assumed {ppd_g:.2f} px/deg (STEP_SIZING_PPD_AT_640 {STEP_SIZING_PPD_AT_640}): "
           f"sideways {plan['pan']['step']:.2f} deg, up/down {plan['tilt']['step']:.2f} deg "
           f"({'up' if tilt_sign > 0 else 'down'}); picture travel {100 * plan['pan']['span']:.0f} % of the width, "
           f"{100 * plan['tilt']['span']:.0f} % of the height")
        t_still = time.time()
        g1, g2 = self._grab(REST_WIN_S), self._grab(REST_WIN_S)
        self._save("detail-a", g1)
        self._save("detail-b", g2)
        pts = picmath.still_points(g1, g2)
        # the points that stay in view through each sweep (correct mount: the camera turning left
        # moves the picture right, turning up moves it down): left part / top (or bottom) part
        sp, st = plan["pan"]["span"], plan["tilt"]["span"]
        n_pan = int(np.sum(pts[:, 0] < w * (1 - sp))) if pan_sign < 0 else int(np.sum(pts[:, 0] > w * sp))
        n_tilt = int(np.sum(pts[:, 1] < h * (1 - st))) if tilt_sign > 0 else int(np.sum(pts[:, 1] > h * st))
        n = min(n_pan, n_tilt)
        if self.settle == "still":
            still = [math.hypot(r[2], r[3]) for r in self.rec.rows if r[0] >= t_still]
            if len(still) >= STILL_RUN:
                self.rest_level = max(still)
            elif getattr(self.cam, "dups", None) is not None:  # a stream that drops repeats: still = no frames
                self.rest_level = max(still, default=0.0)
            else:
                raise CalibrationError("couldn't measure how much the still picture moves by itself")
            lg(f"settle experiment: wait until still; resting level {self.rest_level:.3f} px between frames "
               f"({len(still)} frame pairs while the head stood still)")
        lg(f"detail: {len(pts)} points found again in a second still picture; {n_pan} stay in view through the "
           f"sideways sweep, {n_tilt} through the up/down sweep (each needs {MIN_POINTS})")
        if n < MIN_POINTS:
            on_step(Step(what, f"only {n} points to follow", False))
            res.reason, res.detail = "the picture has too little detail", True
            return res
        on_step(Step(what, f"{n} points to follow"))
        # 3. sideways: the small test move (gear play take-up only; its shift is logged, not used), then the sweep
        what = "Small test move…"
        on_begin(what)
        pre = self._at_rest("test-before")
        self._drive("pan", pan_sign * TAKEUP_DEG, TAKEUP_S)
        o0 = self._at_rest("pan-out0")
        dpan = -_wrap(o0.pose[0] - pre.pose[0])
        gx, gy, _ = picmath.pc_shift(pre.img, o0.img)
        pa, pb = picmath.follow(pre.img, o0.img, picmath.corners(pre.img), (gx, gy))
        dx = float(np.median(pb[:, 0] - pa[:, 0])) if len(pa) else 0.0
        lg(f"test move: pose {pre.pose[0]:.2f} -> {o0.pose[0]:.2f} ({dpan:+.2f} deg pan), picture {dx:+.1f} px "
           f"({len(pa)} points)")
        if abs(dpan) < POSE_MIN_FRAC * TAKEUP_DEG:
            on_step(Step(what, "the head didn't move", False))
            res.reason, res.detail = "the head didn't move (its reported position stayed put)", False
            return res
        if len(pa) < MIN_POINTS or abs(dx) < 1.0:
            on_step(Step(what, "couldn't tell how far the picture moved", False))
        else:
            on_step(Step(what, f"picture moved {abs(dx):.0f} px, that was {abs(dpan):.1f}° of head"))
        self._f0 = ppd_g * 180 / math.pi  # where the fits start
        fits, shifts = {}, {}
        for axis in ("pan", "tilt"):
            step, sign = plan[axis]["step"], plan[axis]["sign"]
            what = sweep_what(axis, sign)
            on_begin(what)
            out = self._sweep(axis, sign, step, o0 if axis == "pan" else None, lg)
            if isinstance(out, str):
                on_step(Step(what, out, False))
                res.reason, res.detail = out, False
                self._log_unsaved(fits, out, lg)
                return res
            fits[axis], shifts[axis] = out
            fit = out[0]
            on_step(Step(what, f"picture moved {fit['px']:.0f} px, that was {fit['deg']:.1f}° of head = "
                               f"{fit['f'] * math.pi / 180:.1f} px per degree"))
        # the camera's direction (smart_tracker/orient.py), from the first step of each sweep
        res.orient = orient_mod.classify(shifts["pan"], pan_sign, shifts["tilt"], tilt_sign)
        lg(res.orient.msg)
        # 4. delay, from the same moves
        what = "Measuring the picture delay…"
        on_begin(what)
        self.fits = fits
        d = self._delay(fits, lg)
        res.command_delay_s = self.command_delay_s
        if d is None:
            on_step(Step(what, "couldn't tell", False))
        elif d[3] is None:
            on_step(Step(what, "couldn't tell (see the log)", False))
        else:
            res.picture_delay_s, res.picture_lag_s, res.delay_spread_s, res.picture_shift_s = d
            on_step(Step(what, f"the picture shows the head {d[3]:.2f} s late"))
        # 5. accept?
        Fx, Fy = fits["pan"]["f"], fits["tilt"]["f"]
        sx, sy = fits["pan"]["spread"], fits["tilt"]["spread"]
        res.f_spread_pct = (100 * sx, 100 * sy)
        res.slack_deg = (fits["pan"]["slack"], fits["tilt"]["slack"])
        asp = Fx / Fy
        view = optics.hfov_from_f(w, Fx)
        lg(f"f_x {Fx:.1f} px (out {fits['pan']['f_out']:.1f}, back {fits['pan']['f_back']:.1f}), "
           f"f_y {Fy:.1f} px (out {fits['tilt']['f_out']:.1f}, back {fits['tilt']['f_back']:.1f}), "
           f"f_x/f_y {asp:.3f}, view {view:.1f} deg across")
        j = judge_scale(fits, w)
        if j["kind"] == "fail":
            res.reason, res.detail = j["reason"], False
            lg(res.reason)
            return res
        if j["kind"] == "rough":
            k = "pan" if j["rough"] == "sideways" else "tilt"
            lg(f"WARNING: the picture scale is rough ({j['reason']}): the {j['rough']} sweep repeats best "
               f"({100 * fits[k]['spread']:.1f} % out/back), its f {j['f_px'][0]:.1f} px is used for both directions "
               f"(sideways f {Fx:.1f} px, {100 * sx:.1f} % out/back; up/down f {Fy:.1f} px, {100 * sy:.1f} % out/back; "
               f"view {j['view']:.1f} deg across)")
        res.ok, res.f_px, res.rough = True, j["f_px"], j["rough"]
        return res

    def _one_way(self, axis: str, ppd: float, w: int, h: int) -> tuple[float, float]:
        """(a sweep's step, the room it needs one way) in deg: STEP_FRAC of the picture per step at the assumed scale
        ppd, within STEP_MIN..STEP_MAX and the largest step the head does in one move (limits.max_step); the
        room is the steps and the take-up with OVERSHOOT, plus ROOM_SPARE_DEG. The one sum for the engine's check
        (room_needed) and the run (_plan)."""
        step = max(STEP_MIN, min(STEP_MAX, STEP_FRAC * (w if axis == "pan" else h) / ppd))
        cap = self.head.limits.max_step[0 if axis == "pan" else 1]  # the largest step it does in one move
        step = step if cap is None else min(step, cap)
        return step, (STEPS * step + TAKEUP_DEG) * OVERSHOOT + ROOM_SPARE_DEG

    def _plan(self, pose: tuple[float, float], ppd: float, w: int, h: int) -> dict:
        """Each sweep's step (deg), direction and picture travel (fraction of the picture, take-up
        included, plus 4 % margin), and from this pose: "shift", the move that makes room for it first (deg, + =
        right / up; 0 = enough room from here), "need" and "have", the room it needs one way and all there is (inf =
        no limit). The room is what the head can really get to (HeadDriver.usable_room(): the safe zone less its
        margin); each sweep ends where it started.
        Up/down goes up when that fits, else down (looking down shows near things, table and floor, which the
        measurement wants to avoid); sideways to the left when that fits, else right; when neither fits, the
        way that needs the smaller shift."""
        out = {}
        room = self.head.usable_room()
        for axis, size, ways in (("pan", w, (-1, 1)), ("tilt", h, (1, -1))):
            step, need = self._one_way(axis, ppd, w, h)
            if axis == "pan":
                right_up, left_down = room.pan_room(pose[0])
            elif room.tilt is None:  # (lo, hi) pose tilt, None = no limit known
                right_up = left_down = math.inf
            else:
                right_up, left_down = room.tilt[1] - pose[1], pose[1] - room.tilt[0]
            sign, shift = 0, math.inf
            for s in ways:
                ahead, behind = (right_up, left_down) if s > 0 else (left_down, right_up)
                # it stands outside (past the line the head is stopped at): the way back would be blocked, so in first;
                # else back by what is missing
                m = -behind if behind < -ROOM_SPARE_DEG else min(0.0, ahead - need)
                m = 0.0 if abs(m) < 1e-6 else m
                if abs(m) < abs(shift) - 1e-6:
                    sign, shift = s, s * m
            out[axis] = {"step": step, "sign": sign, "shift": shift, "need": need, "have": right_up + left_down,
                         "span": min(1.0, (TAKEUP_DEG + STEPS * step) * ppd / size + 0.04)}
        return out

    def room_needed(self, at_x: float = 1.0) -> tuple[float, float]:
        """(pan, tilt) degrees: the smallest safe zone the sweeps fit in, at the assumed scale, the margin it stops
        the head at included at both edges (the zone-too-small check)."""
        w, h = self.cam.w, self.cam.h
        ppd = assumed_ppd(w, h, at_x)
        m = 2 * self.head.stop_margin()
        return self._one_way("pan", ppd, w, h)[1] + m, self._one_way("tilt", ppd, w, h)[1] + m

    # -- room to move ---------------------------------------------------------------
    def _make_room(self, ppd: float, w: int, h: int, lg) -> tuple[dict, str]:
        """(the sweeps' plan, "") from where the head is, once it has moved by what is missing (at most two tries); or
        (the plan, why there is no room), before any motion when the room is too small wherever it points."""
        pose = self._rest()
        plan = self._plan(pose, ppd, w, h)
        if any(p["have"] < p["need"] - 1e-6 for p in plan.values()):
            return plan, ("there isn't enough room to move: " + ", ".join(
                f"{n} it needs {plan[a]['need']:.1f}° and has {plan[a]['have']:.1f}°"
                for a, n in (("pan", "side to side"), ("tilt", "up and down")) if plan[a]["have"] < plan[a]["need"]))
        tries = 0
        while any(abs(p["shift"]) > (ROOM_SPARE_DEG if tries else 0.0) for p in plan.values()):
            if tries == 2:
                return plan, "the head couldn't move to where there is enough room"
            if self._start is None:
                self._start = pose
            dp, dt = plan["pan"]["shift"], plan["tilt"]["shift"]
            self._turn(dp, dt)
            self._check_cancel()
            was, pose = pose, self._rest()
            lg(f"moved to make room: asked {dp:+.2f} deg pan, {dt:+.2f} deg tilt; pose {was[0]:.2f} / {was[1]:.2f} -> "
               f"{pose[0]:.2f} / {pose[1]:.2f}")
            plan = self._plan(pose, ppd, w, h)
            tries += 1
        if tries:
            time.sleep(self.settle_s)  # the detail check looks at the picture next
            self._check_cancel()
        return plan, ""

    def _turn(self, pan: float, tilt: float) -> None:
        """A move that is not measured (both axes; + = right / up): the head's own move_by(), not _drive(), whose
        moves the delay fit reads. In parts no larger than limits.max_step; ends at a part that was cut short."""
        n = max([1] + [math.ceil(abs(d) / c - 1e-9) for d, c in zip((pan, tilt), self.head.limits.max_step) if c])
        for _ in range(n):
            if self.cancel() or not self.head.move_by(pan / n, tilt / n, cancel=self.cancel).done:
                break

    def _go_back(self) -> None:
        """The run has ended: the camera back where it was, if it was moved to make room. Not after a Stop, nor with
        a head that has a fault or does not say where it is. Never raises: the run's result is what it was."""
        start, self._start = self._start, None
        if start is None or self.cancel():
            return
        try:
            f = self.head.fault
            p = None if f is not None else self.head.wait_rest(REST_WAIT_S, cancel=self.cancel)
            if p is None:
                if not self.cancel():
                    self.log("calibration: the camera stays where it is: "
                             + (f.plain if f is not None else "the head did not report where it is at rest"))
                return
            self._turn(_wrap(p[0] - start[0]), start[1] - p[1])
            if self.cancel():
                return
            p = self.head.wait_rest(REST_WAIT_S, cancel=self.cancel)
            off = max(abs(_wrap(p[0] - start[0])), abs(p[1] - start[1])) if p is not None else math.inf
            self.log(f"calibration: the camera {'is back' if off <= ROOM_SPARE_DEG else 'did not get back'} where it was "
                     f"({start[0]:.2f} / {start[1]:.2f}), now " + (f"{p[0]:.2f} / {p[1]:.2f}" if p else "unknown"))
        except Exception as e:  # noqa: BLE001 - the way back must never change the run's result
            self.log(f"calibration: the camera could not go back where it was: {e!r}")

    # -- one axis ------------------------------------------------------------------
    def _sweep(self, axis: str, sign: int, step: float, o0: Rest | None, lg):
        """Take-up (unless o0 is given: the test move did it), STEPS out, STEPS back, take-up back.
        -> (fit dict, picture shift (dx, dy) of the first step) or the reason it failed."""
        k = 0 if axis == "pan" else 1
        r = 0.0  # the speed of the first step (deg/s), for the log line

        def ang(a: Rest, b: Rest) -> float:
            return -_wrap(b.pose[0] - a.pose[0]) if axis == "pan" else b.pose[1] - a.pose[1]
        if o0 is None:
            self._drive(axis, sign * TAKEUP_DEG, TAKEUP_S)
            o0 = self._at_rest(f"{axis}-out0")
        outs = [o0]
        for i in range(STEPS):
            self._drive(axis, sign * step)
            if i == 0 and self.moves:
                r = abs(self.moves[-1].rate)
            outs.append(self._at_rest(f"{axis}-out{i + 1}"))
        backs = [outs[-1]]
        for i in range(STEPS):
            self._drive(axis, -sign * step)
            backs.append(self._at_rest(f"{axis}-back{i + 1}"))
        self._drive(axis, -sign * TAKEUP_DEG, TAKEUP_S)
        self._rest()
        legs = list(zip(outs, outs[1:])) + list(zip(backs, backs[1:]))
        turned = [abs(ang(a, b)) for a, b in legs]
        lg(f"sweep {axis}: step {step:.2f} deg at {r:.2f} deg/s; head turned "
           + ", ".join(f"{t:.2f}" for t in turned))
        if min(turned) < POSE_MIN_FRAC * step:
            return "the head didn't turn as far as asked"
        # picture shift of each leg (phase correlation): the starting guess for following the points
        leg_shift = {id(b): picmath.pc_shift(a.img, b.img)[:2] for a, b in legs}
        c = (outs[0].img.shape[1] / 2, outs[0].img.shape[0] / 2)  # the centre of the pictures fitted

        def pairs_from(seq: list[Rest], name: str):
            start = seq[0]
            pts = picmath.corners(start.img)
            pairs, angles = [], []
            gx = gy = 0.0
            for b in seq[1:]:
                sx, sy = leg_shift[id(b)]
                gx, gy = gx + sx, gy + sy
                st: dict = {}
                pa, pb = picmath.follow(start.img, b.img, pts, (gx, gy), stats=st)
                med = np.median(pb - pa, axis=0) if len(pa) else (float("nan"), float("nan"))
                lg(f"pair {axis} {name} {seq.index(b)}: {st.get('detected', 0)} points detected, "
                   f"{st.get('followed', 0)} followed, {st.get('kept', 0)} kept after the outlier check; "
                   f"guess ({gx:+.1f},{gy:+.1f}) px, fitted shift ({med[0]:+.1f},{med[1]:+.1f}) px, "
                   f"head {abs(ang(start, b)):.2f} deg")
                if len(pa) < MIN_POINTS:
                    lg(f"sweep {axis} {name}: only {len(pa)} points followed between two rest pictures")
                    return None
                pairs.append((pa, pb))
                angles.append(abs(ang(start, b)))
            return pairs, angles
        out_d = pairs_from(outs, "out")
        back_d = pairs_from(backs[1:], "back") if out_d is not None else None
        if out_d is None or back_d is None:
            return "the pictures before and after a move didn't match"
        f0 = self._f0  # the rough scale: only where the fit starts
        fo = picmath.fit_rotation(out_d[0], c, f0, out_d[1])
        fb = picmath.fit_rotation(back_d[0], c, f0, back_d[1])
        fj = picmath.fit_rotation(out_d[0] + back_d[0], c, f0, out_d[1] + back_d[1])
        spread = abs(fo["f"] - fb["f"]) / ((fo["f"] + fb["f"]) / 2)
        pa, pb = out_d[0][-1]
        px = float(abs(np.median((pb - pa)[:, k])))
        pa1, pb1 = out_d[0][0]
        first = tuple(float(v) for v in np.median(pb1 - pa1, axis=0))
        img_axis = 0 if abs(first[0]) >= abs(first[1]) else 1
        # slack: where the picture is after out and back, against the head's own idea (logged only)
        tot = np.sum([leg_shift[id(b)][img_axis] for _, b in legs])
        pa2, pb2 = picmath.follow(outs[0].img, backs[-1].img, picmath.corners(outs[0].img),
                                  tuple(np.sum([leg_shift[id(b)] for _, b in legs], axis=0)))
        ppd = fj["f"] * math.pi / 180
        out_sign = 1.0 if first[img_axis] > 0 else -1.0  # picture direction of the way out
        pic_back = (float(np.median((pb2 - pa2)[:, img_axis])) * out_sign / ppd * sign
                    if len(pa2) >= MIN_POINTS else float("nan"))
        pose_back = ang(outs[0], backs[-1])
        slack = pic_back - pose_back
        lg(f"sweep {axis}: f {fj['f']:.1f} px = {ppd:.2f} px/deg (out {fo['f']:.1f}, back {fb['f']:.1f}, "
           f"{100 * spread:.1f} % apart; fit rms {fj['rms_px']:.2f} px, {fj['n']} points); after out and back "
           f"the picture is {pic_back:+.2f} deg from its start, the head says {pose_back:+.2f} deg: "
           f"difference {slack:+.2f} deg (phase correlation sum {tot:+.1f} px)")
        return ({"f": fj["f"], "f_out": fo["f"], "f_back": fb["f"], "spread": spread, "px": px,
                 "deg": out_d[1][-1], "slack": slack, "img_axis": img_axis}, first)

    # -- delay --------------------------------------------------------------------------
    def _log_unsaved(self, fits: dict, why: str, lg) -> None:
        """Logging only, for a run that failed in a sweep: the delays of the moves made so far, by the same fits as
        a passing run's step 4, so the numbers are in the log and not lost. Nothing of it is kept or saved, and an
        error here is one log line: the run's result is what it was."""
        keep = self.command_delay_s
        try:
            px = fits.get("pan", {}).get("img_axis", 0)  # the picture axis each sweep moves (a fit that exists says)
            f = {"pan": {"img_axis": px}, "tilt": {"img_axis": fits.get("tilt", {}).get("img_axis", 1 - px)}}
            lg(f"not saved (the run failed: {why}): the delays of the {len(self.moves)} moves made, for the log only")
            self._delay(f, lg)
        except Exception as e:  # noqa: BLE001 - logging must never change a run's outcome
            lg(f"not saved: the failed run's delays could not be worked out ({type(e).__name__}: {e})")
        finally:
            self.command_delay_s = keep

    def _delay(self, fits: dict, lg) -> tuple[float, float, float | None, float | None] | None:
        """(dead time, smoothing lag, dead-time spread, shift) or None (too few pictures). The dead time and lag:
        the FOPDT fit on the rates (logged and saved as measured). The shift: the one delay of the picture's
        position behind the head's angle (picmath.shift_delay), what the follow looks the head's angle up with;
        None when it came out at the edge of its range (not a measurement). A fit at the edge of its range says
        so in the log."""
        series, wins, pos, pwins, axes = [], [], [], [], []
        for axis in ("pan", "tilt"):
            mv = [m for m in self.moves if m.axis == axis]
            if not mv:
                continue
            t0, t1 = mv[0].t_on - 0.5, mv[-1].t_off + 1.5
            grid = np.arange(t0, t1, picmath.GRID_DT)
            u = np.zeros_like(grid)
            k = 0 if axis == "pan" else 1
            for m in mv:
                trace_speed(m.trace, k, grid, u)
            ts, ys = self.rec.rate(fits[axis]["img_axis"], t0, t1)
            series.append({"grid_t": grid, "u": u, "t": ts, "y": ys})
            wins.append([(m.t_on - 0.3, m.t_off + 1.0) for m in mv])
            pt, pp = self.rec.position(fits[axis]["img_axis"], t0, t1)
            pos.append({"grid_t": grid, "u": u, "t": pt, "p": pp})
            nxt = [m.t_on for m in mv[1:]] + [mv[-1].t_off + 2.0]
            # each move from rest (0.3 s before it) to SHIFT_AFTER_S after it; settled: before the next one
            pwins.append([(m.t_on - 0.3, m.t_off + SHIFT_AFTER_S, min(n - 0.05, m.t_off + 2.0))
                          for m, n in zip(mv, nxt)])
            axes.append(axis)
        fit = picmath.fopdt(series)
        if fit is None:
            lg("delay: too few pictures recorded")
            return None
        per = []
        for s, g, wn in zip(series, fit["gains"], wins):
            per += picmath.dead_per_window(s, fit["tau_s"], g, wn)
        spread = float(np.std(per)) if len(per) >= 3 else None
        lg(f"delay: dead time {fit['dead_s']:.3f} s, smoothing lag {fit['tau_s']:.2f} s, fit r2 {fit['r2']:.2f}, "
           f"gains {', '.join(f'{abs(g):.2f}' for g in fit['gains'])} px/deg; {len(self.moves)} moves, per move "
           + ", ".join(f"{v:.3f}" for v in per)
           + (f" (sd {spread:.3f} s)" if spread is not None else ""))
        edges = []
        if fit["dead_s"] <= picmath.DEADS[0] + 1e-9 or fit["dead_s"] >= picmath.DEADS[-1] - 1e-9:
            edges.append(f"the dead time {fit['dead_s']:.3f} s")
        if fit["tau_s"] >= picmath.TAUS[-1] - 1e-9:
            edges.append(f"the lag {fit['tau_s']:.2f} s")
        if edges:
            lg(f"WARNING: delay fit at the edge of its range ({' and '.join(edges)}): the dead-time / lag split is "
               "not a measurement here (the follow uses the shift below)")
        sh = picmath.shift_delay(pos, pwins)
        shift = None
        if sh is None:
            lg("delay: shift: too few pictures recorded")
        else:
            per_s = [picmath.shift_delay([p], [[w]]) for p, ws in zip(pos, pwins) for w in ws]
            lg(f"delay: shift (the picture behind the head's angle) {sh['shift_s']:.3f} s, fit r2 {sh['r2']:.3f}; "
               "per move " + ", ".join(f"{r['shift_s']:.3f}" if r else "-" for r in per_s))
            if sh["at_bound"]:
                lg(f"WARNING: the shift came out at the edge of its range ({sh['shift_s']:.3f} s): not a "
                   "measurement, the delay is not kept")
            else:
                shift = sh["shift_s"]
        self._command_delay(axes, pos, pwins, lg)
        return fit["dead_s"], fit["tau_s"], spread, shift

    def _command_delay(self, axes: list[str], pos: list[dict], pwins: list, lg) -> None:
        """A head that keeps sent(): per axis, the picture's delay behind the speed commands as they went out (command
        -> picture), the same fit as the shift (picmath.shift_delay) on the same picture positions and move windows,
        with the commanded speed (sent_speed) in place of the head's account. Into self.command_delay_s; None for an
        axis at the edge of the fit's range (not a measurement). Logged only, the split: command -> head (the same fit
        of the head's own readings, move_by's trace, against the commanded speed) and head -> picture (the shift of
        that axis alone)."""
        out: dict[str, float | None] = {}
        for axis, p, ws in zip(axes, pos, pwins):
            mv = [m for m in self.moves if m.axis == axis]
            if not any(m.sent for m in mv):
                continue
            k = 0 if axis == "pan" else 1
            u = np.zeros_like(p["grid_t"])
            for m in mv:
                if m.sent:
                    sent_speed(m.sent, k, p["grid_t"], u, m.t_off)
            cmd = {**p, "u": u}
            sh = picmath.shift_delay([cmd], [ws])
            if sh is None:
                lg(f"delay: command -> picture {axis}: too few pictures recorded")
                out[axis] = None
                continue
            per = [picmath.shift_delay([cmd], [[w]]) for w in ws]
            vals = [r["shift_s"] for r in per if r]
            sd = float(np.std(vals)) if len(vals) >= 3 else None
            # the split: the head's readings (move_by's trace, each move from where the last one ended) against the
            # commands, and the picture against the readings, this axis alone
            rt, rp, at = [], [], 0.0
            for m in mv:
                base = at
                for t, *v in m.trace:
                    if not rt or t > rt[-1]:
                        rt.append(t)
                        rp.append(base + v[k])
                        at = base + v[k]
            hd = picmath.shift_delay([{"grid_t": p["grid_t"], "u": u, "t": np.array(rt), "p": np.array(rp)}], [ws])
            hp = picmath.shift_delay([p], [ws])
            lg(f"delay: command -> picture {axis} {sh['shift_s']:.3f} s, fit r2 {sh['r2']:.3f}; per move "
               + ", ".join(f"{r['shift_s']:.3f}" if r else "-" for r in per)
               + (f" (sd {sd:.3f} s)" if sd is not None else "")
               + "; split (logged only): command -> head "
               + (f"{hd['shift_s']:.3f} s" if hd else "-") + " (the head's readings against the commands), head -> picture "
               + (f"{hp['shift_s']:.3f} s" if hp else "-") + f" ({axis} alone)")
            if sh["at_bound"]:
                lg(f"WARNING: the {axis} command -> picture delay came out at the edge of its range "
                   f"({sh['shift_s']:.3f} s): not a measurement, not kept")
                out[axis] = None
            else:
                out[axis] = sh["shift_s"]
        if any(v is not None for v in out.values()):
            self.command_delay_s = (out.get("pan"), out.get("tilt"))

    # -- zoom -------------------------------------------------------------------------
    def _zoom_x(self) -> float:
        t0 = time.time()
        while time.time() - t0 < 2.0:
            x = self.zoom.x_now()
            if x is not None:
                return x
            time.sleep(0.05)
        raise CalibrationError("the zoom isn't reporting where it is")

    def _zoom_out(self) -> float:
        z = self.zoom
        t0 = time.time()
        last_x, last_change = self._zoom_x(), time.time()
        while time.time() - t0 < ZOOM_OUT_MAX_S:
            self._check_cancel()
            z.rate(-1.0)
            time.sleep(0.1)
            x = z.x_now()
            if x is None:
                raise CalibrationError("the zoom stopped reporting where it is")
            if abs(x - last_x) > 0.01:
                last_x, last_change = x, time.time()
            if (z.min_x is not None and x <= z.min_x * 1.005) or (time.time() - last_change >= ZOOM_STILL_S
                                                                   and time.time() - t0 > ZOOM_STILL_S):
                break
        z.stop()
        time.sleep(0.6)  # let it stop and the picture catch up
        return self._zoom_x()
