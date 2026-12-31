"""Follow: estimate -> control, per axis (FOLLOW-PLAN.md, EDGE-FILTER-PLAN.md).

Pure maths, no I/O, so it runs offline (`python -m smart_tracker.follow` self-test).
The caller (`Spike._track`) feeds each frame's box edges as angles and the
head's travel (its own where_now(): measured, or worked out by its driver), and
sends the returned deg/s to the head (`HeadDriver.drive`).

Estimate  edge Kalman filter per axis, in head-angle space (deg, head angle
          + image offset): Xu & Ellis, "Tracking Occluded Objects Using
          Partial Observation", Acta Automatica Sinica 29(3), 2003 (BMVC
          2002), section 5. State: the whole subject's centre, its rate and
          its half-width (constant size, a small random walk so the size
          follows a real change while both edges are seen). Measured: the
          box's two edges (left/right, bottom/top), not its centre. Each edge
          gets a soft visibility v in [0, 1] (Dockstader & Tekalp 2000's
          per-edge weight): an edge that stands still in head-angle space
          while the subject moves is held by an occluder (`visibility`).
          Eq. 16 with soft weights: edge = v * measured + (1 - v) * (opposite
          edge -/+ 2 x the filter's half-width); eq. 18: its noise x (v +
          LAMBDA (1 - v)). So while one edge is pinned the centre keeps the
          subject's true speed; a box that shrinks from both sides (a turn)
          keeps v ~1 and is measured as is. A frame whose centre is too far
          from the prediction (joint chi^2 gate over both axes) updates
          nothing; a missed frame just predicts. No measurement accepted for
          RESET_S and the next one gated: restart at the measurement, rate 0
          (the filter, not the head, was wrong). Error in the head's angle (a
          head that reports only at rest has it worked out) is absorbed as
          measurement noise; it is never trusted more.
Coast     `track` = `step` plus the lock's "re-finding" (hidden): on the first
          hidden frame the filter rewinds past the frames the tracker never
          confirmed (`t_back`), then predicts only, on its own state, as SORT /
          ByteTrack do with a lost track: constant velocity for `coast_full_s`,
          then the rate ramps down linearly to 0 at `coast_max_s`, where the
          caller holds still.
Control   aim where the subject's centre will be when this command shows up
          (filtered centre + rate x lookahead - head travel already on air
          but not yet in the image); dead zone in the centre, proportional
          outside it, plus the subject's rate as feed-forward (soft velocity
          dead zone: a still subject never moves the head); then damped: a
          low-pass and an acceleration limit; and PX4's course rule: the
          output reverses only when the filtered AND the raw rate agree on the
          new side, or the error is clearly past the dead zone on that side.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

GATE_CHI2 = 9.2   # 2 dof, 99 %
RESET_S = 0.4     # gated out this long in a row -> restart the filter at the measurement
RAW_SPAN_S = 0.3  # raw rate = slope of the accepted measurements over this window
REST_FORGET_S = 1.0  # an axis at rest this long forgets its last direction (reversal rule)
HIST_S = 2.0      # how far back the filter can rewind (past the lock's unverified frames before "hidden")

# -- the edge filter (EDGE-FILTER-PLAN.md) --------------------------------------------------------
# LAMBDA: Xu & Ellis eq. 18's lambda > 1. A deduced edge is a copy of the opposite (seen) edge
#   shifted by the filter's own width, so it carries almost no new information; x10 variance gives
#   it a tenth of a seen edge's weight, so the filter does not count the seen edge twice.
LAMBDA = 10.0
# TAU_H_S: the half-width's random walk is set so that, with both edges seen, the size settles on a
#   real change (subject approaching or turning) in about this long. While an edge is hidden the
#   size is held by the deduction itself (the constant-size assumption), not by this.
TAU_H_S = 1.0
# The visibility mapping (`visibility`), the one home-made piece; logged per edge per frame.
# EDGE_SPAN_S: an edge's speed = least-squares slope of its accepted angles over this window; the
#   same window as the raw rate the reversal rule uses (RAW_SPAN_S), not a new constant. (0.5 s was
#   tried first: the self-test (a) showed it reacts ~0.35 s late, the centre sags to 63 % of the
#   subject's speed meanwhile and overshoots 14 % when it catches up; 0.3 s: 80 %, +4 %.)
EDGE_SPAN_S = RAW_SPAN_S
# U_VIS: an edge that carries at least this share of the subject's own speed counts as fully seen.
#   0 = still in head-angle space (held by an occluder), 1 = moves with the subject. Half-way: a
#   turn towards the camera whose box shrinks at up to half the subject's travel speed keeps both
#   edges at v = 1 (the leading edge still carries >= half the speed).
U_VIS = 0.5
# VIS_VMIN_K: the subject's speed is evidence only when it clearly moves: the weight of the cue
#   ramps from 0 (still) to 1 at VIS_VMIN_K x the axis's soft velocity dead zone (`AxisCfg.vdead`,
#   the speed below which the follow already treats the subject as still). A still subject's edges
#   are still too, which says nothing about an occluder.
VIS_VMIN_K = 2.0
H_EDGES = np.array([[1.0, 0.0, -1.0], [1.0, 0.0, 1.0]])  # [centre, rate, half-width] -> (low edge, high edge)


def visibility(edge_rate: float, track_rate: float, v_min: float) -> float:
    """Soft visibility of one box edge (EDGE-FILTER-PLAN.md), in head-angle space (deg/s).
    share = the part of the subject's own speed (`track_rate`, the filter's) this edge carries,
    along the subject's direction: 1 moves with the subject, 0 stands still in the world (an
    occluder holds it), < 0 moves against it. v = share / U_VIS clipped to [0, 1], weighted by how
    clearly the subject moves (0 at rest .. 1 from `v_min` up): v = 1 - m (1 - clip(share / U_VIS)).
    A box that shrinks or grows from both sides (a turn, an approach) moves neither edge to rest,
    so both stay ~1; only an edge that stops while the subject keeps going goes to 0."""
    m = min(1.0, abs(track_rate) / v_min) if v_min > 0 else float(track_rate != 0.0)  # 0: no speed dead zone
    if m == 0.0:
        return 1.0
    share = edge_rate / track_rate
    return 1.0 - m * (1.0 - min(1.0, max(0.0, share / U_VIS)))


def _slope(ts: np.ndarray, ys: np.ndarray) -> float:
    tm = ts - ts.mean()
    return float(tm @ (ys - ys.mean()) / (tm @ tm))


@dataclass
class AxisCfg:
    sigma_z: float   # centre measurement noise, deg (box jitter + dead-reckoning error)
    q: float         # process noise: white acceleration spectral density, deg^2/s^3
    dead: float      # dead zone half-width, deg
    vdead: float     # soft velocity dead zone, deg/s
    kp: float        # 1/s
    tau: float       # output low-pass, s
    accel: float     # output acceleration limit, deg/s^2
    vmax: float      # output clamp, deg/s
    edge_vis: bool = True  # per-edge occluder cue on; off = both edges always seen (2026-11-23:
                           # off for tilt, where the cue cost framing in row 5 and the train needs none)


class Axis:
    def __init__(self, cfg: AxisCfg):
        self.c = cfg
        self.x: np.ndarray | None = None   # [centre deg, rate deg/s, half-width deg]
        self.P = np.zeros((3, 3))
        # per edge noise: 2 sigma_z^2, so the centre of two seen edges has sigma_z^2, as the
        # centre filter it replaces had (with both edges seen the centre and the size decouple)
        self.r0 = 2.0 * cfg.sigma_z ** 2
        # half-width random walk (deg^2/s): steady-state time constant ~TAU_H_S at 30 fps
        # against the half-width's measurement noise (r0 / 2)
        self.qh = (self.r0 / 2) * (1 / 30) / TAU_H_S ** 2
        self.raw: deque[tuple[float, float]] = deque()
        self.edges: deque[tuple[float, float, float]] = deque()  # accepted (t, low, high), EDGE_SPAN_S
        self.vis = (1.0, 1.0)              # last frame's (low, high) edge visibility
        self.lp = self.out = 0.0
        self.last_dir = 0
        self.rest_t = 0.0

    def init(self, e: tuple[float, float], t: float) -> None:
        lo, hi = e
        self.x = np.array([(lo + hi) / 2, 0.0, (hi - lo) / 2])
        self.P = np.diag([self.c.sigma_z ** 2, 10.0 ** 2, self.r0 / 2])
        self.raw.clear()
        self.raw.append((t, (lo + hi) / 2))
        self.edges.clear()
        self.edges.append((t, lo, hi))
        self.vis = (1.0, 1.0)

    def predict(self, dt: float) -> None:
        F = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        q = self.c.q
        Q = np.zeros((3, 3))
        Q[:2, :2] = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        Q[2, 2] = self.qh * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def soft(self, e: tuple[float, float], t: float) -> tuple[np.ndarray, np.ndarray]:
        """Xu & Ellis eq. 16/18 with soft per-edge visibility: measured edges (low, high) ->
        (z, R) for `correct`; sets `vis`. Call after `predict` (compares with the prior rate)."""
        lo, hi = e
        hist = [p for p in self.edges if t - p[0] <= EDGE_SPAN_S] + [(t, lo, hi)]
        a = np.array(hist)
        if self.c.edge_vis and len(a) >= 3 and a[-1, 0] - a[0, 0] >= 0.2:
            w, vm = float(self.x[1]), VIS_VMIN_K * self.c.vdead
            self.vis = (visibility(_slope(a[:, 0], a[:, 1]), w, vm), visibility(_slope(a[:, 0], a[:, 2]), w, vm))
        else:  # too little history (start, just re-found): no evidence of an occluder
            self.vis = (1.0, 1.0)
        vl, vh = self.vis
        h2 = 2.0 * float(self.x[2])
        z = np.array([vl * lo + (1 - vl) * (hi - h2), vh * hi + (1 - vh) * (lo + h2)])
        R = np.diag([self.r0 * (vl + LAMBDA * (1 - vl)), self.r0 * (vh + LAMBDA * (1 - vh))])
        return z, R

    def nis(self, z: np.ndarray) -> float:
        """Normalised innovation squared of the measured centre (the mean of the edges from `soft`),
        with the seen-edge noise (sigma_z^2 on the centre, as the centre filter had): the LAMBDA
        inflation is about weighting, so a box jump that makes its own edges look still is
        still gated as before."""
        return ((z[0] + z[1]) / 2 - self.x[0]) ** 2 / (self.P[0, 0] + self.r0 / 2)

    def correct(self, z: np.ndarray, R: np.ndarray, e: tuple[float, float], t: float) -> None:
        H = H_EDGES
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = self.P - K @ H @ self.P
        self.raw.append((t, (z[0] + z[1]) / 2))
        while len(self.raw) > 2 and t - self.raw[0][0] > RAW_SPAN_S:
            self.raw.popleft()
        self.edges.append((t, *e))
        while self.edges and t - self.edges[0][0] > EDGE_SPAN_S:
            self.edges.popleft()

    def raw_rate(self) -> float:
        (t0, z0), (t1, z1) = self.raw[0], self.raw[-1]
        return (z1 - z0) / (t1 - t0) if t1 - t0 > 0.1 else 0.0

    def control(self, err: float, dt: float, t: float) -> float:
        """err = predicted error (deg) when this command lands; -> deg/s."""
        c, w = self.c, float(self.x[1])
        ff = math.copysign(max(0.0, abs(w) - c.vdead), w)
        p = c.kp * math.copysign(max(0.0, abs(err) - c.dead), err)
        want = max(-c.vmax, min(c.vmax, ff + p))
        self.lp += (want - self.lp) * min(1.0, dt / c.tau)
        out = self.out + max(-c.accel * dt, min(c.accel * dt, self.lp - self.out))
        if self.last_dir and out * self.last_dir < 0:  # would reverse
            s = -self.last_dir
            r = self.raw_rate()
            agree = w * s > c.vdead and r * s > c.vdead
            if not (agree or err * s > 2 * c.dead):
                out = 0.0
        if out:
            self.last_dir, self.rest_t = (1 if out > 0 else -1), t
        elif t - self.rest_t > REST_FORGET_S:
            self.last_dir = 0
        self.out = out
        return out

    def halt(self) -> None:
        self.lp = self.out = 0.0

    def rescale(self, sigma_z: float, vdead: float, dead: float) -> None:
        """New pixel scale (the zoom moved): the settings that are really pixels (centre noise,
        velocity dead zone) and the framing dead zone (a fraction of the picture) in deg at the
        new focal length (SMART-TRACKER-PLAN.md section 6). q, accel, vmax stay in deg."""
        c = self.c
        if (c.sigma_z, c.vdead, c.dead) == (sigma_z, vdead, dead):
            return
        c.sigma_z, c.vdead, c.dead = sigma_z, vdead, dead
        self.r0 = 2.0 * sigma_z ** 2
        self.qh = (self.r0 / 2) * (1 / 30) / TAU_H_S ** 2


Edges = tuple[tuple[float, float], tuple[float, float]]  # ((pan low, pan high), (tilt low, tilt high)), deg


class Follow:
    """Both axes. Angles in deg: pan + = camera right, tilt + = up. A measurement is the box's
    edges per axis, low then high: (left, right) for pan, (bottom, top) for tilt."""

    def __init__(self, pan: AxisCfg, tilt: AxisCfg, lat_s: float, coast_full_s: float = 2.0,
                 coast_max_s: float = 3.0):
        self.ax = (Axis(pan), Axis(tilt))
        self.lat = lat_s
        self.coast_full_s, self.coast_max_s = coast_full_s, max(coast_full_s, coast_max_s)
        self.coast_t0: float | None = None  # coast start (filter time it rewound to)
        self.coast_v0 = (0.0, 0.0)          # the filter's rates it coasts from
        self.hist: deque[tuple[float, tuple]] = deque()  # (t, per-axis (x, P)) after each step, HIST_S
        self.t: float | None = None        # filter time (frame time of the last step)
        self.t_ok = 0.0                     # last accepted measurement
        self.gated = 0                      # measurements gated out (total)

    def reset(self) -> None:
        for a in self.ax:
            a.x = None
            a.halt()
        self.t = None
        self.coast_t0 = None
        self.hist.clear()

    @property
    def coasting(self) -> bool:
        return self.coast_t0 is not None

    def rates(self) -> tuple[float, float]:
        return tuple(float(a.x[1]) if a.x is not None else 0.0 for a in self.ax)

    def track(self, t: float, z: Edges | None, hidden: bool, t_back: float | None = None) -> str:
        """One frame of the follow. z as `step`; hidden = the lock is
        re-finding; t_back = where to rewind to on the first hidden frame (the
        tracker's unverified frames). -> step's result, or 'coast'
        (predicting), or 'hold' (coast over: the caller stops the head and
        resets)."""
        if hidden:
            if self.coast_t0 is None:
                if self.ax[0].x is None:
                    return "hold"
                if t_back is not None:
                    self.rewind(t_back)
                self.coast_t0 = self.t
                self.coast_v0 = self.rates()
            if t - self.coast_t0 > self.coast_max_s or self.ax[0].x is None:
                return "hold"
            self.step(t, None)
            k = min(1.0, max(0.0, (self.coast_max_s - (t - self.coast_t0)) /
                              max(1e-6, self.coast_max_s - self.coast_full_s)))
            for a, v0 in zip(self.ax, self.coast_v0):
                a.x[1] = v0 * k
            return "coast"
        self.coast_t0 = None
        return self.step(t, z)

    def _keep(self, t: float) -> None:
        self.hist.append((t, tuple((a.x.copy(), a.P.copy()) for a in self.ax)))
        while self.hist and self.hist[0][0] < t - HIST_S:
            self.hist.popleft()

    def rewind(self, t_back: float) -> bool:
        """Restore the estimate as it was at frame time t_back (the latest
        step at or before it); the next step predicts from there. False if
        there is no such step (nothing changed)."""
        old = [(t, s) for t, s in self.hist if t <= t_back]
        if not old:
            return False
        t, st = old[-1]
        for a, (x, P) in zip(self.ax, st):
            a.x, a.P = x.copy(), P.copy()
        self.t = t
        while self.hist and self.hist[-1][0] > t:
            self.hist.pop()
        return True

    def step(self, t: float, z: Edges | None) -> str:
        """Advance the filter to frame time t; z = the subject's box edges in deg per axis,
        ((left, right), (bottom, top)), or None (missed frame). -> 'init' / 'ok' / 'gated' / 'miss'."""
        r = self._step(t, z)
        if self.ax[0].x is not None:
            self._keep(t)
        return r

    def _step(self, t: float, z: Edges | None) -> str:
        if self.ax[0].x is None:
            if z is None:
                return "miss"
            for a, e in zip(self.ax, z):
                a.init(e, t)
            self.t = self.t_ok = t
            return "init"
        # a miss predicts the whole gap (it may follow a rewind: cutting it short dropped travel)
        dt = max(0.0, t - self.t) if z is None else max(0.0, min(0.2, t - self.t))
        self.t = t
        for a in self.ax:
            a.predict(dt)
        if z is None:
            return "miss"
        meas = [a.soft(e, t) for a, e in zip(self.ax, z)]
        if sum(a.nis(m[0]) for a, m in zip(self.ax, meas)) > GATE_CHI2:
            self.gated += 1
            if t - self.t_ok > RESET_S:
                for a, e in zip(self.ax, z):
                    a.init(e, t)
                self.t_ok = t
                return "init"
            return "gated"
        for a, m, e in zip(self.ax, meas, z):
            a.correct(*m, e, t)
        self.t_ok = t
        return "ok"

    def control(self, cam_vis: tuple[float, float], pending: tuple[float, float], ahead_s: float,
                dt: float, now: float) -> tuple[tuple[float, float], tuple[float, float]]:
        """cam_vis = head angle the image shows; pending = head travel on air
        but not yet in the image; ahead_s = frame age + latency.
        -> ((pan, tilt) deg/s, (pan, tilt) predicted error deg)."""
        out, errs = [], []
        for a, cv, pend in zip(self.ax, cam_vis, pending):
            e = float(a.x[0]) - cv + float(a.x[1]) * ahead_s - pend
            errs.append(e)
            out.append(a.control(e, dt, now))
        return (out[0], out[1]), (errs[0], errs[1])

    def halt(self) -> None:
        for a in self.ax:
            a.halt()


# KP_PAN: how hard pan corrects an error (1/s). Pan works from where the head is, so what the head has been told and
#   not yet done is not in the error. With a head that takes about 1 s to build up its speed, 2.0 was exactly the
#   gain at which that loop swings for ever (recorded 2026-12-29: loop gain 1.00 at -180 deg, a 5.2 s swing round a
#   person sitting still). Half of it is a gain margin of 2, the usual rule; the subject's own speed still goes in
#   whole (feed-forward).
# KP_TILT: the same for tilt, which answers about 0.1-0.2 s later than pan and slows down as slowly as it speeds up. At
#   2.0 its dead zone stopped a small swing, but not one that began with a large error: recorded 2026-12-29 (looking up
#   at 1.8x after a re-find), a 7 s swing of about 20 deg round a person whose head moved 0.5 deg, the command ramping at
#   the acceleration limit for 60 % of the time (that limit makes the swing slower, it does not cause it). At 1.0 it
#   settles, but not with the picture delay told 0.2 s short and the camera rolled 15 deg; at 0.8 it does.
KP_PAN, KP_TILT = 1.0, 0.8

# The tuning below was made in deg for a picture of 63.6 x 36.4 deg on 640 x 360 px (the web phone
# source and the simulator, at their linear ~10.06 px/deg). In pixels (SMART-TRACKER-PLAN.md
# section 6: pixel noise becomes pixels / f, framing dead zones stay a fraction of the picture):
REF_PPD = (640 / 63.6, 360 / 36.4)        # px per deg the tuning was made at (pan, tilt)
SIGMA_Z_PX = (1.0 * REF_PPD[0], 0.6 * REF_PPD[1])   # centre measurement noise, px
VDEAD_PX = (0.8 * REF_PPD[0], 0.3 * REF_PPD[1])     # soft velocity dead zone, px/s
DEAD_FRAC = (0.03, 0.05)                            # framing dead zone, fraction of a 640 x 360 picture (the default)
REF_SIZE = (640, 360)                               # (scaled with the long side: the same in either orientation)
DEAD_FRAC_MAX = 0.25                                # the most a setting may ask for (a quarter of the picture)
dead_frac = list(DEAD_FRAC)  # the one in force (pan, tilt): settings.json followDeadZonePan / followDeadZoneTilt
VDEAD_FRAC = (0.8 / 63.6, 0.3 / 36.4)  # VDEAD_PX as a fraction of the 640 x 360 picture per second (the default)
vdead_frac = list(VDEAD_FRAC)  # the one in force: settings.json followSpeedDeadZonePan / followSpeedDeadZoneTilt


def set_dead_frac(pan: float, tilt: float) -> tuple[float, float]:
    """The framing dead zone from now on, as fractions of the picture (kept to 0..DEAD_FRAC_MAX); -> the two in
    force. The follows take it at their next `rescale` (the controller: every frame)."""
    dead_frac[:] = [min(DEAD_FRAC_MAX, max(0.0, float(v))) for v in (pan, tilt)]
    return dead_frac[0], dead_frac[1]


def set_vdead_frac(pan: float, tilt: float) -> tuple[float, float]:
    """The soft velocity dead zone from now on, as fractions of the picture per second (kept to 0..DEAD_FRAC_MAX);
    -> the two in force. Taken like the framing dead zone (`set_dead_frac`): at the next `rescale`."""
    vdead_frac[:] = [min(DEAD_FRAC_MAX, max(0.0, float(v))) for v in (pan, tilt)]
    return vdead_frac[0], vdead_frac[1]


def _vdead_px(i: int) -> float:
    # the default gives VDEAD_PX itself, bit for bit (the tuning's own numbers)
    return VDEAD_PX[i] if vdead_frac[i] == VDEAD_FRAC[i] else vdead_frac[i] * REF_SIZE[i]


def scaled(ppd: tuple[float, float], size: tuple[int, int]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """(sigma_z, vdead, dead) per axis in deg for a picture of `size` px at `ppd` px per deg at
    the centre (= f * pi / 180). At the tuning's own scale (REF_PPD, 640 x 360) this gives exactly
    the deg values of `axis_cfgs`."""
    k = max(size) / REF_SIZE[0]  # the dead zone keeps its size in the scene when the picture is tall (an upright phone)
    return tuple((SIGMA_Z_PX[i] / ppd[i], _vdead_px(i) / ppd[i], dead_frac[i] * REF_SIZE[i] * k / ppd[i])
                 for i in range(2))  # type: ignore[return-value]


def axis_cfgs_f(ppd: tuple[float, float], size: tuple[int, int], max_pan: float,
                max_tilt: float) -> tuple[AxisCfg, AxisCfg]:
    """`axis_cfgs` for a measured focal length (ppd = px per deg at the centre)."""
    (sp, vp, dp), (st, vt, dt) = scaled(ppd, size)
    return (AxisCfg(sigma_z=sp, q=60.0, dead=dp, vdead=vp, kp=KP_PAN, tau=0.15, accel=40.0, vmax=max_pan),
            AxisCfg(sigma_z=st, q=10.0, dead=dt, vdead=vt, kp=KP_TILT, tau=0.15, accel=8.0, vmax=max_tilt,
                    edge_vis=False))


def axis_cfgs(hfov: float, vfov: float, max_pan: float, max_tilt: float) -> tuple[AxisCfg, AxisCfg]:
    """The tuning (one laddered-sim A/B, oval + wander, and the self-test sine, 2026-11-22): dead zone
    3 % of the frame wide / 5 % high, settle ~1 s (KP_PAN, KP_TILT), output damping
    0.15 s, acceleration 40 deg/s^2 pan, 8 tilt (it tops out at 3.9 deg/s)."""
    return (AxisCfg(sigma_z=1.0, q=60.0, dead=0.03 * hfov, vdead=0.8, kp=KP_PAN, tau=0.15, accel=40.0, vmax=max_pan),
            AxisCfg(sigma_z=0.6, q=10.0, dead=0.05 * vfov, vdead=0.3, kp=KP_TILT, tau=0.15, accel=8.0, vmax=max_tilt,
                    edge_vis=False))


def _box(c: float, hw: float, tilt: float = 0.0, thw: float = 1.0) -> Edges:
    return ((c - hw, c + hw), (tilt - thw, tilt + thw))


def _edge_tests() -> None:
    """EDGE-FILTER-PLAN.md step 1: (a) an occluder holds one edge at constant speed, (b) a
    symmetric shrink (turn towards the camera), (c) fully visible constant motion. A subject at
    6 deg/s, 5 deg wide (the train at the bench), 30 fps; each case runs noise-free (the method)
    and with box noise (0.3 deg common to both edges, dead reckoning, + 0.15 deg per edge)."""
    V, HW, dt = -6.0, 2.5, 1 / 30
    c0 = 30.0

    def run(edges_at, secs, noisy):
        rng = np.random.default_rng(2)
        f = Follow(*axis_cfgs(63.6, 36.4, 24.2, 3.9), lat_s=0.3)
        rec = []
        for i in range(int(secs / dt)):
            t = i * dt
            lo, hi = edges_at(t)
            cm, n1, n2 = rng.normal(0, [0.3, 0.15, 0.15]) * noisy
            f.step(t, ((lo + cm + n1, hi + cm + n2), (-1.0, 1.0)))
            a = f.ax[0]
            rec.append((t, float(a.x[0]) - (c0 + V * t), float(a.x[1]), float(a.x[2]), *a.vis))
        return np.array(rec)  # t, centre error, rate, half-width, v low, v high

    # (a) moving left; from t_in the occluder's edge holds the low (leading) edge, the visible part
    # shrinks for 2 HW / |V| = 0.83 s; the lock says "hidden" when 20 % is left (as the sim tunnel)
    t_in = 3.0
    occ = c0 + V * t_in - HW
    for noisy in (0, 1):
        r = run(lambda t: (max(c0 + V * t - HW, occ), c0 + V * t + HW), t_in + 0.8 * 2 * HW / abs(V), noisy)
        end, held = r[:, 0] > r[-1, 0] - 0.3, r[:, 0] > t_in
        print(f"(a) one edge held by an occluder{' (noisy)' if noisy else ''}: centre rate over the last 0.3 s "
              f"{r[end, 2].mean():+.2f} deg/s (true {V:+.1f}; the visible part's centre {V / 2:+.1f}), lowest "
              f"{r[held, 2].max():+.2f}; centre err at the hide {r[-1, 1]:+.2f} deg, half-width {r[-1, 3]:.2f} "
              f"(true {HW}), v low over the last 0.3 s {np.median(r[end, 4]):.2f}, v high {np.median(r[held, 5]):.2f}")
        assert abs(r[end, 2].mean() / V - 1) < 0.05, r[end, 2].mean()
        assert abs(r[-1, 1]) < 0.3
        assert np.median(r[end, 4]) < 0.2 and (r[held, 5].min() > 0.99 if not noisy else np.median(r[held, 5]) > 0.99)

    # (b) the same subject turns towards the camera while it moves: the box shrinks from both sides
    # from 5 to 2 deg wide over 1 s (each edge 1.5 deg/s towards the centre); no occluder
    for noisy in (0, 1):
        r = run(lambda t: (c0 + V * t - (HW - 1.5 * min(1.0, max(0.0, t - t_in))),
                           c0 + V * t + (HW - 1.5 * min(1.0, max(0.0, t - t_in)))), t_in + 1.2, noisy)
        w = r[:, 0] > t_in
        v = np.minimum(r[w, 4], r[w, 5])
        print(f"(b) symmetric shrink (turn){' (noisy)' if noisy else ''}: v min {v.min():.2f}, below 0.9 on "
              f"{np.mean(v < 0.9):.0%} of frames; centre rate {np.median(r[w, 2]):+.2f} deg/s (true {V:+.1f}), "
              f"centre bias med {np.median(r[w, 1]):+.2f} deg, half-width {r[-1, 3]:.2f} (true 1.0)")
        assert abs(np.median(r[w, 2]) / V - 1) < 0.05 and abs(np.median(r[w, 1])) < 0.2
        assert v.min() > 0.99 if not noisy else np.median(v) > 0.99

    # (c) fully visible constant motion: both edges seen, the filter acts as the centre filter it replaced
    for noisy in (0, 1):
        r = run(lambda t: (c0 + V * t - HW, c0 + V * t + HW), 4.0, noisy)
        w = r[:, 0] > 1.0
        v = np.minimum(r[w, 4], r[w, 5])
        print(f"(c) fully visible{' (noisy)' if noisy else ''}: v min {v.min():.2f}, below 0.9 on {np.mean(v < 0.9):.0%} "
              f"of frames; rate {np.median(r[w, 2]):+.2f} deg/s (true {V:+.1f}), centre err med "
              f"{np.median(np.abs(r[w, 1])):.2f} deg")
        assert abs(np.median(r[w, 2]) / V - 1) < 0.03
        assert v.min() > 0.99 if not noisy else np.median(v) > 0.99


def _still_test() -> None:
    """A slow head and a subject that stands still: the head must come to rest on it, not swing round it. Pan: 6 deg off
    centre, no dead zone, box noise 0.24 deg. Tilt: 15 deg off (what a re-find leaves), zoomed in 1.8x, its own dead
    zone. The head: speeds go out every 0.18 s, start 0.05 s later (tilt 0.25 s) and build up over 1 s; a reading every
    0.3 s, 0.05 s old; the picture shows a reading 0.5 s after it came. As in the controller, the follow gets the head's
    angle from the readings only. Told the right picture delay, then one 0.2 s short."""
    dt, sub, seen = 1 / 25, 5, 0.5
    for axis, told in ((0, seen), (0, 0.3), (1, seen), (1, 0.3)):
        rng = np.random.default_rng(3)
        z = (1.0, 1.8)[axis]
        cfgs = axis_cfgs(63.6 / z, 36.4 / z, 32.0, 32.0)
        cfgs[0].dead = 0.0
        subj, noise, start = ((6.0, 0.24, 0.05), (15.0, 0.18, 0.25))[axis]
        f = Follow(*cfgs, lat_s=told)
        ang, v, want, t_send = 0.0, 0.0, 0.0, 0.0
        sent, true, reads = [(-9.0, 0.0)], [(-9.0, 0.0), (0.0, 0.0)], [(-9.0, 0.0), (0.0, 0.0)]

        def at(h, t):
            return float(np.interp(t, [a for a, _ in h[-200:]], [b for _, b in h[-200:]]))

        def on(x, rest=0.0):  # a value for the axis under test, the other one at rest
            return (rest, x) if axis else (x, rest)
        for i in range(int(50 / dt)):
            for k in range(sub):
                t = i * dt + (k + 1) * dt / sub
                if t >= t_send:
                    sent.append((t, want))
                    t_send = t + 0.18
                u = next(r for ts, r in reversed(sent) if ts <= t - start)
                v += (u - v) * dt / sub / 1.0
                ang += v * dt / sub
                true.append((t, ang))
                if t - reads[-1][0] >= 0.3:
                    reads.append((t, at(true, t - 0.05)))
            off = subj - at(true, t - seen - 0.05) + rng.normal(0, noise)
            cam = at(reads, t - told)
            f.step(t, on((cam + off - 6.0, cam + off + 6.0), (-6.0, 6.0)))
            want = f.control(on(cam), on(reads[-1][1] - cam), told, dt, t)[0][axis]
        late = np.array([a for ts, a in true if ts > 25.0])
        print(f"still subject ({('pan', 'tilt')[axis]}), a head that takes 1 s to its speed, picture delay {seen} s told "
              f"{told}: the head moves {np.ptp(late):.1f} deg in all over the last 25 s, {late.mean() - subj:+.1f} deg "
              f"off the subject")
        assert np.ptp(late) < 1.5 and abs(late.mean() - subj) < 1.0 + cfgs[axis].dead, (axis, told, np.ptp(late),
                                                                                      late.mean())


def _selftest() -> None:
    """Simulated pan axis: a subject on a sine (train-like back and forth) plus
    box jitter and 3 % one-frame box jumps, a head with 0.3 s latency.
    Prints framing error and output reversals; the old raw-velocity loop is
    the thing this replaces, so the bar is 'no reversal per jump'."""
    rng = np.random.default_rng(1)
    f = Follow(*axis_cfgs(63.6, 36.4, 24.2, 3.9), lat_s=0.3)
    dt, lat = 1 / 30, 0.3
    head, sched, errs, outs = 0.0, deque([(0.0, 0.0)]), [], []
    for i in range(int(60 / dt)):
        t = i * dt
        subj = 20 * math.sin(2 * math.pi * t / 10)
        while len(sched) > 1 and sched[1][0] <= t:
            sched.popleft()
        head += sched[0][1] * dt
        meas = subj - head + rng.normal(0, 0.6)
        if rng.random() < 0.03:
            meas += rng.choice([-1, 1]) * 8  # a box jump
        f.step(t, _box(head + meas, 2.5))  # a 5 deg wide box, jitter and jumps on the whole box
        pend = sum(r * dt for ts, r in sched if ts > t)  # commanded, not yet visible
        (rate, _), _ = f.control((head, 0.0), (pend, 0.0), lat, dt, t)
        sched.append((t + lat, rate))
        errs.append(abs(subj - head))
        outs.append(rate)
    o = np.sign([x for x in outs if x])
    rev = int(np.sum(o[1:] != o[:-1]))
    e = np.array(errs[150:])
    print(f"sine +-20 deg / 10 s, 60 s: framing err med {np.median(e):.1f} deg, p90 {np.percentile(e, 90):.1f} deg, "
          f"output reversals {rev} (subject reversed {int(60 / 5)}x), gated {f.gated}")
    assert rev <= 14, rev
    assert np.percentile(e, 90) < 7.0, np.percentile(e, 90)  # 5.2 at KP_PAN 2, 6.4 at 1: what the calm costs here
    # coast profile: constant rate for coast_full_s, then a linear ramp to 0 at coast_max_s, then hold
    f = Follow(*axis_cfgs(63.6, 36.4, 24.2, 3.9), lat_s=0.3, coast_full_s=2.0, coast_max_s=3.0)
    for i in range(31):
        f.track(i / 30, _box(10.0 * i / 30, 2.5), False)  # 10 deg/s for 1 s
    r0 = float(f.ax[0].x[1])
    got = {}
    for i in range(31, 31 + 100):
        got[i] = (f.track(i / 30, None, True), float(f.ax[0].x[1]) if f.ax[0].x is not None else None)
    print(f"coast: rate {r0:.1f} -> {got[31 + 59][1]:.1f} at 2 s, {got[31 + 74][1]:.1f} at 2.5 s, then {got[31 + 95][0]}")
    assert got[31 + 59][0] == "coast" and abs(got[31 + 59][1] / r0 - 1) < 0.02
    assert abs(got[31 + 74][1] / r0 - 0.5) < 0.05 and got[31 + 95][0] == "hold"
    # rewind: 0.2 s of a box stalled at 10 deg, then hidden; rewound, the coast keeps the 10 deg/s
    f = Follow(*axis_cfgs(63.6, 36.4, 24.2, 3.9), lat_s=0.3)
    for i in range(31):
        f.step(i / 30, _box(10.0 * i / 30, 2.5))
    for i in range(31, 37):
        f.step(i / 30, _box(10.0, 2.5))
    stalled = float(f.ax[0].x[1])
    assert f.rewind(30 / 30 + 1e-6) and f.step(37 / 30, None) == "miss"
    print(f"rewind over a 0.2 s stall: rate {stalled:.1f} -> {f.ax[0].x[1]:.1f} deg/s")
    assert f.ax[0].x[1] > 8.0 > stalled
    # a miss after a long rewind predicts the whole gap (10 deg/s from 1.0 s, rewound, next frame at 2.5 s)
    f = Follow(*axis_cfgs(63.6, 36.4, 24.2, 3.9), lat_s=0.3)
    for i in range(61):
        f.step(i / 30, _box(10.0 * i / 30, 2.5))
    assert f.rewind(1.0 + 1e-6) and f.step(2.5, None) == "miss"
    print(f"miss 1.5 s after a rewind: angle {f.ax[0].x[0]:.1f} deg (subject 25.0)")
    assert abs(f.ax[0].x[0] - 25.0) < 1.0, f.ax[0].x
    # no speed dead zone (vdead 0): a still subject does not divide by it, a held edge still counts as hidden
    assert visibility(0.0, 0.0, 0.0) == 1.0 and visibility(0.0, 5.0, 0.0) == 0.0 and visibility(5.0, 5.0, 0.0) == 1.0
    _edge_tests()
    _still_test()


if __name__ == "__main__":
    _selftest()
