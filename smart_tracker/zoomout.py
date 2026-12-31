"""Zoom out when unsure (EXPERIMENT, analysis/follow-analysis-20261206-occlusion-tricks/ideas/IDEA-zoomout.md): while
locked, the zoom opens when the follow is unsure where the subject is. It only opens: the way back in is sticky zoom's
(smart_tracker/stickyzoom.py StickyZoom.begin_return): once the lock is steady, one move back to the subject's size in the
picture before the zoom opened (with sticky zoom on, to sticky zoom's own reference).

Published basis: Tordoff & Murray, "Resolution vs. tracking error: zoom as a gain controller" (CVPR 2003) and "A method
of reactive zoom control from uncertainty in tracking" (CVIU 2007): bound the probability that the tracking error
exceeds the image half-width, using the filter's own predicted covariance, over two timescales (out fast, in slowly).

The rule, per axis i (pan, tilt), every picture of a lock:
- sigma_i: the follow's predicted position uncertainty when a command sent now shows in the picture, the filter's own
  covariance carried forward over tau = now + D_i - (the filter's time), D_i the follow's command -> picture delay,
  by the follow's own constant-velocity model (smart_tracker/follow.py Axis.predict): P00 + 2 tau P01 + tau^2 P11 +
  q tau^3 / 3, plus the box noise sigma_z^2 (the innovation, as Axis.nis uses it). Nothing new is estimated.
- While the lock re-finds, the coasting filter predicts only, so sigma grows by itself from the state the follow
  rewound to (the last confirmed keyframe). After the coast runs out (the follow holds and forgets its state) the
  same model goes on from the last coasting state: the uncertainty keeps growing with the time since the subject was
  last confirmed, so the picture keeps opening until the lock re-finds, gives up, or the zoom is at its widest.
- The zoom allowed: the largest zoom z at which k_i sigma_i fits inside the half-picture A_i(z) (tan A_i(z) =
  tan A_i(x) x / z: the focal length follows the zoom, smart_tracker/optics.py). k_i = min(K_P, k_op_i):
    K_P: the Gaussian quantile for P_OUT, the stated probability of the subject's centre leaving the picture (per
         axis, two-sided);
    k_op_i = A_i(operator's zoom) / sigma_bar_i: the margin, in standard deviations, that the operator's own framing
         leaves while the lock is steady (sigma_bar: the slow average of sigma over steady pictures at the operator's
         zoom). An operator who frames tighter than P_OUT allows has chosen a higher risk; that choice is kept, so a
         steady lock never zooms out (the follow's q is in degrees and does not shrink with distance: at 40x its
         steady sigma over the delay is most of the half-picture, so the bare P_OUT rule would zoom out on every
         clean lap).
  Only the subject's centre is kept in: how much of the subject fills the picture is the operator's framing (a near
  rider framed taller than the picture would otherwise make a steady lock zoom out).
- Never past the operator's zoom: the zoom when the lock was taken, or after the operator last zoomed (stick, keys,
  wheel), or after sticky zoom's last move (ours_moved); the stick always wins, and its zoom at release is the
  operator's zoom from then on.
- Never so wide that the subject would be smaller than MIN_SUBJECT_FRAC of the picture height (the smallest subject
  the lock is known to hold): its size from the follow's own half-widths, as last seen steady.
- Out, fast: a new move only on a picture whose box the follow did not accept (gated, missed, re-finding): while it
  accepts every box its uncertainty is at its floor and nothing moves. Then one continuous move at the fast rate,
  re-checked against the reported zoom every picture (closed loop on status(), no speeds assumed), until the zoom is a
  whole move (R_MIN) below the zoom allowed (coarse, on the wide side), stopped early by the lens's measured run-on so
  it does not pass the size floor.
- The run-on (status -> stop -> lens) is measured after every stop of ours (how far the reported zoom went on, over
  the speed it moved at) and kept for the camera; no move the other way within SETTLE_S of a stop.
- Holds: the stick, a zoom fault, the ends of the zoom range, tracking stopped, the lock lost (the zoom stays where
  it is), and while the baseline is not yet known (the first SLOW_S of steady pictures of a lock).

The controller (smart_tracker/controller.py, Spike._zoom_step) feeds it one picture at a time and sends what it returns
through the zoom thread.
"""
from __future__ import annotations

import math
from collections import deque
from statistics import NormalDist

P_OUT = 0.01        # the stated probability per axis that the subject's centre leaves the picture (two-sided)
K_P = NormalDist().inv_cdf(1.0 - P_OUT / 2)  # 2.576
# the shortest reliable zoom move: the FZ2500's measured floor (x1.12, STICKY-ZOOM-RESEARCH.md section 5, the value its
# plugin declares on feat/smart-tracker-sticky-zoom); a smaller change is not worth a whole move on a two-speed motor
R_MIN = 1.12
SLOW_S = 1.0        # the slow timescale: the baseline's averaging time
OUT_RATE = -1.0     # whole moves out at the fast rate (a two-speed motor's fast speed as its relay maps the stick)
POLL_S = 0.1        # the zoom thread's status interval (smart_tracker/zoom.py POLL_S): how old the reported zoom may be
# after our stop the reported zoom may still move this long (the stop, the lens, then a fresh status): on the bench's mock
# camera an out move went on for 0.15-0.3 s after its stop (zoomout-v1 recordings); no move the other way meanwhile
SETTLE_S = 0.5
# the smallest subject the lock is known to hold, as a share of the picture height: 31 px of 360, a lock at 9.4x in
# rec-20261206-051948 (OCCLUSION-TRICKS-2.md); the zoom never opens so far that the subject's box (its longer side, as
# last seen steady) would be smaller (v1 opened to 1x and the subject became 3 px tall: the lock could not see it)
MIN_SUBJECT_FRAC = 31 / 360
OP_TOL = 0.01       # a reported change larger than this (1 %) that is not ours is the operator's zoom (any source)


def sigma_ahead(P, q: float, r: float, tau: float) -> float:
    """sqrt of the position variance tau s ahead under the follow's constant-velocity model, plus the box noise r."""
    tau = max(0.0, tau)
    return math.sqrt(max(0.0, P[0][0] + 2 * tau * P[0][1] + tau * tau * P[1][1] + q * tau ** 3 / 3 + r))


class ZoomOut:
    """One lock's zoom-out state. step() -> the rate to send, 0.0 = stop, None = leave the zoom alone."""

    # status -> stop -> lens, s: measured after every stop of ours (how far the reported zoom ran on, over the speed
    # it moved at), kept across locks for the camera in use (one process, one camera); starts at two status intervals
    lag = 2 * POLL_S

    def __init__(self):
        self.op: float | None = None          # the operator's zoom (the ceiling)
        self.sig_bar: list[float] | None = None  # sigma's slow average over steady pictures at the operator's zoom
        self.bar_s = 0.0                      # how long the baseline has been averaged (s)
        self.state = "waiting"
        self.rate = 0.0                       # what we last asked for
        self.move: int = 0                    # -1 out, 0 none
        self.allowed: float | None = None     # the zoom allowed now (recorded)
        self.snap = None                      # (t, [(P, q, r)] per axis): the last filter state, for after a hold
        self.t_last: float | None = None
        self.moves = {"out": 0}
        self.hist: deque[tuple[float, float]] = deque(maxlen=12)  # (t, ln x) while moving: the measured speed
        self.t_stop = -math.inf               # when our last move stopped
        self.move_t0 = -math.inf              # when our current move started
        self.x_rest: float | None = None      # the zoom we left it at (a change from it that is not ours: the operator)
        self.x_prev: float | None = None
        self.size1: float | None = None       # the subject's box (longer side) at 1x, px, as last seen steady
        self.stop_at: tuple | None = None     # (t, expected end ln x, speed) at a stop of ours, to measure the lag

    # -- the uncertainty ---------------------------------------------------------------------------------------------
    def sigmas(self, fol, now: float, delays) -> list[float] | None:
        """sigma per axis from the follow's filter (or its last state, after a hold)."""
        if fol.ax[0].x is not None and fol.t is not None:
            self.snap = (fol.t, [(a.P.copy(), a.c.q, a.r0 / 2) for a in fol.ax])
        if self.snap is None:
            return None
        t0, st = self.snap
        return [sigma_ahead(P, q, r, now + d - t0) for (P, q, r), d in zip(st, delays)]

    def fit(self, sig: list[float], tan_half: tuple[float, float], x: float) -> float:
        """The largest zoom at which k sigma fits in the half-picture on both axes (tan_half: at the zoom x now)."""
        z = math.inf
        for i, s in enumerate(sig):
            k = K_P
            if self.sig_bar is not None and self.op is not None:
                a_op = math.atan(tan_half[i] * x / self.op)
                k = min(K_P, math.degrees(a_op) / max(1e-9, self.sig_bar[i]))
            need = math.radians(k * s)
            z = min(z, x * tan_half[i] / math.tan(need) if need < math.pi / 2 - 1e-6 else 0.0)
        return z

    # -- one picture -------------------------------------------------------------------------------------------------
    def _out(self, rate: float, state: str) -> float | None:
        was = self.rate
        self.rate, self.state = rate, state
        if rate == 0.0:
            self.move = 0
            if was != 0.0:
                self.t_stop = self.t_last if self.t_last is not None else 0.0
            return 0.0 if was != 0.0 else None
        return rate

    def hold(self, why: str) -> float | None:
        """Something else decides (fault, tracking stopped, lost): stop if we were moving."""
        return self._out(0.0, f"held: {why}")

    def hand(self) -> None:
        """The operator zooms (stick, keys, wheel): our move is over (the stick's rate replaced ours); the zoom at
        release becomes the operator's zoom (take_op)."""
        self.move, self.rate, self.state = 0, 0.0, "held: stick"

    def ours_moved(self, x: float, framing: bool) -> None:
        """Sticky zoom (its hold or its return) moved the zoom: not the operator. framing: its zoom is the framing from
        now on (a sticky zoom move, the end of a return), so it is the operator's zoom; during a return the operator's
        zoom stays the one before the zoom opened."""
        self.x_rest = self.x_prev = x
        if framing:
            self.op = x

    def take_op(self, x: float) -> None:
        self.op = self.x_rest = x
        self.t_stop = -math.inf

    def _operator(self, now: float, x: float) -> bool:
        """The zoom moved and it was not us (a zoom we did not see commanded: another program, a camera's own ring):
        the operator's zoom is that one from now on. Also when it moves against our move (the operator took over)."""
        prev, self.x_prev = self.x_prev, x
        if self.move != 0 or now - self.t_stop < SETTLE_S:
            if (self.move != 0 and prev is not None and (x / prev - 1.0) * self.move < -OP_TOL
                    and now - self.move_t0 > SETTLE_S):  # not the last move's own run-on
                self.move, self.rate = 0, 0.0
                self.take_op(x)
                return True
            self.x_rest = x
            return False
        if self.x_rest is None or abs(math.log(x / self.x_rest)) <= math.log(1.0 + OP_TOL):
            return False
        self.take_op(x)
        return True

    def step(self, now: float, fol, delays, tan_half, x: float | None, min_x, max_x, seen_ok: bool,
             locked: bool, pic_h: float = 360.0) -> float | None:
        """now: wall time; fol: the running follow (its filter after this picture's step); delays: its command ->
        picture delay per axis; tan_half: tan of the half-picture per axis at the zoom x now (x_now, the newest status);
        seen_ok: the follow accepted this picture's box; locked: the lock holds a box (not re-finding)."""
        dt = 0.0 if self.t_last is None else max(0.0, min(0.2, now - self.t_last))
        self.t_last = now
        if x is None:
            return self.hold("zoom not known")
        if self.op is None:
            self.take_op(x)
        if self._operator(now, x):
            self.state = "operator zoomed"
        if self.stop_at is not None and now - self.stop_at[0] >= SETTLE_S and self.move == 0:
            t_s, lx_s, v_s = self.stop_at  # the zoom after the lens settled: how much later our stop took effect
            ZoomOut.lag = max(POLL_S, min(1.0, ZoomOut.lag + (math.log(x) - lx_s) / v_s))
            self.stop_at = None
        sig = self.sigmas(fol, now, delays)
        if sig is None:
            return self._out(0.0, "waiting")
        at_op = x >= self.op / R_MIN
        # the baseline: sigma's slow average over steady pictures at the operator's zoom (fading memory, SLOW_S)
        if seen_ok and locked and at_op and self.move == 0:
            if self.sig_bar is None:
                self.sig_bar = list(sig)
            else:
                g = min(1.0, dt / SLOW_S)
                self.sig_bar = [b + (s - b) * g for b, s in zip(self.sig_bar, sig)]
            self.bar_s += dt
            # the subject's size: the follow's own half-widths (the edge filter's whole-subject estimate, Xu & Ellis;
            # it holds through a partial cover, where the box shrinks), longer side, in px at 1x
            if fol.ax[0].x is not None and tan_half is not None:
                f_px = (pic_h / 2) / tan_half[1]  # focal length in px at the zoom x now (square pixels)
                ext = max(2 * float(a.x[2]) for a in fol.ax)  # deg
                self.size1 = math.radians(ext) * f_px / x
        allowed = min(self.op, self.fit(sig, tan_half, x))
        if min_x is not None:
            allowed = max(allowed, min_x)
        # never so wide that the subject is smaller than the lock is known to hold (nor above the operator's zoom)
        floor = min(self.op, MIN_SUBJECT_FRAC * pic_h / self.size1) if self.size1 else 0.0
        allowed = max(allowed, floor)
        self.allowed = allowed
        if self.move != 0:
            self.hist.append((now, math.log(x)))
        v = 0.0  # the zoom's measured speed in this move, ln x / s
        if len(self.hist) >= 2 and self.hist[-1][0] - self.hist[0][0] > 0.05:
            v = (self.hist[-1][1] - self.hist[0][1]) / (self.hist[-1][0] - self.hist[0][0])
        x_end = x * math.exp(v * ZoomOut.lag)  # where the zoom will end if we stop now
        if self.sig_bar is None or self.bar_s < SLOW_S:
            return self._out(0.0, "waiting")
        at_min = min_x is not None and x <= min_x * 1.001
        # out: fast, one whole move, closed on the reported zoom
        if self.move < 0:
            if at_min:
                return self._out(0.0, "held: widest zoom")
            if x > allowed / R_MIN and x_end > floor:  # coarse on the wide side, but never past the size floor
                return self._out(OUT_RATE, "out")
            return self._stop(now, x_end, v, "wide")
        # a new move out only when the follow is not confident on this picture (its box gated, missed, or the lock
        # re-finding): while it accepts every box its uncertainty is at its floor, and the zoom must not breathe
        settled = now - self.t_stop >= SETTLE_S
        if allowed < x / R_MIN and not at_min and not seen_ok and (settled or self.rate < 0):
            if self.move == 0:
                self.hist.clear()
                self.hist.append((now, math.log(x)))
            self.move, self.move_t0 = -1, now
            self.moves["out"] += 1
            return self._out(OUT_RATE, "out")
        return self._out(0.0, "steady" if x >= self.op / R_MIN else "wide")

    def _stop(self, now: float, x_end: float, v: float, state: str) -> float | None:
        if abs(v) > 1e-3:
            self.stop_at = (now, math.log(x_end), v)  # where we expect it to end: the lag is checked against it
        self.hist.clear()
        return self._out(0.0, state)

    def view(self) -> dict:
        return {"state": self.state, "op": self.op, "allowed": self.allowed, "rate": self.rate, "moves": dict(self.moves)}
