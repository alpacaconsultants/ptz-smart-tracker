"""The follow "v3plain" (settings.json followVersion, experimental, off by default; OVERNIGHT-PLAN-C.md): classic's
estimator, a delay-aware command, a plain smooth output.

Pure maths except `use_head` / `HeadAngle.pull` (which read a head's sent() and last_reported()); `python -m
smart_tracker.follow3` self-test. Same interface as smart_tracker.follow.Follow (the controller's loop calls it the
same way), plus:
  use_head(head)      True when the head keeps its sent commands (HeadDriver.sent): v3plain then works out the
                      head's angle itself; False: it takes classic's (where_now at the frame time minus classic's
                      delay)
  frame_angle(ft)     the head angle (deg, camera-right / up, from the start of the follow) the frame at ft shows;
                      None without sent() (the caller uses classic's)

Where each part comes from:
H  head angle    the integral of the speed commands as they went out (sent(), from the driver inside the safe zone's
                 wrapper, so after its clamp) up to ft - D, D = the axis's command -> picture delay (the camera's
                 calibration command_delay_s): dead reckoning with a pure delay, as head_kit.DeadReckoning does for a
                 head silent while moving. The head's own readings pull it back slowly: a complementary filter
                 (Higgins, "A comparison of complementary and Kalman filtering", IEEE Trans. AES 11(3), 1975), time
                 constant READ_TAU_S. A reading is compared with the integral at its own time minus (D - the
                 calibration's reading -> picture shift), the part of D before the head's readings show the motion;
                 only new poses count.
E  estimate      classic's edge Kalman filter per axis (smart_tracker/follow.py: Xu & Ellis 2003), its gate, coast and rewind,
                 unchanged, fed the head angle above.
C  command       velocity feed-forward of the target rate the estimate gives + a proportional correction of the error
                 the picture will show when a command sent now reaches it, D from now: the target carried forward by
                 its rate, the head carried by every command sent so far (Smith predictor: O.J.M. Smith, "Closer
                 control of loops with dead time", Chem. Eng. Progress 53(5), 1957). The framing and velocity
                 dead zones stay in it (settings.json followDeadZone* / followSpeedDeadZone*; all four at 0 = none).
G  gain          K = 1 / (e D (1 + followSmooth)). x' = -K x(t - D) returns without overshoot iff K D <= 1/e (the real
                 root of s = -K e^(-sD): Hayes, J. London Math. Soc. 25, 1950; Bellman & Cooke, "Differential-Difference
                 Equations", 1963, ch. 13). So even with the prediction wholly wrong the loop does not swing; with it
                 right the margin covers D being wrong. followSmooth s in [0, 1] is the design margin on the delay:
                 the loop is made as if D were (1 + s) times longer. A slower camera gets a gentler loop by itself.
S  smooth output a first-order low-pass of the wanted speed with time constant D, the axis's command -> picture delay
                 (shaping faster than the picture can show gains the loop nothing). With the Smith-predicted loop the
                 low-pass is a lag in series with K: critically damped at tau = 1 / (4 K) = e D (1 + s) / 4, so
                 tau = D is at damping ratio 1 / (2 sqrt(K D)) >= 0.82 (followSmooth 0) and ~0.92 at 0.25 (Ogata,
                 Modern Control Engineering, the standard second-order system).
"""

from __future__ import annotations

import math
from collections import deque

from .follow import HIST_S, AxisCfg, Follow

# The one design constant: the readings' correction time constant (s), long against the follow's own dynamics (a
# loop time constant e D (1 + s) of 0.3-1 s) so a reading's misplaced time or a speed-scale error moves the angle the
# follow uses only slowly; short enough that an angle the commands lost (a head that stopped at its own limit) is
# taken back within a few seconds.
READ_TAU_S = 1.0


def head_keeps_sent(head) -> bool:
    """The driver (inside the safe zone's wrapper) keeps its sent commands (overrides HeadDriver.sent)."""
    from .head import HeadDriver
    h = getattr(head, "inner", head)
    f = getattr(type(h), "sent", None)
    return f is not None and f is not HeadDriver.sent


class HeadAngle:
    """The head's angle per axis (deg, camera-right / up, continuous) at any recent time: the running integral of the
    commands sent (knots: the integral at each command's time and the speed from then on), plus the readings'
    correction `c` (the complementary filter of the module docstring)."""

    def __init__(self, head, read_lag: tuple[float, float]):
        self.head = getattr(head, "inner", head)  # the commands as they went out, after the safe zone's clamp
        self.read_lag = read_lag
        self.knots: deque[tuple[float, float, float, float, float]] = deque()  # (t, H pan, H tilt, u pan, u tilt)
        self.t_sent = -math.inf
        self.c: list[float] | None = None
        self.t_read = -math.inf
        self.reads = 0
        self._pan_prev: float | None = None
        self._pan_cont = 0.0

    def _H(self, t: float) -> tuple[float, float]:
        k = self.knots
        i = len(k) - 1
        while i > 0 and k[i][0] > t:
            i -= 1
        t0, hp, hq, up, uq = k[i]
        dt = max(0.0, t - t0)  # before the first knot: the first knot's angle
        return hp + up * dt, hq + uq * dt

    def pull(self, now: float, keep_s: float) -> None:
        if not self.knots:
            old = self.head.sent(now - 60.0)
            u = old[-1][1:] if old else (0.0, 0.0)
            self.knots.append((now, 0.0, 0.0, float(u[0]), float(u[1])))
            self.t_sent = old[-1][0] if old else now
        for t, p, q in self.head.sent(self.t_sent):
            hp, hq = self._H(t)
            self.knots.append((t, hp, hq, float(p), float(q)))
            self.t_sent = t
        while len(self.knots) > 2 and self.knots[1][0] < now - keep_s:
            self.knots.popleft()
        r = self.head.last_reported()
        if r is None or r.t <= self.t_read:
            return
        pan = -float(r.pan)  # pose pan grows to the camera's LEFT
        if self._pan_prev is None:
            self._pan_cont = pan
        else:
            self._pan_cont += (pan - self._pan_prev + 180.0) % 360.0 - 180.0
        self._pan_prev = pan
        y = (self._pan_cont, float(r.tilt))
        h = (self._H(r.t - self.read_lag[0])[0], self._H(r.t - self.read_lag[1])[1])
        if self.c is None:
            self.c = [y[0] - h[0], y[1] - h[1]]
        else:
            k = 1.0 - math.exp(-(r.t - self.t_read) / READ_TAU_S)
            for i in (0, 1):
                self.c[i] += k * (y[i] - h[i] - self.c[i])
        self.t_read = r.t
        self.reads += 1

    def at(self, t: float) -> tuple[float, float]:
        hp, hq = self._H(t)
        c = self.c or (0.0, 0.0)
        return hp + c[0], hq + c[1]


class Follow3Plain(Follow):
    """Both axes, v3plain (the module docstring). Constructed like Follow, plus delays = the command -> picture
    delay per axis (s), shift_s = the calibration's reading -> picture shift (s; the delay classic uses), smooth =
    followSmooth."""

    def __init__(self, pan: AxisCfg, tilt: AxisCfg, lat_s: float, coast_full_s: float = 2.0, coast_max_s: float = 3.0,
                 delays: tuple[float, float] | None = None, shift_s: float | None = None, smooth: float = 0.25):
        super().__init__(pan, tilt, lat_s, coast_full_s, coast_max_s)
        self.delays = tuple(delays) if delays is not None else (lat_s, lat_s)
        self.shift_s = lat_s if shift_s is None else shift_s
        self.smooth = smooth
        self.head: HeadAngle | None = None
        self.origin: tuple[float, float] | None = None
        self.u = [0.0, 0.0]      # the smoothed command (the low-pass's state), deg/s

    # -- the head --------------------------------------------------------------------------------------------
    def use_head(self, head) -> bool:
        """v3plain works out the head's angle from the head's sent() when it keeps them; False: classic's is used."""
        if not head_keeps_sent(head):
            return False
        self.head = HeadAngle(head, tuple(max(0.0, d - self.shift_s) for d in self.delays))
        return True

    def D(self) -> tuple[float, float]:
        """The command -> picture delay in use per axis: the calibration's with sent(), else classic's (lat)."""
        return self.delays if self.head is not None else (self.lat, self.lat)

    def _angle(self, t: float, now: float) -> tuple[float, float]:
        """The head's angle at t (deg from the start of the follow), its newest commands and reading pulled first."""
        self.head.pull(now, max(self.delays) + HIST_S)
        a = self.head.at(t)
        if self.origin is None:
            self.origin = a
        return a[0] - self.origin[0], a[1] - self.origin[1]

    def frame_angle(self, ft: float, now: float | None = None) -> tuple[float, float] | None:
        """The head angle the frame at ft shows, per axis at ft - D (deg from the start of the follow); None without
        sent()."""
        if self.head is None:
            return None
        now = ft if now is None else now
        return self._angle(ft - self.delays[0], now)[0], self._angle(ft - self.delays[1], now)[1]

    def gain(self, i: int) -> float:
        """K (1/s) of axis i (the module docstring, G)."""
        D = max(1e-3, self.D()[i])
        return 1.0 / (math.e * D * (1.0 + min(1.0, max(0.0, self.smooth))))

    # -- control -----------------------------------------------------------------------------------------------
    def control(self, cam_vis, pending, ahead_s: float, dt: float, now: float):
        """Same signature as Follow.control. With sent(): cam_vis / pending / ahead_s are not used (the head angle
        is worked out here, per axis); without: classic's prediction from them, with classic's delay."""
        D = self.D()
        if self.head is not None:
            h_now = self._angle(now, now)
        out, errs = [], []
        for i, a in enumerate(self.ax):
            x, w = float(a.x[0]), float(a.x[1])
            if self.head is not None:  # the target D from now against the head with every command sent so far
                e = x + w * (now + D[i] - self.t) - h_now[i]
            else:
                e = x - cam_vis[i] + w * ahead_s - pending[i]
            errs.append(e)
            K = self.gain(i)
            c = a.c
            ff = math.copysign(max(0.0, abs(w) - c.vdead), w)
            p = K * math.copysign(max(0.0, abs(e) - c.dead), e)
            want = max(-c.vmax, min(c.vmax, ff + p))
            u0 = self.u[i]  # S: the low-pass, time constant D
            u = u0 + (want - u0) * (1.0 - math.exp(-dt / max(1e-3, D[i])))
            if abs(u) < 1e-6 and want == 0.0:
                u = 0.0
            self.u[i] = u
            out.append(u)
        return (out[0], out[1]), (errs[0], errs[1])

    def carry(self, cmd: tuple[float, float]) -> None:
        """A live switch to v3plain (smart_tracker/followswitch.py): the command being sent becomes the low-pass's state."""
        self.u = [float(cmd[0]), float(cmd[1])]

    def halt(self) -> None:
        super().halt()
        self.u = [0.0, 0.0]

    def reset(self) -> None:  # the head angle carries on (it is the head's, not the estimate's)
        super().reset()
        self.u = [0.0, 0.0]


def _selftest() -> None:
    """A fake head that keeps sent(): each axis moves at the commanded speed (x 1.02, a speed-scale error) a pure delay
    after the command (pan 0.05 s, tilt 0.13 s), readings ~6 a second 0.02 s late; the picture shows it 0.1 s later
    (command -> picture pan 0.15, tilt 0.23 s). (a) head angle: v3plain's against the truth on a commanded sine.
    (b) closed loop, pan, told the true delay and then 50 ms wrong: a target at 8 deg/s that turns round at
    40 deg/s^2: centred on the straight, error after the turn shrinks without a swing, the command never reverses
    after the turn."""
    import numpy as np
    from .follow import axis_cfgs
    from .head import Where

    CMD_HEAD, PIC, SCALE, AGE = (0.05, 0.13), 0.10, 1.02, 0.02
    SHIFT = PIC - AGE  # reading -> picture as the calibration measures it (readings stamped at their arrival)

    class _Head:
        def __init__(self):
            self.s = [(-10.0, 0.0, 0.0)]
            self.r: list = []

        def sent(self, since):
            return [c for c in self.s if c[0] > since]

        def last_reported(self):
            return self.r[-1] if self.r else None

        def true(self, i, t):  # the axis's angle at t: the commands' integral, CMD_HEAD late, x SCALE
            tt, ang = t - CMD_HEAD[i], 0.0
            for (t0, *u0), (t1, *_) in zip(self.s, self.s[1:] + [(math.inf, 0, 0)]):
                if t0 >= tt:
                    break
                ang += u0[i] * (min(t1, tt) - t0)
            return SCALE * ang

    def follow(D):
        f = Follow3Plain(*axis_cfgs(63.6 / 4, 36.4 / 4, 32.0, 32.0), lat_s=SHIFT, delays=D, shift_s=SHIFT)
        h = _Head()
        f.head = HeadAngle(h, tuple(max(0.0, d - SHIFT) for d in D))  # use_head, for a fake that is no HeadDriver
        return f, h

    # (a) the head angle on a commanded sine (no follow loop): error against the truth, per axis
    f, h = follow((CMD_HEAD[0] + PIC, CMD_HEAD[1] + PIC))
    errs, t = ([], []), 0.0
    nxt_r = 0.0
    while t < 20.0:
        h.s.append((t, 8 * math.sin(t), 5 * math.cos(1.3 * t)))
        if t >= nxt_r:
            h.r.append(Where(-h.true(0, t - AGE) % 360.0, h.true(1, t - AGE), t, True))
            nxt_r = t + 0.17
        ft = t
        got = f.frame_angle(ft, now=ft + 0.01)
        if t > 5:
            for i in (0, 1):
                truth = h.true(i, ft - PIC) - (f.origin[i] if f.origin else 0.0)
                errs[i].append(got[i] - truth)
        t = round(t + 1 / 30, 6)
    sd = [float(np.std(e)) for e in errs]
    print(f"head angle, commanded sine 8 / 5 deg/s, speed scale x{SCALE}: error sd pan {sd[0]:.3f}, tilt "
          f"{sd[1]:.3f} deg (reading correction time constant {READ_TAU_S} s)")
    assert max(sd) < 0.1, sd

    # (b) closed loop on pan
    def loop(told):
        f, h = follow(told)
        V, TR, ACC = 8.0, 6.0, 40.0
        tt = np.arange(0, TR + 8, 0.001)
        vv = np.where(tt < TR, V, np.maximum(-V, V - ACC * (tt - TR)))
        xx = np.cumsum(vv) * 0.001
        log, want, t, nxt_r = [], (0.0, 0.0), 0.0, 0.0
        while t < TR + 6:
            h.s.append((t, *want))
            if t >= nxt_r:
                h.r.append(Where(-h.true(0, t - AGE) % 360.0, h.true(1, t - AGE), t, True))
                nxt_r = t + 0.17
            cam = f.frame_angle(t, now=t)
            off = float(np.interp(t - PIC, tt, xx)) - h.true(0, t - PIC)  # where the picture shows the target
            f.track(t, ((cam[0] + off - 0.5, cam[0] + off + 0.5), (cam[1] - 0.5, cam[1] + 0.5)), False)
            want, _ = f.control(cam, (0, 0), 0, 1 / 30, t + 0.01)
            log.append((t, off, want[0]))
            t = round(t + 1 / 30, 6)
        a = np.array(log)
        straight = (a[:, 0] > TR - 2) & (a[:, 0] < TR)
        after = a[:, 0] > TR
        e = a[after, 1]
        peak = float(e.min())  # the turn is to -V: the error goes negative
        over = max(0.0, float(e[np.argmin(e):].max()))
        cmd = a[after, 2]
        rev = int(np.sum(np.diff(np.sign(cmd[np.argmin(cmd):])) > 0))  # the command turning back up after its low
        return float(np.abs(a[straight, 1]).max()), peak, over, cmd.min(), rev, float(a[-1, 1])

    for told in ((0.15, 0.23), (0.20, 0.23), (0.10, 0.23)):
        st, peak, over, cmin, rev, end = loop(told)
        print(f"closed loop, true pan delay 0.15 s, told {told[0]:.2f}: straight |err| max {st:.2f} deg; "
              f"turn +-8 deg/s: peak {peak:.2f} deg, overshoot {over:.2f} deg, command min {cmin:.1f} deg/s, "
              f"err at the end {end:+.2f} deg, command turning back {rev}x")
        # the straight's standing error is the dead zones' (dead + vdead / K), kept as they are (the plan)
        assert st < 1.0 and abs(end) < 1.0 and rev == 0 and over < 0.15 * abs(peak), (st, end, rev, over, peak)


if __name__ == "__main__":
    _selftest()
