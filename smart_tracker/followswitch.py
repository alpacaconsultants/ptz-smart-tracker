"""Switching between the classic follow (smart_tracker/follow.py) and v3plain (smart_tracker/follow3.py) while tracking,
without a bump.

Pure maths, no I/O (`python -m smart_tracker.followswitch` self-test). The controller's loop (smart_tracker/controller.py `_track`)
calls `hand_over` when the setting followVersion changes mid-run.

Method: bumpless transfer (Astrom & Hagglund, "Advanced PID Control", ISA 2006, section 3.5 "mode switches"; Hanus,
Kinnaert & Henrotte, Automatica 23(6), 1987, conditioning): the incoming controller's states are set so that its
output starts at the command now being sent, and the incoming estimator starts from the outgoing one's estimate,
so the switch itself changes nothing the head sees; only the control law after it differs. Here that is:
  estimate   the target's centre, rate and half-width per axis, and their covariance, carried over (both follows have
             the same edge filter). The two measure the target in their own head-angle frames (classic: the summed
             where_now travel; v3plain: the commands sent), so every angle is moved by `shift` = the incoming follow's
             head angle for this frame minus the outgoing one's: the next measurement then lands where the estimate
             predicts it.
  controller the command now being sent per axis becomes the incoming controller's state (classic: its low-pass
             and acceleration-limited output and its last direction for the reversal rule; v3plain: its low-pass).
  bookkeeping the coast state, the filter time, the gated count; the rewind history restarts at the switch (a
             rewind can not reach back past it: the history of the other follow is in the other frame).
The incoming follow is rescaled to this frame's picture scale first (review R2-B1: the old hand-over was not).
"""

from __future__ import annotations

from .follow import Axis, Follow
from .follow3 import Follow3Plain


def _axis_over(src: Axis, dst: Axis, shift: float, cmd: float, now: float) -> None:
    dst.x, dst.P = src.x.copy(), src.P.copy()
    dst.x[0] += shift
    dst.raw.clear()
    dst.raw.extend((t, z + shift) for t, z in src.raw)
    dst.edges.clear()
    dst.edges.extend((t, lo + shift, hi + shift) for t, lo, hi in src.edges)
    dst.vis = src.vis
    # the controller's state: the command being sent (bumpless)
    dst.lp = dst.out = cmd
    dst.last_dir = (cmd > 0) - (cmd < 0)
    dst.rest_t = now


def hand_over(src: Follow, dst: Follow, shift: tuple[float, float], cmd: tuple[float, float], now: float,
              scale=None) -> None:
    """Start `dst` from where `src` is. shift = dst's head angle for this frame minus src's (deg, per axis); cmd = the
    command the loop last sent (deg/s, per axis); now = the loop's clock; scale = this frame's per-axis (sigma_z,
    vdead, dead) (smart_tracker.follow.scaled), applied to dst first. dst.lat is the caller's (each follow has its own delay
    setting). Leaves src as it was."""
    if scale is not None:
        for a, (sz, vd, dz) in zip(dst.ax, scale):
            a.rescale(sz, vd, dz)
    dst.reset()  # also clears the rewind history
    if src.ax[0].x is not None:
        for a, b, s, c in zip(src.ax, dst.ax, shift, cmd):
            _axis_over(a, b, float(s), float(c), now)
        dst.t, dst.t_ok = src.t, src.t_ok
        dst.coast_t0, dst.coast_v0 = src.coast_t0, src.coast_v0
        dst._keep(dst.t)
    else:  # nothing tracked yet: only the command carries over
        for b, c in zip(dst.ax, cmd):
            b.lp = b.out = float(c)
            b.last_dir, b.rest_t = (c > 0) - (c < 0), now
    dst.gated = src.gated
    if isinstance(dst, Follow3Plain):
        dst.carry(cmd)


def _selftest() -> None:
    """A target at constant speed seen by the classic follow, handed to v3plain and back (no head: pure estimator and
    controller state): the incoming estimate equals the outgoing one moved by the shift, and each follow's first
    output is within one step of its own smoothing from the command sent."""
    import math

    from .follow import axis_cfgs

    def cfgs():
        return axis_cfgs(63.6 / 4, 36.4 / 4, 32.0, 32.0)
    c = Follow(*cfgs(), lat_s=0.2)
    V, dt = 6.0, 1 / 25
    for i in range(75):
        t = i * dt
        x = V * t
        c.step(t, ((x - 1.0, x + 1.0), (0.5 * x - 0.5, 0.5 * x + 0.5)))
    cmd = (5.5, 2.4)
    # classic -> v3plain (without a head: classic's prediction from cam / pending)
    p = Follow3Plain(*cfgs(), lat_s=0.2)
    hand_over(c, p, (0.4, -0.2), cmd, 3.0)
    for a, b, s in zip(c.ax, p.ax, (0.4, -0.2)):
        assert abs(b.x[0] - (a.x[0] + s)) < 1e-9 and b.x[1] == a.x[1] and b.x[2] == a.x[2] and (b.P == a.P).all()
    assert p.u == [5.5, 2.4] and p.t == c.t and p.hist and p.hist[-1][0] == p.t
    got, _ = p.control((float(p.ax[0].x[0]), float(p.ax[1].x[0])), (0.0, 0.0), 0.2, dt, 3.0 + dt)
    k = 1.0 - math.exp(-dt / 0.2)  # the low-pass's share of one step
    assert all(abs(g - u) <= k * 2 * a.c.vmax for g, u, a in zip(got, cmd, p.ax))
    # and back: classic gets the estimate and the command as its controller state
    c2 = Follow(*cfgs(), lat_s=0.2)
    hand_over(p, c2, (-0.4, 0.2), got, 3.0 + dt)
    for a, b, u in zip(c.ax, c2.ax, got):
        assert abs(b.x[0] - a.x[0]) < 1e-9 and b.x[1] == a.x[1] and b.out == b.lp == u and b.last_dir == 1
    back, _ = c2.control((float(c2.ax[0].x[0]), float(c2.ax[1].x[0])), (0.0, 0.0), 0.0, dt, 3.0 + 2 * dt)
    print(f"hand-over classic -> v3plain -> classic: estimate carried exactly; command {cmd[0]:.2f} / {cmd[1]:.2f} -> "
          f"{got[0]:.2f} / {got[1]:.2f} -> {back[0]:.2f} / {back[1]:.2f} deg/s")
    assert all(abs(b - g) <= a.c.accel * dt + 1e-9 for b, g, a in zip(back, got, c2.ax))
    # nothing tracked yet: the command alone carries over, dst stays uninitialised
    c3, p3 = Follow(*cfgs(), lat_s=0.2), Follow3Plain(*cfgs(), lat_s=0.2)
    hand_over(c3, p3, (0.0, 0.0), (1.0, -1.0), 0.0)
    assert p3.ax[0].x is None and p3.u == [1.0, -1.0] and p3.ax[1].out == -1.0


if __name__ == "__main__":
    _selftest()
