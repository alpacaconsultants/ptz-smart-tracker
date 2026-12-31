"""Pixels <-> degrees: the pinhole camera (SMART-TRACKER-PLAN.md section 6).

One unknown, the focal length f in pixels, measured by calibration (smart_tracker/calibrate.py) at a
known zoom x_cal. With the zoom at x: f = f_cal * x / x_cal (`x` read for each frame).

With x~ = x - cx, y~ = y - cy (y down), the principal point at the frame centre, head tilt phi
above level, and the two focal lengths fx, fy (normalised xn = x~/fx, yn = y~/fy; with
fx = fy = f this is the plan's formula multiplied through by f):

    dpan      = atan2(xn, cos(phi) + yn sin(phi))
    elevation = atan2(sin(phi) - yn cos(phi), hypot(xn, cos(phi) + yn sin(phi)))

`to_px` is the exact inverse (direction -> image), used to draw the follow's prediction.

phi: the camera's tilt above level. A head may report its tilt on a scale of its own,
with no known level, so phi is 0 unless the head driver says where level is
(`HeadDriver.limits.level_tilt`, or SPIKE_TILT_LEVEL = the telemetry tilt at which the camera is level).
With phi = 0 the formulas reduce to dpan = atan(x~/f), elevation = -atan2(y~, hypot(x~, f)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

DEFAULT_F_640 = 516.0  # px at 640 on the long side: the plan's default (63.6 deg across, the web phone source)


def default_f(w: int, h: int) -> float:
    """The default focal length for a w x h picture: it follows the long side, so a picture turned
    upright (360 x 640) keeps the 640 x 360 value (the pixels per degree do not change)."""
    return DEFAULT_F_640 * max(w, h) / 640.0


def same_shape(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Two picture sizes (w, h) of the same shape: a focal length measured on one carries over to
    the other, scaled with the width (`Optics.f_at`). A phone turned or a 4:3 phone is another shape."""
    return a[0] * b[1] == a[1] * b[0]


def f_from_hfov(width: int, hfov_deg: float) -> float:
    return (width / 2) / math.tan(math.radians(hfov_deg) / 2)


def hfov_from_f(width: int, f: float) -> float:
    return 2 * math.degrees(math.atan((width / 2) / f))


def to_deg(u: float, v: float, w: int, h: int, fx: float, fy: float, phi_deg: float = 0.0) -> tuple[float, float]:
    """Image point (px) -> (pan offset, tilt offset) in deg from the optical axis's direction:
    pan + = right, tilt + = up (elevation minus the camera's own tilt phi)."""
    xn, yn = (u - w / 2) / fx, (v - h / 2) / fy
    p = math.radians(phi_deg)
    c, s = math.cos(p), math.sin(p)
    den = c + yn * s
    dpan = math.atan2(xn, den)
    elev = math.atan2(s - yn * c, math.hypot(xn, den))
    return math.degrees(dpan), math.degrees(elev) - phi_deg


def to_px(dpan_deg: float, dtilt_deg: float, w: int, h: int, fx: float, fy: float,
          phi_deg: float = 0.0) -> tuple[float, float]:
    """Inverse of `to_deg`: a direction (pan offset, tilt offset from the camera's axis) -> px."""
    az = math.radians(dpan_deg)
    el = math.radians(phi_deg + dtilt_deg)
    p = math.radians(phi_deg)
    d = (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))  # right, up, forward (level)
    fwd = d[1] * math.sin(p) + d[2] * math.cos(p)
    up = d[1] * math.cos(p) - d[2] * math.sin(p)
    fwd = max(fwd, 1e-6)
    return w / 2 + fx * d[0] / fwd, h / 2 - fy * up / fwd


@dataclass
class Optics:
    """f at calibration (fx, fy at zoom at_x, for a frame of `frame` px) + where the zoom is.
    `zoom_x(t)` -> the zoom at frame time t, or None when it is not known (zoom fault): then
    `f_at` returns None and the caller must not convert. zoom_x None = the zoom is fixed."""
    f_px: tuple[float, float]
    at_x: float = 1.0
    frame: tuple[int, int] = (640, 360)
    zoom_x: Callable[[float], float | None] | None = None
    scale_with_zoom: bool = True  # False = the A/B test's "zoom scaling disabled" (always f at calibration)
    source: str = "default"       # measured | default | hfov | sim ...

    def for_size(self, w: int, h: int) -> "Optics":
        """The optics for a picture of w x h px: these, unless they were measured on a picture of
        another shape (the phone turned since, another phone): then the standard (default) ones."""
        if self.source != "measured" or same_shape(self.frame, (w, h)):
            return self
        f = default_f(w, h)
        return Optics((f, f), 1.0, (w, h), self.zoom_x, self.scale_with_zoom, source="default")

    def f_at(self, t: float, w: int | None = None, h: int | None = None) -> tuple[float, float] | None:
        """(fx, fy) in px for a frame of width w (default the calibration frame) at time t; with its
        height h too, for that picture's shape (`for_size`)."""
        if w is not None and h is not None and self.for_size(w, h) is not self:
            return self.for_size(w, h).f_at(t, w)
        k = 1.0 if w is None else w / self.frame[0]
        fx, fy = self.f_px[0] * k, self.f_px[1] * k
        if self.zoom_x is None or not self.scale_with_zoom:
            return fx, fy
        x = self.zoom_x(t)
        if x is None:
            return None
        return fx * x / self.at_x, fy * x / self.at_x

    def x_at(self, t: float) -> float | None:
        if self.zoom_x is None:
            return None
        return self.zoom_x(t)


def from_source(cam, zoom_x=None) -> Optics:
    """For a controller given no Optics (the tests): the frame source's own focal length if it
    knows it (the simulator), else the pinhole f for its field of view."""
    w, h = getattr(cam, "w", 640), getattr(cam, "h", 360)
    f = getattr(cam, "f_px", None)
    if f:
        f = (f, f) if isinstance(f, (int, float)) else tuple(f)
        return Optics(f, 1.0, (w, h), zoom_x, source="source")
    fx = f_from_hfov(w, cam.hfov_deg)
    fy = (h / 2) / math.tan(math.radians(cam.vfov_deg) / 2)
    return Optics((fx, fy), 1.0, (w, h), zoom_x, source="hfov")


def _selftest() -> None:
    w, h = 640, 360
    for phi in (0.0, 20.0, -15.0):
        for (u, v) in ((320, 180), (10, 20), (600, 300), (400, 100)):
            dp, dt = to_deg(u, v, w, h, 520.0, 515.0, phi)
            u2, v2 = to_px(dp, dt, w, h, 520.0, 515.0, phi)
            assert abs(u2 - u) < 1e-6 and abs(v2 - v) < 1e-6, (phi, u, v, u2, v2)
    # the plan's formula, fx = fy = f
    f, phi, u, v = 516.0, 25.0, 500.0, 90.0
    xt, yt = u - 320, v - 180
    p = math.radians(phi)
    dpan = math.degrees(math.atan2(xt, f * math.cos(p) + yt * math.sin(p)))
    elev = math.degrees(math.atan2(f * math.sin(p) - yt * math.cos(p), math.hypot(xt, f * math.cos(p) + yt * math.sin(p))))
    got = to_deg(u, v, w, h, f, f, phi)
    assert abs(got[0] - dpan) < 1e-9 and abs(got[1] - (elev - phi)) < 1e-9
    # pure pan at phi: a point on the horizon line through the centre column moves with pan
    assert abs(to_deg(320 + 516 * math.tan(math.radians(10)), 180, w, h, 516, 516)[0] - 10) < 1e-9
    print("optics: to_deg / to_px round trip and the plan's formula ok")


if __name__ == "__main__":
    _selftest()
