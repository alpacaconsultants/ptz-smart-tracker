"""Picture measurements for the calibration (smart_tracker/calibrate.py). Standard methods only, taken over
from an earlier calibration experiment:

  points        Shi-Tomasi corners (Shi & Tomasi 1994, cv2.goodFeaturesToTrack)
  follow        pyramidal Lucas-Kanade (Bouguet 2000, cv2.calcOpticalFlowPyrLK) from one picture to
                the next, kept only when tracking back lands where it started (forward-backward
                check, Kalal, Mikolajczyk & Matas 2010) and inside a RANSAC homography (3 px)
  shift         cv2.phaseCorrelate with a Hanning window (a starting guess for `follow`, and the
                frame-to-frame motion for the delay)
  rotation      pure rotation about the camera centre, x' ~ K R K^-1 x, K = (f, f, centre) (Hartley
                1997; Brown & Lowe 2007): f and the rotations fitted to the points by least squares
                (soft-L1). With the rotation's angle given (the head's), only its axis is free. This
                is the perspective correction: a flat shift / angle reads off at the picture's edges.
  delay         first-order-plus-dead-time model (standard process identification): picture rate
                y(t) = K * lowpass_tau(u)(t - L), u = commanded rate; grid search over the dead
                time L and the lag tau, K by least squares
  shift         the picture's delay behind the head's angle as one number (`shift_delay`): picture
                position p(t) = K * x(t - D) + c per move, x = the head's angle (the integral of u);
                grid search over D, K per axis and c per move by least squares (time-delay estimation
                by least squares / cross-correlation, Knapp & Carter 1976)
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

FB_MAX_PX = 1.0     # forward-backward: a point must come back within this of where it started
RANSAC_PX = 3.0


def gray8(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return np.clip(g, 0, 255).astype(np.uint8)


# -- points ------------------------------------------------------------------------------------------


def corners(img: np.ndarray, max_n: int = 1000) -> np.ndarray:
    """Shi-Tomasi corners (OpenCV's usual settings) -> N x 2 (x, y), float32."""
    p = cv2.goodFeaturesToTrack(gray8(img), maxCorners=max_n, qualityLevel=0.01, minDistance=7, blockSize=3)
    return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)


def follow(a: np.ndarray, b: np.ndarray, pts: np.ndarray, guess: tuple[float, float] = (0.0, 0.0),
           ransac: bool = True, stats: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Follow points of picture a into picture b. guess = the expected shift (dx, dy) of the content
    (lets Lucas-Kanade find large shifts). -> (pa, pb), N x 2 each: the points that were followed
    there and back, and (ransac=True) fit one homography. stats (logging only): filled with
    "detected" / "followed" (there and back) / "kept" (after the outlier check) counts."""
    none = (np.zeros((0, 2)), np.zeros((0, 2)))
    if len(pts) == 0:
        return none
    a8, b8 = gray8(a), gray8(b)
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    g = np.float32(guess).reshape(1, 1, 2)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
              flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(a8, b8, p0, p0 + g, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(b8, a8, p1, p0.copy(), **lk)
    fb = np.linalg.norm((p0r - p0).reshape(-1, 2), axis=1)
    h, w = b8.shape
    q = p1.reshape(-1, 2)
    inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    k = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX_PX) & inside
    pa, pb = p0.reshape(-1, 2)[k].astype(np.float64), q[k].astype(np.float64)
    if stats is not None:
        stats.update(detected=len(pts), followed=len(pa), kept=len(pa))
    if ransac and len(pa) >= 8:
        H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, RANSAC_PX)
        if H is None:
            return none
        m = inl.ravel() == 1
        pa, pb = pa[m], pb[m]
        if stats is not None:
            stats["kept"] = len(pa)
    return pa, pb


def still_points(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distinct points in a still view: Shi-Tomasi corners of a that `follow` finds again in b,
    a second picture of the same still view (sensor noise makes corners too, but not the same ones
    twice). -> N x 2 (x, y) in a."""
    return follow(a, b, corners(a), ransac=False)[0]


# -- shift -------------------------------------------------------------------------------------------


def pc_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, response) of the content from a to b, whole picture, Hanning window."""
    # copies: cv2.phaseCorrelate can write into float32 inputs
    a = (a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)).astype(np.float32, copy=True)
    b = (b if b.ndim == 2 else cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)).astype(np.float32, copy=True)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), r = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(r)


# -- rotation model ----------------------------------------------------------------------------------


def rot_project(pa: np.ndarray, f: float, R: np.ndarray, c: tuple[float, float]) -> np.ndarray:
    rays = np.c_[(pa[:, 0] - c[0]) / f, (pa[:, 1] - c[1]) / f, np.ones(len(pa))]
    q = rays @ R.T
    return np.c_[c[0] + f * q[:, 0] / q[:, 2], c[1] + f * q[:, 1] / q[:, 2]]


def fit_rotation(pairs: list[tuple[np.ndarray, np.ndarray]], c: tuple[float, float], f0: float,
                 angles: list[float] | None = None) -> dict:
    """One f shared by all pairs + one rotation per pair, fitted to the points.
    angles=None: each rotation free (pictures only); angles=[deg]: magnitude fixed, axis free."""
    n = len(pairs)
    x0 = [math.log(f0)]
    for (pa, pb), ang in zip(pairs, angles or [None] * n):
        d = np.median(pb - pa, axis=0)
        r = np.array([-d[1] / f0, d[0] / f0, 0.0])
        if angles is None:
            x0 += list(r)
        else:
            nr = r / (np.linalg.norm(r) + 1e-12)
            x0 += [math.atan2(nr[1], nr[0]), math.asin(max(-1.0, min(1.0, nr[2])))]

    def unpack(x):
        f, Rs, k = math.exp(x[0]), [], 1
        for i in range(n):
            if angles is None:
                rv = np.array(x[k:k + 3])
                k += 3
            else:
                az, el = x[k], x[k + 1]
                k += 2
                rv = math.radians(angles[i]) * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                                         math.sin(el)])
            Rs.append((rv, cv2.Rodrigues(rv)[0]))
        return f, Rs

    def res(x):
        f, Rs = unpack(x)
        return np.concatenate([(rot_project(pa, f, R, c) - pb).ravel() for (pa, pb), (_, R) in zip(pairs, Rs)])

    sol = least_squares(res, np.array(x0), loss="soft_l1", f_scale=1.5, max_nfev=400)
    f, Rs = unpack(sol.x)
    r = res(sol.x).reshape(-1, 2)
    return {"f": f, "angles_deg": [math.degrees(np.linalg.norm(rv)) for rv, _ in Rs],
            "rms_px": float(np.sqrt(np.median((r ** 2).sum(1)))), "n": int(sum(len(p[0]) for p in pairs))}


# -- delay -------------------------------------------------------------------------------------------

GRID_DT = 0.005
TAUS = np.arange(0.0, 0.81, 0.02)
DEADS = np.arange(-0.1, 0.8, 0.005)


def _lowpass(x: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        return x
    a = GRID_DT / (tau + GRID_DT)
    return lfilter([a], [1, -(1 - a)], x)


def fopdt(series: list[dict]) -> dict | None:
    """Dead time L and lag tau shared by several series, one gain each. A series:
    {"grid_t", "u" (command on the grid), "t" (picture sample times), "y" (picture rate)}.
    -> {"dead_s", "tau_s", "gains", "r2"} or None (no samples)."""
    series = [s for s in series if len(s["t"]) >= 10]
    if not series:
        return None
    best = None
    yy = sum(float(s["y"] @ s["y"]) for s in series)
    for tau in TAUS:
        err = np.zeros(len(DEADS))
        gains = []
        for s in series:
            xf = _lowpass(s["u"], tau)
            xm = np.interp((s["t"][None, :] - DEADS[:, None]).ravel(), s["grid_t"], xf).reshape(len(DEADS), -1)
            xy, xx = xm @ s["y"], np.einsum("ij,ij->i", xm, xm) + 1e-12
            err += float(s["y"] @ s["y"]) - xy * xy / xx
            gains.append(xy / xx)
        i = int(np.argmin(err))
        if best is None or err[i] < best[0]:
            best = (float(err[i]), float(DEADS[i]), float(tau), [float(g[i]) for g in gains])
    e, L, tau, gains = best
    return {"dead_s": L, "tau_s": tau, "gains": gains, "r2": 1 - e / yy if yy > 0 else 0.0}


def dead_per_window(s: dict, tau: float, gain: float, windows: list[tuple[float, float]]) -> list[float]:
    """The dead time that fits best inside each window (one move), lag and gain held at the joint
    fit: the spread of the delay over the moves."""
    xf = _lowpass(s["u"], tau)
    out = []
    for t0, t1 in windows:
        m = (s["t"] >= t0) & (s["t"] <= t1)
        if m.sum() < 5:
            continue
        t, y = s["t"][m], s["y"][m]
        xm = np.interp((t[None, :] - DEADS[:, None]).ravel(), s["grid_t"], xf).reshape(len(DEADS), -1)
        e = ((y[None, :] - gain * xm) ** 2).sum(1)
        out.append(float(DEADS[int(np.argmin(e))]))
    return out


def shift_delay(series: list[dict], windows: list[list[tuple[float, float, float]]]) -> dict | None:
    """The one delay D that best lines the picture's position up with the head's angle D earlier: what the
    follow needs (it looks up the head's angle at frame time - D). A series: {"grid_t", "u" (the head's rate on
    the grid, as for `fopdt`), "t" (picture times), "p" (picture position, px: the summed frame-to-frame
    shifts)}; windows: per series, each move's (start, end, settled): the fit runs from start to end, `settled`
    is a time the picture has come to rest after it. The head's angle x = the integral of u. The gain K (px per
    deg) is NOT fitted with D: on moves that are ramps a gain and a delay trade off against each other; it is
    the picture's settled travel over the head's, summed over the series' moves. Per move window
    p(t) - p(start) ~ K * (x(t - D) - x(start - D)): each move starts at rest (the head and the picture still at
    `start`, so a time shift is not traded for an offset either). Grid search over DEADS.
    -> {"shift_s", "r2", "gains", "at_bound" (D at the edge of DEADS: not a measurement of the delay)} or None
    (too few pictures, or no travel)."""
    parts, gains = [], []
    for s, wins in zip(series, windows):
        g = s["grid_t"]
        x = np.concatenate([[0.0], np.cumsum(s["u"][:-1]) * GRID_DT])
        moves, dp, dx = [], 0.0, 0.0
        for t0, t1, ts in wins:
            m = (s["t"] >= t0) & (s["t"] <= t1)
            if m.sum() < 5:
                continue
            p_at = lambda t: float(np.interp(t, s["t"], s["p"]))  # noqa: E731
            x_at = lambda t: float(np.interp(t, g, x))  # noqa: E731
            sgn = 1.0 if x_at(ts) >= x_at(t0) else -1.0
            dp += sgn * (p_at(ts) - p_at(t0))
            dx += sgn * (x_at(ts) - x_at(t0))
            moves.append((s["t"][m], s["p"][m] - p_at(t0), x_at(t0)))
        if moves and abs(dx) > 1e-6:
            parts.append((g, x, dp / dx, moves))
            gains.append(dp / dx)
    n = sum(len(m[1]) for *_, mv in parts for m in mv)
    if n < 10:
        return None
    best = None
    for d in DEADS:
        err = yy = 0.0
        for g, x, k, moves in parts:
            for t, p, x0 in moves:
                r = p - k * (np.interp(t - d, g, x) - x0)
                err += float(r @ r)
                yy += float(p @ p)
        if best is None or err < best[0]:
            best = (err, float(d), yy)
    e, d, yy = best
    return {"shift_s": d, "r2": 1 - e / yy if yy > 0 else 0.0, "gains": gains,
            "at_bound": bool(d <= DEADS[0] + 1e-9 or d >= DEADS[-1] - 1e-9)}
