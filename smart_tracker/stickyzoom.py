"""Sticky zoom (EXPERIMENT, analysis/follow-analysis-20261206-sticky-zoom/STICKY-ZOOM-PLAN.md): while locked, the zoom
holds the target's size in the picture: in as it moves away, out as it comes closer.

One rule for every camera; what the camera can do comes from its zoom plugin (`speeds`, `shortest_move`, see
examples/zoom_plugins/template.py; nothing declared = any speed):

- Size: sqrt(box width x box height), only from pictures where the follow saw the target (step "ok", box not cut by
  the picture's edge, the zoom not in one of our whole moves), taken back to 1x with that picture's zoom, so it does
  not change when the zoom does. Median over WINDOW_S.
- Reference: the size in the picture when sticky zoom starts holding (switched on, a new lock, the zoom stick let go),
  once a whole WINDOW_S of sizes is in. Error e = ln(wanted zoom / zoom now), all in ratios.
- Inside the margin: nothing. Beyond it, the wanted speed is the error beyond the margin closed in about TAU_S
  (a soft dead band), at most MAX_SPEED.
- The camera can run that speed (any speed, or one of its declared speeds at least as fast as the slowest): it zooms
  at it, continuously, a drift. It can't (slower than its slowest speed): it waits until the error is worth a whole
  move (the margin, and at least the camera's shortest reliable move), then makes ONE continuous move at its slowest
  speed, aimed half the margin past the reference when the size is drifting that way, timed from the declared speed
  and ended early if the reported zoom is already there; then at least MIN_GAP_S still, and no move the other way
  within NO_REVERSE_S. No trains of short pulses.

The return after a zoom-out (smart_tracker/zoomout.py only opens the zoom; zoomOutOn): when the zoom-out starts opening, the
size in the picture before it (the size median now, whatever of WINDOW_S is in, at the zoom now; no size yet: the zoom
now, applied to the first full window) becomes the target, unless sticky zoom is holding a reference, which is then the
target and is kept (a zoom-out is not a stick move, so the wide picture never becomes the reference). Once the lock is
steady (a full window of sizes the follow accepted, none unaccepted since), ONE continuous move in to the target, at
the camera's slowest speed (a smooth zoom: the drift's speed for that error), timed and ended early on the reported
zoom like a whole move, with no margin, no aim past and no wait. With sticky zoom off that is all: the zoom then stays
where it is. The stick drops a pending return (the operator chose a new zoom).

The controller (smart_tracker/controller.py, Spike._zoom_step) feeds it one picture at a time and sends what it returns
through the zoom thread; it never runs while the zoom stick (or the keys / wheel) zooms, and holds still while the lock
re-finds, after a coast ran out, on a zoom fault and at the ends of the zoom range.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

WINDOW_S = 2.0       # the size: median over this long (STICKY-ZOOM-RESEARCH.md section 1: 2 s, lock box sqrt(area))
MIN_SAMPLES = 10     # and at least this many pictures in it
TAU_S = 1.0          # drift: the error beyond the margin is closed in about this long
MAX_SPEED = 0.35     # drift: at most this fast, log units / s (x1.42 a second)
MIN_GAP_S = 1.0      # whole moves: at least this long still between two
NO_REVERSE_S = 3.0   # whole moves: no move the other way within this long of the last one
SETTLE_S = 0.3       # after a whole move, sizes are taken again only this long later (the zoom reading catches up)


@dataclass(frozen=True)
class Caps:
    """What the camera's zoom can do, from its plugin. speeds: ((log units / s, rate), ...) slowest first, or None =
    any speed (smooth; its rate is taken as log units / s, the loop closes on the reported zoom). shortest: the
    smallest reliable change, log units."""
    speeds: tuple | None = None
    shortest: float = 0.0

    @property
    def smooth(self) -> bool:
        return self.speeds is None

    @property
    def slowest(self) -> float:
        return 0.0 if self.speeds is None else self.speeds[0][0]

    def rate_for(self, s: float) -> float:
        """A rate that runs at speed s (log / s, signed): any rate when smooth, else the fastest declared speed not
        faster than |s| (callers ask only for |s| >= slowest)."""
        if self.speeds is None:
            return max(-1.0, min(1.0, s))
        r = self.speeds[0][1]
        for sp, rt in self.speeds:
            if sp <= abs(s) + 1e-9:
                r = rt
        return math.copysign(r, s)

    def text(self) -> str:
        if self.speeds is None:
            return "any speed"
        sp = ", ".join(f"x{math.exp(s):.2f}/s" for s, _ in self.speeds)
        return f"speeds {sp}; shortest move x{math.exp(self.shortest):.2f}"


def caps_of(impl) -> Caps:
    """The plugin's optional declaration (class or instance attributes): speeds = ((times per second, rate), ...),
    shortest_move = times. Missing or unusable: any speed."""
    sp = getattr(impl, "speeds", None)
    try:
        out = tuple(sorted((math.log(float(t)), abs(float(r))) for t, r in sp)) if sp else None
        if out is not None and (not out or any(s <= 0 or not 0 < r <= 1 for s, r in out)):
            out = None
    except (TypeError, ValueError):
        out = None
    try:
        sh = math.log(float(getattr(impl, "shortest_move", 1.0) or 1.0))
    except (TypeError, ValueError):
        sh = 0.0
    return Caps(out, max(0.0, sh))


def theil_sen(t: np.ndarray, y: np.ndarray) -> float:
    """The median of all pairwise slopes (Theil-Sen), per second."""
    if len(t) < 3:
        return 0.0
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 1e-6
    return float(np.median((y[j] - y[i])[ok] / dt[ok])) if ok.any() else 0.0


class StickyZoom:
    """One lock's sticky zoom state. step() -> the rate to send (0.0 = stop), or None = leave the zoom alone."""

    def __init__(self, caps: Caps, margin_pct: float):
        self.caps = caps
        self.set_margin(margin_pct)
        self.samples: deque[tuple[float, float]] = deque()  # (frame t, ln(size px / zoom x))
        self.ref: float | None = None        # ln(size px) to hold
        self.state = "waiting"                # waiting | holding | drift | move | held: <why>
        self.rate = 0.0                       # what we last asked for
        self.move: dict | None = None        # a whole move: {t0, T, target, dir}
        self.last_move = (-1e9, 0)           # (when the last whole move ended, its direction)
        self.no_sample_until = 0.0
        self.new_ref = False                  # a reference was just taken (the caller logs it)
        self.med = None
        self.ret = False                      # a return after a zoom-out is pending (to ref)
        self.ret_x0: float | None = None      # no size before the zoom-out: return to this zoom (ref from the first window)

    def set_margin(self, pct: float) -> None:
        self.margin_pct = max(0.0, float(pct))
        self.m = math.log(1.0 + self.margin_pct / 100.0)

    def rereference(self) -> None:
        """The size from the next full window is the new reference (switched on, new lock, stick released); a pending
        return is dropped (the operator chose a new zoom)."""
        self.ref = None
        self.samples.clear()
        self.ret, self.ret_x0 = False, None

    def begin_return(self, now: float, x: float | None, holding: bool) -> None:
        """The zoom-out starts opening the zoom: come back in afterwards. holding: sticky zoom is on (its reference, if
        it has one, is the target and is kept). Called once per zoom-out (not again while a return is pending)."""
        if self.ret:
            return
        self.ret = True
        if holding and self.ref is not None:
            return
        self._window(now)
        if self.med is not None and x:
            self.ref, self.ret_x0 = self.med + math.log(x), None
        else:
            self.ref, self.ret_x0 = None, x

    def unsure(self) -> None:
        """The follow did not accept this picture's box while a return is pending: the lock is not steady, the window
        starts again (the reference stays)."""
        if self.ret:
            self.samples.clear()

    def _ret_done(self, holding: bool) -> None:
        self.ret, self.ret_x0 = False, None
        if not holding:
            self.ref = None  # sticky zoom off: a one-time return, nothing held afterwards

    def clear_samples(self) -> None:
        """The lock came back after re-finding: its box may be another part of the target; keep the reference."""
        self.samples.clear()

    def add(self, ft: float, size_px: float, x: float) -> None:
        if ft < self.no_sample_until or size_px <= 0 or x <= 0:
            return
        self.samples.append((ft, math.log(size_px) - math.log(x)))

    def _window(self, now: float) -> bool:
        while self.samples and self.samples[0][0] < now - WINDOW_S:
            self.samples.popleft()
        full = len(self.samples) >= MIN_SAMPLES and self.samples[-1][0] - self.samples[0][0] >= WINDOW_S * 0.8
        self.med = float(np.median([s for _, s in self.samples])) if self.samples else None
        return full

    def _out(self, rate: float, state: str) -> float | None:
        """The rate to send now: a change of ours, or a held rate re-sent; None when we never moved (leave it)."""
        was = self.rate
        self.rate, self.state = rate, state
        if rate == 0.0 and was == 0.0:
            return None
        return rate

    def hold(self, why: str) -> float | None:
        """Something else decides (stick, re-finding, fault, range end): stop if we were moving."""
        if self.move is not None:
            self.last_move = (self.move["t_now"], self.move["dir"])
            self.no_sample_until = self.move["t_now"] + SETTLE_S
            self.move = None
        return self._out(0.0, f"held: {why}")

    def forget_motion(self) -> None:
        """The stick took the zoom over (its rate replaced ours): we are no longer moving it."""
        self.move = None
        self.rate = 0.0

    def step(self, now: float, x: float | None, min_x: float | None, max_x: float | None,
             holding: bool = True) -> float | None:
        """holding: sticky zoom is on; off, only a pending return acts."""
        self.new_ref = False
        if x is None:
            return self.hold("zoom not known")
        full = self._window(now)
        if self.move is not None:  # a whole move runs to its end, whatever the window says
            mv = self.move
            mv["t_now"] = now
            lx = math.log(x)
            done = now - mv["t0"] >= mv["T"] or (lx - mv["target"]) * mv["dir"] >= 0 \
                or (mv["dir"] > 0 and max_x is not None and x >= max_x * 0.999) \
                or (mv["dir"] < 0 and min_x is not None and x <= min_x * 1.001)
            if not done:
                return self._out(mv["rate"], "return" if mv.get("ret") else "move")
            self.last_move = (now, mv["dir"])
            self.no_sample_until = now + SETTLE_S
            self.move = None
            if mv.get("ret"):
                self._ret_done(holding)
            return self._out(0.0, "holding" if holding else "off")
        if not holding and not self.ret:
            return self._out(0.0, "off")
        if not full:
            return self._out(0.0, "waiting" if self.ref is None or self.ret else "holding")
        if self.ret:
            if self.ref is None:  # no size before the zoom-out: back to the zoom then
                self.ref = self.med + math.log(self.ret_x0)
            return self._return(now, x, max_x, holding)
        if self.ref is None:
            self.ref = self.med + math.log(x)
            self.new_ref = True
            return self._out(0.0, "holding")
        e = self.ref - self.med - math.log(x)  # ln(wanted zoom / zoom now)
        d = 1 if e > 0 else -1
        if (d > 0 and max_x is not None and x >= max_x * 0.999) or (d < 0 and min_x is not None and x <= min_x * 1.001):
            return self._out(0.0, "held: end of the zoom range")
        beyond = max(0.0, abs(e) - self.m)
        s = d * min(MAX_SPEED, beyond / TAU_S)  # the wanted speed, log / s
        c = self.caps
        if beyond > 0 and (c.smooth or abs(s) >= c.slowest):
            return self._out(c.rate_for(s), "drift")
        if not c.smooth and abs(e) >= max(self.m, c.shortest) and beyond > 0:
            t_last, d_last = self.last_move
            if now - t_last >= MIN_GAP_S and not (d != d_last and now - t_last < NO_REVERSE_S):
                ts = np.array([t for t, _ in self.samples])
                slope = theil_sen(ts - ts[0], np.array([v for _, v in self.samples]))
                past = self.m / 2 if slope * d < 0 else 0.0  # the size drifts the way that made the error: aim past
                delta = d * max(abs(e) + past, c.shortest)
                if max_x is not None and d > 0:
                    delta = min(delta, math.log(max_x / x))
                if min_x is not None and d < 0:
                    delta = max(delta, math.log(min_x / x))
                sp, rt = c.speeds[0]
                self.move = {"t0": now, "t_now": now, "T": abs(delta) / sp, "target": math.log(x) + delta, "dir": d,
                             "rate": d * rt, "delta": delta}
                return self._out(d * rt, "move")
        return self._out(0.0, "holding")

    def _return(self, now: float, x: float, max_x: float | None, holding: bool) -> float | None:
        """The lock is steady: one move in to the reference (only in: a target now bigger is left as it is)."""
        e = self.ref - self.med - math.log(x)
        c = self.caps
        if max_x is not None:
            e = min(e, math.log(max_x / x))
        if e <= max(c.shortest, 1e-3):  # nothing worth a move: done
            self._ret_done(holding)
            return self._out(0.0, "holding" if holding else "off")
        sp, rt = (min(MAX_SPEED, e / TAU_S), min(MAX_SPEED, e / TAU_S)) if c.smooth else c.speeds[0]
        self.move = {"t0": now, "t_now": now, "T": e / sp, "target": math.log(x) + e, "dir": 1, "rate": rt,
                     "delta": e, "ret": True}
        return self._out(rt, "return")

    def view(self, x: float | None, h: int) -> dict:
        """For the page / the recording: the reference and the size now as % of the picture height."""
        ref = 100 * math.exp(self.ref) / h if self.ref is not None else None
        size = 100 * math.exp(self.med + math.log(x)) / h if self.med is not None and x else None
        return {"state": self.state, "ref_pct": ref, "size_pct": size, "rate": self.rate,
                "margin_pct": self.margin_pct}
