"""Offline rig: a simulated track-target screen in a room, a simulated head,
and a camera that sees the scene from the head's pose. No hardware.

    SimScene    the world (room texture + a dark "laptop screen" with the
                red dot, an identical decoy crossing it, an occluder panel);
                `truth(t)` = where everything is (ground truth for the bench)
    SimHead     HeadDriver in two kinds: live (readings while it moves, slow start)
                and rest-only (commands act LAT_S late, reports only at rest)
    SimCamera   FrameSource at 30 fps, renders the view at the head's pose
                (and at the sim zoom's magnification, if it has one)
    SimZoom     a zoom with the plugin interface (rate / stop / status): the
                picture scales about its centre by x; x is what status() reports

Motion mirrors the track-target page's `wander` + `decoy` + `occluder`
modes (same idea, not the same numbers: the page runs in CSS px on another
screen). Used by the tests and by `SMART_TRACKER_SIM=1 ./smart-tracker start`.
"""

from __future__ import annotations

import bisect
import math
import threading
import time
from collections import deque

import cv2
import numpy as np

from .camera import FrameSource
from .head import Fault, HeadDriver, Limits, Moved, Where, never
from .head_kit import DeadReckoning, Ladder, Linear, link_down_fault, lost_fault, measured_move, poll_rest, timed_move

HFOV, VFOV = 63.6, 36.4          # same as the web source
IMG_W, IMG_H = 640, 360
KX, KY = IMG_W / HFOV, IMG_H / VFOV  # image px per degree


def _dot(img, c, r, ring=(255, 255, 255)):
    x, y = int(round(c[0])), int(round(c[1]))
    cv2.circle(img, (x, y), r + max(2, r // 6), ring, max(2, r // 6), cv2.LINE_AA)
    cv2.circle(img, (x, y), r, (45, 45, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), max(2, r // 9), (255, 255, 255), -1, cv2.LINE_AA)


class SimScene:
    """World px = image px at zoom 1 (KX/KY px per degree). The camera at
    pan/tilt offset (0, 0) looks at the screen's centre."""

    def __init__(self, seed: int = 42, speed: float = 0.2, decoy: bool = False, occluder: bool = False,
                 decoy_amp: float = 0.35, decoy_period_s: float = 6.0, occlude_s: float = 1.0,
                 occlude_every_s: float = 6.0, dot_r: int = 11, screen=(400, 250), still: bool = False,
                 world=(2560, 1440), oval_s: float = 0.0, blank: bool = False, texture: bool = False):
        self.blank = blank  # True: a featureless grey room, no screen (calibration's reject path)
        self.texture = texture  # True: fine detail all over the room (what calibration aims at)
        self.seed, self.speed, self.decoy, self.occluder = seed, speed, decoy, occluder
        self.decoy_amp, self.decoy_period_s = decoy_amp, decoy_period_s
        self.occlude_s, self.occlude_every_s = occlude_s, occlude_every_s
        self.dot_r, self.still = dot_r, still
        self.WW, self.WH = world
        self.sw, self.sh = screen
        self.sx0, self.sy0 = (self.WW - self.sw) // 2, (self.WH - self.sh) // 2
        self.bg = self._room()
        # oval_s > 0: a train-like oval lap of that period instead of the wander walk
        self._walk = self._oval_track(oval_s, 600.0) if oval_s else self._wander_track(seed, 600.0)

    # -- static world --------------------------------------------------------
    def _room(self) -> np.ndarray:
        if self.blank:
            return np.full((self.WH, self.WW, 3), 128, np.uint8)
        rng = np.random.default_rng(7)
        # smooth blobs + edges: something for phase correlation and SAM to chew on
        small = rng.integers(40, 200, (self.WH // 80, self.WW // 80, 3), dtype=np.uint8)
        img = cv2.resize(small, (self.WW, self.WH), interpolation=cv2.INTER_CUBIC)
        for _ in range(140):
            x, y = int(rng.integers(0, self.WW)), int(rng.integers(0, self.WH))
            col = tuple(int(v) for v in rng.integers(30, 230, 3))
            if rng.random() < 0.5:
                cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(20, 160))), col, -1)
            else:
                cv2.circle(img, (x, y), int(rng.integers(10, 70)), col, -1)
        if self.texture:  # a finely detailed room (shelves, posters ...): corners everywhere
            for _ in range(6000):
                x, y = int(rng.integers(0, self.WW)), int(rng.integers(0, self.WH))
                col = tuple(int(v) for v in rng.integers(20, 240, 3))
                cv2.rectangle(img, (x, y), (x + int(rng.integers(4, 24)), y + int(rng.integers(4, 24))), col, -1)
            for _ in range(30000):  # finer detail: still something to follow when zoomed in
                x, y = int(rng.integers(0, self.WW)), int(rng.integers(0, self.WH))
                col = tuple(int(v) for v in rng.integers(20, 240, 3))
                cv2.rectangle(img, (x, y), (x + int(rng.integers(1, 4)), y + int(rng.integers(1, 4))), col, -1)
        img = cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
        # laptop: bezel + near-black screen with a faint grid
        b = 14
        cv2.rectangle(img, (self.sx0 - b, self.sy0 - b), (self.sx0 + self.sw + b, self.sy0 + self.sh + b), (40, 40, 40), -1)
        scr = np.full((self.sh, self.sw, 3), 5, np.uint8)
        scr[::14, :] = 12
        scr[:, ::14] = 12
        img[self.sy0:self.sy0 + self.sh, self.sx0:self.sx0 + self.sw] = scr
        return img

    # -- motion ----------------------------------------------------------------
    def _wander_track(self, seed: int, dur_s: float) -> np.ndarray:
        """Precomputed smooth random walk in screen fractions at 100 Hz (deterministic per seed)."""
        rng = np.random.default_rng(seed)
        n = int(dur_s * 100)
        out = np.zeros((n, 2))
        x, y, hd, v, vt, turn, end, t = 0.5, 0.5, rng.random() * 2 * math.pi, 0.0, 0.6, 0.0, 0.0, 0.0
        m = 0.12
        for i in range(n):
            if t >= end:
                r = rng.random()
                if r < 0.12:
                    vt, turn, end = 0.0, 0.0, t + 0.5 + rng.random() * 1.5
                elif r < 0.24:
                    hd += math.pi; vt = 0.3 + rng.random() * 0.7; turn = (rng.random() - 0.5) * 2
                    end = t + 0.4 + rng.random() * 1.6
                else:
                    vt = 0.15 + rng.random() * 0.85; turn = (rng.random() - 0.5) * 3
                    end = t + 0.5 + rng.random() * 2.0
            hd += turn * 0.01
            dv = vt - v
            lim = (6 if dv < 0 else 2.5) * 0.01
            v += max(-lim, min(lim, dv))
            sp = 0 if self.still else v * self.speed
            nx, ny = x + math.cos(hd) * sp * 0.01, y + math.sin(hd) * sp * 0.01 * self.sw / self.sh
            if nx < m or nx > 1 - m:
                hd = math.pi - hd; nx = min(1 - m, max(m, nx))
            if ny < m or ny > 1 - m:
                hd = -hd; ny = min(1 - m, max(m, ny))
            x, y = nx, ny
            out[i] = (x, y)
            t += 0.01
        return out

    @staticmethod
    def _oval_track(period_s: float, dur_s: float) -> np.ndarray:
        a = 2 * math.pi * np.arange(int(dur_s * 100)) / 100 / period_s
        return np.stack([0.5 + 0.42 * np.cos(a), 0.5 + 0.3 * np.sin(a)], axis=1)

    def _screen_to_world(self, fx, fy):
        return self.sx0 + fx * self.sw, self.sy0 + fy * self.sh

    def truth(self, t: float) -> dict:
        """World positions at run time t: target, decoy (or None), hidden, occluder rect, crossings so far."""
        i = min(len(self._walk) - 1, max(0, int(t * 100)))
        fx, fy = self._walk[i]
        tgt = self._screen_to_world(fx, fy)
        dec = None
        k_cross = 0
        if self.decoy:
            w = 2 * math.pi / self.decoy_period_s
            a = 0.7 + 2 * math.pi * 0.38 * t / (self.decoy_period_s / 2)  # new angle every crossing
            off = self.decoy_amp * math.cos(w * t)  # t = 0: as far apart as it gets; crossings at P/4 + k P/2
            dfx = min(0.97, max(0.03, fx + off * math.cos(a)))
            dfy = min(0.97, max(0.03, fy + off * math.sin(a) * self.sw / self.sh))
            dec = self._screen_to_world(dfx, dfy)
            k_cross = int((t + self.decoy_period_s / 4) / (self.decoy_period_s / 2))
        hidden, occ = False, None
        if self.occluder and t >= self.occlude_every_s:
            k = int(t / self.occlude_every_s)
            t0 = k * self.occlude_every_s
            if t - t0 < self.occlude_s:
                hidden = True
                j = min(len(self._walk) - 1, int(t0 * 100))
                ox, oy = self._screen_to_world(*self._walk[j])
                s = 2.6 * self.dot_r
                occ = (ox - s, oy - s, ox + s, oy + s)
        return {"t": t, "target": tgt, "decoy": dec, "hidden": hidden, "occ": occ, "crossings": k_cross}

    # -- rendering -------------------------------------------------------------
    def view_origin(self, pan_off: float, tilt_off: float, size: tuple[int, int] = (IMG_W, IMG_H)) -> tuple[float, float]:
        """World coords of the image's top-left for a camera pan/tilt offset (deg; pan + = right, tilt + = up)."""
        cx = self.WW / 2 + pan_off * KX
        cy = self.WH / 2 - tilt_off * KY
        return cx - size[0] / 2, cy - size[1] / 2

    def render(self, t: float, pan_off: float = 0.0, tilt_off: float = 0.0, zoom: float = 1.0,
               size: tuple[int, int] = (IMG_W, IMG_H)) -> tuple[np.ndarray, dict]:
        """Camera frame (`size` = (w, h) px, the same px per degree at any size) + ground truth in
        IMAGE coords. zoom > 1: the picture scales about its centre by `zoom` (the world crop shrinks
        by 1/zoom and is resized to the frame)."""
        W_, H_ = size
        if zoom != 1.0:
            return self._render_zoom(t, pan_off, tilt_off, zoom, size)
        if self.blank:
            return self.bg[:H_, :W_].copy(), {**self.truth(t), "target": None, "decoy": None,
                                              "origin": (0, 0), "zoom": 1.0}
        ox, oy = self.view_origin(pan_off, tilt_off, size)
        x0, y0 = int(round(ox)), int(round(oy))
        x0 = max(0, min(self.WW - W_, x0))
        y0 = max(0, min(self.WH - H_, y0))
        img = self.bg[y0:y0 + H_, x0:x0 + W_].copy()
        tr = self.truth(t)
        to_img = lambda p: (p[0] - x0, p[1] - y0) if p is not None else None  # noqa: E731
        if tr["decoy"] is not None:
            _dot(img, to_img(tr["decoy"]), self.dot_r)
        if not tr["hidden"]:
            _dot(img, to_img(tr["target"]), self.dot_r)
        if tr["occ"] is not None:
            a, b, c, d = tr["occ"]
            cv2.rectangle(img, (int(a - x0), int(b - y0)), (int(c - x0), int(d - y0)), (48, 48, 48), -1)
            cv2.rectangle(img, (int(a - x0), int(b - y0)), (int(c - x0), int(d - y0)), (90, 90, 90), 2)
        gt = {**tr, "target": to_img(tr["target"]), "decoy": to_img(tr["decoy"]), "origin": (x0, y0), "zoom": 1.0}
        return img, gt

    def render_pinhole(self, t: float, pan_off: float = 0.0, tilt_off: float = 0.0,
                       zoom: float = 1.0, size: tuple[int, int] = (IMG_W, IMG_H)) -> tuple[np.ndarray, dict]:
        """A true pinhole camera turning about its centre (pan about the vertical, then tilt), the
        room a plane facing the camera at (0, 0): x ~ K R^T Kw^-1 X (Hartley & Zisserman). Focal
        lengths KX / KY * 180 / pi px at zoom 1, times zoom. The flat `render` shifts the picture
        linearly instead, which is not what a real camera does at the picture's edges."""
        fx, fy = KX * 180 / math.pi, KY * 180 / math.pi
        Kw = np.array([[fx, 0, self.WW / 2], [0, fy, self.WH / 2], [0, 0, 1.0]])
        Kc = np.array([[fx * zoom, 0, size[0] / 2], [0, fy * zoom, size[1] / 2], [0, 0, 1.0]])
        a, b = math.radians(pan_off), math.radians(tilt_off)
        Rp = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        Rt = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        R = Rp @ Rt
        H = Kw @ R @ np.linalg.inv(Kc)  # camera px -> room px
        tr = self.truth(t)
        world = self.bg
        if not self.blank and (tr["decoy"] is not None or not tr["hidden"] or tr["occ"] is not None):
            world = self.bg.copy()
            if tr["decoy"] is not None:
                _dot(world, tr["decoy"], self.dot_r)
            if not tr["hidden"]:
                _dot(world, tr["target"], self.dot_r)
        img = cv2.warpPerspective(world, H, tuple(size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        Hi = np.linalg.inv(H)

        def to_img(p):
            if p is None:
                return None
            q = Hi @ np.array([p[0], p[1], 1.0])
            return (q[0] / q[2], q[1] / q[2])
        return img, {**tr, "target": to_img(tr["target"]), "decoy": to_img(tr["decoy"]), "origin": (0, 0), "zoom": zoom}

    def _render_zoom(self, t: float, pan_off: float, tilt_off: float, z: float,
                     size: tuple[int, int] = (IMG_W, IMG_H)) -> tuple[np.ndarray, dict]:
        """The zoom-1 picture's central 1/z, drawn at full size (world px -> image px x z)."""
        cx = self.WW / 2 + pan_off * KX
        cy = self.WH / 2 - tilt_off * KY
        cw, ch = size[0] / z, size[1] / z
        x0 = max(0.0, min(self.WW - cw, cx - cw / 2))
        y0 = max(0.0, min(self.WH - ch, cy - ch / 2))
        tr = self.truth(t)
        if self.blank:
            return self.bg[:size[1], :size[0]].copy(), {**tr, "target": None, "decoy": None, "origin": (x0, y0), "zoom": z}
        # world crop with a margin, the dynamic things drawn on it in world px, then warped
        xa, ya = int(math.floor(x0)), int(math.floor(y0))
        xb, yb = min(self.WW, int(math.ceil(x0 + cw)) + 1), min(self.WH, int(math.ceil(y0 + ch)) + 1)
        crop = self.bg[ya:yb, xa:xb].copy()
        loc = lambda p: (p[0] - xa, p[1] - ya) if p is not None else None  # noqa: E731
        if tr["decoy"] is not None:
            _dot(crop, loc(tr["decoy"]), self.dot_r)
        if not tr["hidden"]:
            _dot(crop, loc(tr["target"]), self.dot_r)
        if tr["occ"] is not None:
            a, b, c, d = tr["occ"]
            cv2.rectangle(crop, (int(a - xa), int(b - ya)), (int(c - xa), int(d - ya)), (48, 48, 48), -1)
            cv2.rectangle(crop, (int(a - xa), int(b - ya)), (int(c - xa), int(d - ya)), (90, 90, 90), 2)
        M = np.float32([[z, 0, -(x0 - xa) * z], [0, z, -(y0 - ya) * z]])
        img = cv2.warpAffine(crop, M, tuple(size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        to_img = lambda p: ((p[0] - x0) * z, (p[1] - y0) * z) if p is not None else None  # noqa: E731
        gt = {**tr, "target": to_img(tr["target"]), "decoy": to_img(tr["decoy"]), "origin": (x0, y0), "zoom": z}
        return img, gt


# The rest-only kind's speed steps (ladder=True): distinct speed settings measured on a real head with steps,
# deg/s, slowest first.
LADDER_SPEEDS = ((0.35, 1.28, 3.33, 5.1, 8.81, 19.33, 24.16), (0.33, 0.52, 1.95, 2.6, 3.91))
# Its moves by an amount (move_by, timed: it reports only at rest): with a time asked, at most MOVE_MAX_S at one
# speed, re-sent every TAKE_RESEND_S; without, the fastest speed not above JOG_DPS, re-sent every JOG_RESEND_S
MOVE_MAX_S, TAKE_RESEND_S = 2.0, 0.04
JOG_DPS, JOG_RESEND_S = (20.0, 4.0), 0.08
# The live kind (SimHead(), the default; the one every suite and the program's simulator use) stands in for the
# edelkrone HeadONE pair, joined, with the numbers measured on that head. Per axis
# (pan, tilt):
#   LIVE_MAX_DPS: the driver's speed scale, deg/s per unit of stick (smart_tracker/head_plugins/edelkrone.py MAX_DPS,
#     measured 2026-11-29: 32.3 deg/s per unit of stick); LIVE_GAIN_DPS: what the head really turns per unit of
#     stick, so it runs slightly faster than the driver asks;
#   LIVE_DEAD_S / LIVE_TAU_S: a command reaching the head acts after a dead time, then through a first-order lag
#     towards the new speed; LIVE_STOP_DEAD_S / LIVE_STOP_TAU_S: the same for a full stop (both axes 0), much
#     shorter. These and LIVE_GAIN_DPS: a model fitted on 2026-12-05 to recorded step responses of the head (the
#     commands sent and the head's readings, logged together while it was driven);
#   LIVE_LINK_S: a command written to the link -> the head has it (timed 2026-12-05);
#   LIVE_REPORT_S: its readings while it moves, 5.95 new poses a second (counted in the head link's log while the
#     tracker drove the head, 2026-12-05); LIVE_REST_REPORT_S at rest (the driver's poll_position, edelkrone.py
#     POSE_POLL_S); LIVE_READ_AGE_S: a reading shows the angle this long before it arrives (the link's 1.9 ms +
#     the head's 6 ms pan / 12 ms tilt, timed on the link, 2026-12-05);
#   LIVE_PICTURE_S: the picture shows the head's angle this late (pan 0.14, tilt 0.105 s). Not measured directly:
#     chosen so that the calibration, run against a simulation of this head with these camera delays, gives what it
#     measured on the real head and camera (a Panasonic over Wi-Fi) at the venue on 2026-12-05;
#     LIVE_DEFAULT_DELAY_S, the head's default picture delay (Limits.picture_delay_s, used until a calibration):
#     the picture delay that venue calibration measured on the real head (its shift, 0.115 s).
# Its move_by: the proportional loop on its readings (smart_tracker/head_kit.py measured_move) with the edelkrone
# driver's constants (edelkrone.py MOVE_GAIN, MOVE_TOL_DEG, MOVE_STALL_S, MOVE_STALL_EPS_DEG; REST_AFTER_S). Not
# modelled: the driver's one-call-at-a-time pacing (this sim is its own driver; a command acts as it is sent).
LIVE_MAX_DPS = (32.0, 32.0)
LIVE_GAIN_DPS = (32.46, 32.24)
LIVE_LINK_S = 0.0014
LIVE_DEAD_S, LIVE_TAU_S = (0.030, 0.0475), (0.0043, 0.0557)
LIVE_STOP_DEAD_S, LIVE_STOP_TAU_S = (0.0096, 0.0042), (0.0051, 0.0172)
LIVE_REPORT_S, LIVE_REST_REPORT_S = 1 / 5.95, 0.25
LIVE_READ_AGE_S = (0.0019 + 0.006, 0.0019 + 0.012)
LIVE_PICTURE_S = (0.14, 0.105)
LIVE_DEFAULT_DELAY_S = 0.115
LIVE_REST_AFTER_S = 0.3  # pose() (at rest) this long after the last motion
LIVE_GAIN, LIVE_TOL_DEG, LIVE_STALL_S, LIVE_STALL_EPS_DEG = 0.8, 0.3, 1.5, 0.05


class SimHead(HeadDriver):
    """The simulated head, in two kinds (pan offset + = camera right; pose() in the telemetry convention, pan
    grows to the camera's LEFT):
      live (the default, standing in for the edelkrone, LIVE_*): continuous speeds, reports its angle while it
        moves (where_now() MEASURED, its readings), each axis's dead time and lag, the picture LIVE_PICTURE_S late;
      rest-only (live=False; a head silent while moving, for the tests that need one): joystick
        value * max rate applied LAT_S later, pose() only at rest and where_now() ESTIMATED from the last rest pose
        and the commanded rates (smart_tracker/head.py DeadReckoning), not the sim's truth; ladder=True gives it
        discrete speeds (LADDER_SPEEDS)."""

    name = "sim"
    label = "Simulated head"
    # the rest-only kind's (the live kind sets its own in __init__: LIVE_MAX_DPS, LIVE_DEFAULT_DELAY_S)
    max_pan_dps = 24.2
    max_tilt_dps = 3.9
    LAT_S = 0.3
    level_tilt: float | None = None
    speeds: tuple[tuple[float, ...], tuple[float, ...]] | None = None  # ladder=True: its speed steps (deg/s)
    # the test switches (set from outside; the app sees them as one `fault`)
    bridged: str | None = None
    link_down: str | None = None
    lost: str | None = None
    # pose tilt the controller's moves stay inside: the simulated room's height (the head itself has no tilt limit)
    tilt_range = (5.0, 51.0)

    def __init__(self, saved: dict | None = None, log=print, pan0: float = 180.0, tilt0: float = 28.0,
                 ladder: bool = False, live: bool = True):
        super().__init__(saved, log)
        self.pan0, self.tilt0 = pan0, tilt0
        # live: reports its angle while it moves, the edelkrone's dynamics (see LIVE_*), continuous speeds;
        # else it reports only at rest and its commands act LAT_S late
        self.live = live
        self.ladder = ladder and not self.live  # True: discrete speeds (LADDER_SPEEDS), rest-only kind only
        if self.ladder:
            self.speeds = LADDER_SPEEDS
        if self.live:
            self.max_pan_dps, self.max_tilt_dps = LIVE_MAX_DPS
            self.LAT_S = LIVE_DEFAULT_DELAY_S
        self._v = [0.0, 0.0]        # live: the speed each axis turns at now (deg/s)
        # live: per axis, the commands scheduled (time in force, time sent, rate deg/s, full stop?), the one in force first
        self._q: list[list[tuple[float, float, float, bool]]] = [[(0.0, 0.0, 0.0, True)], [(0.0, 0.0, 0.0, True)]]
        self._hist: deque[tuple[float, float, float]] = deque(maxlen=128)  # live: its readings (t, pan, tilt)
        self._offs: deque[tuple[float, float, float]] = deque(maxlen=400)  # live: (t, off pan, off tilt), the camera's
        self._report_t = 0.0
        self._reported: Where | None = None  # last_reported() of the rest-only kind: its newest rest pose
        self.off = [0.0, 0.0]       # true camera offset (deg)
        self._cmd = (0.0, 0.0)      # commanded rate (deg/s)
        self._cmd_t = 0.0
        self._sched: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self._moved_t = 0.0
        self._lock = threading.Lock()
        self._est = DeadReckoning()  # where_now() of the rest-only kind: worked out from the rest pose
        self.calls = 0
        self._t = time.time()
        threading.Thread(target=self._run, daemon=True, name="simhead").start()

    def _send(self, now: float, rate: tuple[float, float]) -> None:
        """A command (deg/s per axis, as the driver asked it) goes out now. Caller holds the lock. Live: each axis
        takes it LIVE_LINK_S + its dead time later (a full stop's own, shorter one), a command sent later winning
        over an earlier one not yet in force (a stop overtaking a start); rest-only: LAT_S later."""
        if not self.live:
            self._sched.append((now + self.LAT_S, *rate))
            return
        full = rate == (0.0, 0.0)
        for k in (0, 1):
            te = now + LIVE_LINK_S + (LIVE_STOP_DEAD_S if full else LIVE_DEAD_S)[k]
            q = self._q[k]
            q[:] = [q[0]] + [e for e in q[1:] if not (e[1] < now and e[0] >= te)]
            bisect.insort(q, (te, now, rate[k], full))

    def joystick(self, pan: float, tilt: float) -> None:
        if self.bridged is not None or self.link_down is not None or self.lost is not None:
            return
        with self._lock:
            self.calls += 1
            self._cmd = self._speed_map().to_rate(max(-1, min(1, pan)), max(-1, min(1, tilt)))
            self._cmd_t = time.time()
            self._send(self._cmd_t, self._cmd)
            self._est.rate(time.time(), *self._cmd)

    def stop(self) -> None:
        with self._lock:
            self._cmd = (0.0, 0.0)
            self._send(time.time(), (0.0, 0.0))
            self._est.rate(time.time(), 0.0, 0.0)

    def _run(self) -> None:
        while True:
            time.sleep(0.005)
            now = time.time()
            with self._lock:
                if self._cmd != (0.0, 0.0) and now - self._cmd_t > 0.5:  # driver watchdog
                    self._cmd = (0.0, 0.0)
                    self._send(now, (0.0, 0.0))
                    self._est.rate(now, 0.0, 0.0)
                dt = now - self._t
                self._t = now
                if self.live:
                    want = []
                    for q in self._q:
                        while len(q) > 1 and q[1][0] <= now:
                            q.pop(0)
                        want.append((q[0][2], q[0][3]))
                    v0 = list(self._v)
                    pr, tr = self._motors((want[0], want[1]), dt)
                    self.off[0] += 0.5 * (v0[0] + pr) * dt
                    self.off[1] += 0.5 * (v0[1] + tr) * dt
                else:
                    while len(self._sched) > 1 and self._sched[1][0] <= now:
                        self._sched.pop(0)
                    _, pr, tr = self._sched[0]
                    self.off[0] += pr * dt
                    self.off[1] = max(-23.0, min(23.0, self.off[1] + tr * dt))
                if pr or tr:
                    self._moved_t = now
                if self.live:
                    self._offs.append((now, self.off[0], self.off[1]))
                    moving = abs(pr) > 1e-3 or abs(tr) > 1e-3 or self._cmd != (0.0, 0.0)
                    if now - self._report_t >= (LIVE_REPORT_S if moving else LIVE_REST_REPORT_S):
                        self._report_t = now
                        p, t = self._off_at(now - LIVE_READ_AGE_S[0])[0], self._off_at(now - LIVE_READ_AGE_S[1])[1]
                        self._hist.append((now, (self.pan0 - p) % 360, self.tilt0 + t))

    def _motors(self, want: tuple[tuple[float, bool], tuple[float, bool]], dt: float) -> tuple[float, float]:
        """live: each axis's speed after dt (deg/s), from want = per axis (the rate in force as the driver asked it,
        a full stop?): a first-order lag of LIVE_TAU_S (a full stop's LIVE_STOP_TAU_S) towards that rate times the
        head's own gain (LIVE_GAIN_DPS / LIVE_MAX_DPS). Caller holds the lock."""
        for k in (0, 1):
            rate, full = want[k]
            target = rate * LIVE_GAIN_DPS[k] / LIVE_MAX_DPS[k]
            a = 1.0 - math.exp(-dt / (LIVE_STOP_TAU_S if full else LIVE_TAU_S)[k])
            v = self._v[k] + (target - self._v[k]) * a
            self._v[k] = 0.0 if target == 0.0 and abs(v) < 1e-6 else v
        return self._v[0], self._v[1]

    def _off_at(self, t: float) -> list[float]:
        """live: the camera offset (deg) the head had at time t (the newest one recorded at or before it)."""
        h = list(self._offs)
        if not h:
            return list(self.off)
        i = bisect.bisect_right([r[0] for r in h], t)
        return list(h[max(0, i - 1)][1:])

    def view_off(self) -> list[float]:
        """The camera offset the picture shows now: live, each axis's angle LIVE_PICTURE_S ago (the picture delay);
        else its angle now (its commands act LAT_S late instead)."""
        if not self.live:
            return list(self.off)
        now = time.time()
        return [self._off_at(now - LIVE_PICTURE_S[0])[0], self._off_at(now - LIVE_PICTURE_S[1])[1]]

    def _speed_map(self):
        return Ladder(*self.speeds) if self.speeds is not None else Linear(self.max_pan_dps, self.max_tilt_dps)

    @property
    def limits(self) -> Limits:
        m = self._speed_map()
        return Limits(m.top, m.bottom, self.tilt_range, self.level_tilt, self.LAT_S,
                      (None, None) if self.live else (m.top[0] * MOVE_MAX_S, m.top[1] * MOVE_MAX_S))

    def drive(self, pan_dps: float, tilt_dps: float, *, ceiling: bool = False) -> None:
        self.joystick(*self._speed_map().to_stick(pan_dps, tilt_dps, nearest=not ceiling))

    def stick_scale(self, max_dps: float) -> tuple[float, float]:
        return self._speed_map().stick_scale(max_dps)

    def move_by(self, pan_deg: float = 0.0, tilt_deg: float = 0.0, *, take_s: float | None = None,
                cancel=never, via=None) -> Moved:
        if self.live:  # it reports its angle while it moves: the loop on its readings (take_s not used)
            return measured_move(self, pan_deg, tilt_deg, cancel=cancel, via=via, rest=self.pose, gain=LIVE_GAIN,
                                 tol_deg=LIVE_TOL_DEG, stall_s=LIVE_STALL_S, stall_eps_deg=LIVE_STALL_EPS_DEG)
        return timed_move(self, pan_deg, tilt_deg, take_s=take_s, cancel=cancel, via=via, speeds=self._speed_map(),
                          rest=self.pose, free_dps=JOG_DPS, max_s=MOVE_MAX_S, take_resend_s=TAKE_RESEND_S,
                          free_resend_s=JOG_RESEND_S)

    def air_rate(self) -> tuple[float, float]:
        return self._cmd

    @property
    def fault(self) -> Fault | None:
        """The test switches (lost, bridged, link_down attributes), as one fault."""
        if self.lost is not None:
            return lost_fault(self.lost)
        if self.bridged is not None:
            return Fault("refusing", "BRIDGED", self.bridged, plain="the head needs to be switched off and on again",
                         until="until then", advice="power-cycle the head, then restart the server",
                         said="motion locked out, power-cycle the head", word="needs restart",
                         hint="Switch it off and on again.")
        if self.link_down is not None:
            return link_down_fault(self.link_down)
        return None

    def describe(self) -> str:
        return "Simulated head (reports while moving)" if self.live else "Simulated head (reports at rest)"

    def where_now(self, at: float | None = None) -> Where | None:
        """Live: MEASURED, its newest reading (at `at`: between the two readings around it, never past the newest).
        Otherwise ESTIMATED, as a head silent while moving does it: the last rest pose (pose(), this class's own or a
        subclass's) + the commanded rates since. None while the link is down or lost."""
        if self.link_down is not None or self.lost is not None:
            return None
        if self.live:
            h = list(self._hist)
            if not h:
                return None
            if at is None or at >= h[-1][0]:
                return Where(h[-1][1], h[-1][2], h[-1][0], True)
            i = bisect.bisect_right([r[0] for r in h], at)
            if i == 0:
                return Where(h[0][1], h[0][2], h[0][0], True)
            (ta, pa, qa), (tb, pb, qb) = h[i - 1], h[i]
            k = (at - ta) / (tb - ta) if tb > ta else 1.0
            return Where((pa + k * (((pb - pa + 180.0) % 360.0) - 180.0)) % 360.0, qa + k * (qb - qa), at, True)
        now = time.time()
        p = self.pose()
        if p is not None:
            self._est.rest(now, *p)
        t = now if at is None else min(at, now)
        w = self._est.at(t)
        return None if w is None else Where(w[0], w[1], t, False)

    def last_reported(self) -> Where | None:
        """Live (or a subclass whose where_now() is measured): its newest reading. Rest-only: its newest rest pose
        (from before a move while it moves)."""
        n = self.where_now()
        if n is not None and n.measured:
            return n
        if self.live:
            return None
        p = self.pose()
        if p is not None:
            self._reported = Where(p[0], p[1], time.time(), True)
        return self._reported

    def wait_rest(self, timeout: float, cancel=never) -> Where | None:
        p = poll_rest(self.pose, timeout, cancel)
        return None if p is None else Where(p[0], p[1], time.time(), True)

    def pose(self) -> tuple[float, float] | None:
        if self.link_down is not None or self.lost is not None:  # like a real head with its link down / unplugged
            return None
        if self.live:  # at rest: nothing commanded, still for LIVE_REST_AFTER_S; its newest reading
            if self._cmd != (0.0, 0.0) or time.time() - self._moved_t < LIVE_REST_AFTER_S or not self._hist:
                return None
            return self._hist[-1][1], self._hist[-1][2]
        if self._cmd != (0.0, 0.0) or time.time() - self._moved_t < 0.25:
            return None
        return (self.pan0 - self.off[0]) % 360, self.tilt0 + self.off[1]

    def status(self) -> dict:
        p = self.pose()
        return {"driver": self.name, "moving": self._cmd != (0.0, 0.0), "alive": True,
                "telemetry": {"pan_deg": round(p[0], 1), "tilt_deg": round(p[1], 1), "t": time.time()} if p else {},
                "offset_deg": [round(v, 2) for v in self.off]}


class LongReadingHead(SimHead):
    """Reports some of its moves 20 % larger than they were: upward tilt moves (`up`) and/or turns to
    the camera's left (`left`). The calibration's way out and way back then disagree on that axis, as
    on a real head's up/down runs of 2026-11-27, while the picture (direction, delay) is the sim's own.
    In the program: SMART_TRACKER_SIM_TILT_UP_LONG=1 (up) and/or SMART_TRACKER_SIM_PAN_LEFT_LONG=1 (left)."""

    LONG = 0.20

    def __init__(self, *a, up: bool = True, left: bool = False, **kw):
        self.up, self.left = up, left
        self._seen, self._extra = None, [0.0, 0.0]
        super().__init__(*a, **kw)

    def pose(self):
        p = super().pose()
        if p is None:
            return None
        if self._seen is not None:
            if self.left and self.off[0] < self._seen[0]:
                self._extra[0] += self.LONG * (self.off[0] - self._seen[0])
            if self.up and self.off[1] > self._seen[1]:
                self._extra[1] += self.LONG * (self.off[1] - self._seen[1])
        self._seen = list(self.off)
        return ((p[0] - self._extra[0]) % 360 if self.left else p[0]), p[1] + self._extra[1]


def long_reading_head(up: bool, left: bool) -> LongReadingHead:
    """The program's test head that reads some moves long (SMART_TRACKER_SIM_TILT_UP_LONG / _PAN_LEFT_LONG):
    with speed steps when it is the rest-only kind."""
    return LongReadingHead(ladder=True, up=up, left=left)


class TiltUpLongHead(LongReadingHead):
    """Reports its tilt moves UP 20 % larger than they were (down as they were), as a real head's runs of
    2026-11-27 17:04 / 17:05: up/down's repeats disagree, sideways repeats well (the scale is rough)."""


class SimZoom:
    """A camera zoom with the plugin interface (smart_tracker/zoom.py): rate(v) in -1..1 changes the
    magnification exponentially (`oct_per_s` doublings per second at |v| = 1, like a real
    zoom's even feel), stop(), status() -> {"x", "min_x", "max_x"}. Like the real bridge it
    stops by itself when rate() is not re-sent for `silence_s`. `x_true()` = the magnification
    the picture has now (what SimCamera renders); status() reports it `status_lag_s` late."""

    name = "Sim zoom"

    def __init__(self, x0: float = 1.0, min_x: float = 1.0, max_x: float = 10.0, oct_per_s: float = 1.0,
                 silence_s: float = 0.4, status_lag_s: float = 0.0):
        self.min_x, self.max_x, self.k = min_x, max_x, oct_per_s * math.log(2)
        self.silence_s, self.status_lag_s = silence_s, status_lag_s
        self._x, self._v, self._t, self._cmd_t = float(x0), 0.0, time.time(), 0.0
        self._lock = threading.Lock()
        self._hist: list[tuple[float, float]] = [(self._t, self._x)]
        self.rate_calls = self.stop_calls = 0
        self.fail = False  # True: status() raises (a dead plugin), rate()/stop() too

    def _adv(self, now: float) -> None:
        v = self._v if now - self._cmd_t <= self.silence_s else 0.0
        if v:
            self._x = min(self.max_x, max(self.min_x, self._x * math.exp(self.k * v * (now - self._t))))
        if not v:
            self._v = 0.0
        self._t = now
        self._hist.append((now, self._x))
        if len(self._hist) > 400:
            del self._hist[:200]

    def x_true(self) -> float:
        with self._lock:
            self._adv(time.time())
            return self._x

    def set_x(self, x: float) -> None:  # tests: put the lens somewhere (the hand on a fixed zoom)
        with self._lock:
            self._adv(time.time())
            self._x = min(self.max_x, max(self.min_x, x))

    def rate(self, v: float) -> None:
        if self.fail:
            raise ConnectionError("sim zoom: not answering")
        with self._lock:
            self._adv(time.time())
            self._v, self._cmd_t = max(-1.0, min(1.0, float(v))), time.time()
            self.rate_calls += 1

    def stop(self) -> None:
        if self.fail:
            raise ConnectionError("sim zoom: not answering")
        with self._lock:
            self._adv(time.time())
            self._v = 0.0
            self.stop_calls += 1

    def status(self) -> dict:
        if self.fail:
            raise ConnectionError("sim zoom: not answering")
        with self._lock:
            now = time.time()
            self._adv(now)
            x = self._x
            if self.status_lag_s:
                old = [h for h in self._hist if h[0] <= now - self.status_lag_s]
                x = old[-1][1] if old else self._hist[0][1]
            return {"x": x, "min_x": self.min_x, "max_x": self.max_x}

    @property
    def moving(self) -> bool:
        return self._v != 0.0 and time.time() - self._cmd_t <= self.silence_s


class SimCamera(FrameSource):
    source = "sim"
    hfov_deg = HFOV
    vfov_deg = VFOV

    @property
    def f_px(self) -> tuple[float, float]:
        """The sim's true focal lengths at zoom 1 (px): it renders KX / KY px per degree at the centre."""
        return KX * 180 / math.pi, KY * 180 / math.pi

    def __init__(self, scene: SimScene, head: SimHead, fps: int = 30, zoom: SimZoom | None = None,
                 pinhole: bool = False, lag_s: float = 0.0, noise_sd: float = 0.0,
                 size: tuple[int, int] = (IMG_W, IMG_H)):
        super().__init__(IMG_W, IMG_H, fps)
        self.scene, self.head, self.zoom = scene, head, zoom
        # the size of the pictures it hands over (w, h), the same px per degree at any size; it may
        # differ from the size it starts with and change while it runs (tests: a phone held upright,
        # a 4:3 phone, a phone turned), as the phone input's pictures do
        self.out_size = tuple(size)
        self.pinhole = pinhole  # True: SimScene.render_pinhole (a true rotation), else the flat render
        self.lag_s = lag_s      # > 0: the picture follows the head through a first-order lag (smoothing,
        #                         like a phone's stabilisation), on top of the head's LAT_S
        self.noise_sd = noise_sd  # > 0: sensor noise, grey levels (sd), new every frame
        self.t0 = time.time()
        self.gt: dict = {}

    def start(self) -> None:
        self._stop.clear()
        self.t0 = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name="simcam")
        self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def view(self) -> dict:
        g = self.gt
        r = lambda p: [round(float(p[0])), round(float(p[1]))] if p is not None else None  # noqa: E731
        return {**super().view(), "sim": {"target": r(g.get("target")), "decoy": r(g.get("decoy")),
                                          "hidden": g.get("hidden"), "t": round(g.get("t", 0.0), 2),
                                          "head_offset_deg": [round(v, 1) for v in self.head.off]}}

    def _run(self) -> None:
        nxt = time.time()
        seen, seen_t = list(self.head.off), time.time()
        while not self._stop.is_set():
            nxt += 1 / self.fps
            z = self.zoom.x_true() if self.zoom is not None else 1.0
            now = time.time()
            off = self.head.view_off() if hasattr(self.head, "view_off") else list(self.head.off)
            if self.lag_s > 0:
                k = 1 - math.exp(-(now - seen_t) / self.lag_s)
                seen = [s + (o - s) * k for s, o in zip(seen, off)]
            else:
                seen = off
            seen_t = now
            render = self.scene.render_pinhole if self.pinhole else self.scene.render
            img, gt = render(now - self.t0, *seen, zoom=z, size=self.out_size)
            self.gt = gt
            if self.noise_sd > 0:
                img = np.clip(img + np.random.normal(0.0, self.noise_sd, img.shape), 0, 255).astype(np.uint8)
            self._publish(img)
            time.sleep(max(0.0, nxt - time.time()))
