"""Manual control from a gamepad's RIGHT STICK (browser Gamepad API -> POST /stick).

The page sends the raw stick (standard mapping axes[2], axes[3]: x right = +1,
y DOWN = +1) ~20 Hz while it is off centre; the left stick is zoom (Spike.zoom_stick). Here:

    pan  = shape(x)    camera right = +   (HeadDriver contract)
    tilt = shape(-y)   stick up = camera up   (invertY: shape(y), stick up = camera down)

invertY is toggled by the pad's View button (page -> POST /invert_y)
and persisted in settings.json (SETTINGS_PATH):
read at startup, rewritten on every toggle, applied from the next message.

`shape` = per-axis deadzone, rescaled so the edge of the deadzone is 0 and
full deflection is 1; the driver turns |value| into a speed (its own curve: speed
steps, or proportional). The stick's top speed, per axis (settings.json stickMaxPanDps and
stickMaxTiltDps, deg/s; 0 = the head's own top): each axis's value is multiplied by the head's
stick_scale() for that axis's cap, so full stick reaches that speed (the head's own top on an axis
where it is lower; with speed steps the fastest step not above it) and a small push keeps the curve's
shape. A full diagonal gives each axis its own cap (20 / 10: 20 deg/s pan and 10 tilt at once).
Re-read from settings.json when the file changes (looked at no more than every RELOAD_S, on stick
messages); one log line per value that changes. Only the stick: the held arrow keys (drive_at) keep
KEY_SPEED_DPS.
Every motion goes through HeadDriver.joystick() (the held
arrow keys: drive()), so the driver's own safeties (its fault refusing motion, its
0.5 s watchdog, whatever its radio needs) all apply. On top of that:

- released (both axes in the deadzone) -> head.stop() at once;
- DEADMAN: no stick message for DEADMAN_S while driving -> head.stop()
  (tab hidden, pad asleep/disconnected, page closed, Wi-Fi gone);
- manual wins: the first off-centre message cancels any running goal
  (centre / track / search / jog); on release the head just stops;
- cable window: the pan from the rest pose at take-over (wait_rest(0)), followed
  with the head's own where_now() while it moves (measured, or worked out by
  its driver); pan further than `pan_limit` from the cable reference is dropped.

Driver-agnostic: uses joystick(), drive(), stop(), where_now(), wait_rest(), fault only.
Self-test (fake head, no hardware): python -m smart_tracker.stick
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable

from .dam_paths import intel

DEADZONE = 0.2     # per axis, raw stick units; resting Xbox sticks read <~0.1
# held arrow keys (the page's POST /stick {"keys": [pan, tilt]}, directions only): the head turns at this
# many deg/s on each axis it is asked to, through Stick.drive_at (the stick's path, below; the head's drive()
# gives its closest speed). An axis that can't go that fast runs at its fastest (HeadDriver.limits, any speed
# cap included), one that can't go that slow at its slowest. SMART_TRACKER_KEY_SPEED_DPS overrides it.
KEY_SPEED_DPS = float(os.environ.get("SMART_TRACKER_KEY_SPEED_DPS") or 19.3)
DEADMAN_S = 0.3    # no message this long while driving -> stop
RESEND_S = 0.1     # joystick() re-sent this often while held (driver watchdog 0.5 s)
TICK_S = 0.02
RELOAD_S = 1.0     # settings.json's stickMaxPanDps / stickMaxTiltDps: its mtime looked at no more often than this
SETTINGS_PATH = Path(__file__).resolve().parent.parent / "settings.json"
# coastFullS / coastMaxS: while the subject is hidden (the lock re-finds), the follow
# predicts (its own Kalman filter) at constant speed for coastFullS, ramps the speed down to 0
# at coastMaxS, then holds; refindGiveUpS: the
# lock gives up ("lost", pad rumble) after re-finding this long (COAST-PLAN.md). Read at start.
# safeZoneMarginDeg: a head that reports its angle while moving (where_now().measured) is
# stopped this many degrees inside each safe-zone edge (smart_tracker/safezone.py; HEAD-WHERE-PLAN.md). Read at start.
# followDelayS: no longer a setting (2026-12-03, CAMERA-DELAY-PLAN.md). How late the picture shows the head's own motion
# belongs to the camera: each camera keeps its own on each head in smart-tracker.json (./smart-tracker camera set NAME
# followDelayS VALUE; ./smart-tracker cameras shows it; smart_tracker/engine.py section "state file"). Still in
# settings.json: ignored, one "[track]" line at tracking start says so (CAMERA_DELAY_KEYS).
# followVersion: the follow. "classic" (the default) = smart_tracker/follow.py; "v3plain" = smart_tracker/follow3.py, an
# experimental follow method, off by default: classic's estimator with the head's angle from the commands sent (on a
# head that keeps them), a delay-aware command and a plain low-pass output. Any other value runs classic, with one
# "[track]" line. Read at every tracking start and again while tracking, within a second of a settings.json change: a
# change switches the follow without dropping the lock, at the next frame the target is seen (the new follow starts
# from the old one's estimate and from the command being sent: smart_tracker/followswitch.py; one "[track] follow
# switched" log line per switch, follow_changes in the run's JSONs, the version per frame in the track and recording
# CSVs). Each follow keeps its own picture delay (classic: the camera's followDelayS, else the calibration's, else the
# head's; v3plain: the calibration's command -> picture delay per axis, on a head that keeps no sent commands classic's).
# followSmooth (v3plain): 0 = tightest centring .. 1 = smoothest; the loop made as if the delay were 1 + followSmooth
# times longer (smart_tracker/follow3.py). Read at the start and again while tracking, like followVersion.
# stickMaxPanDps, stickMaxTiltDps (2026-12-05; one stickMaxDps for both axes before): the right stick's top
# speed per axis, deg/s (the head's own top where lower; 0 = the head's own top). Full stick on an axis reaches that
# axis's, the curve below rescaled; not the arrow keys, the follow, the lock-on, the commands, the calibration or the
# jogs. Read again within RELOAD_S of a settings.json change. A stickMaxDps still in settings.json: ignored, one
# "stick:" log line says so (OLD_STICK_MAX_KEY).
# lockCatchScale (2026-12-05; LOCK-ASSIST-PLAN.md): the crosshair's catch area, in widths and heights of the
# yellow box around it (2 = twice as wide and twice as high, 0.5 = half); when nothing is under the crosshair, RT / Space / Enter
# grab the nearest thing in it: a candidate box overlapping it or an outline found in it (smart_tracker/lockon.py Picker.pick).
# 0 (the default) = the crosshair's point alone; a click always. Read again within RELOAD_S (smart_tracker/controller.py _catch).
# lockLookFor (2026-12-05; VENUE-LOCK-1.md, LOOK-FOR-2.md): the words the candidates are looked for with,
# comma-separated ("face, person, toy car, toy train", the default, or "person, wakeboarder"), in place of the hidden COCO-80 list. Each such thing
# in the picture gets a tracked box with an identity (thin grey, smart_tracker/lockon.py Tracks, on every picture while nothing
# is locked); one is selected (thick white) and RT / Space / Enter lock on to it: with the crosshair in a box that lies
# in another (a face in a person) the inner one, else the outer one nearest the crosshair (lockon.py Tracks.select). A click
# takes anything, outlines included, as ever. "" = COCO-80, the catch area and outlines, as before. Read again within
# RELOAD_S (smart_tracker/controller.py _lock_settings). A word that means a face (face, faces, head, heads, my face ...:
# smart_tracker/faces.py FACE_WORDS) is looked for with YuNet, every other word with YOLO-World. Their boxes
# count at any size; a big box of the COCO-80 list is taken for background (smart_tracker/lockon.py candidates).
# lockMinConf (2026-12-29): how sure the detector must be (its score, 0..1) for a box to count, the same for every
# word of lockLookFor except the face words (faces have YuNet's own limit, smart_tracker/faces.py) and for the COCO-80
# list: a box scoring this or more in two pictures running can be locked on to;
# after that half of it keeps the box (smart_tracker/lockon.py Tracks). Lower finds more, also more wrong things. The detector
# itself gives nothing under 0.05 (smart_tracker/detector.py), so lower values act as 0.05. Outside 0..1: the default. Read again
# within RELOAD_S (smart_tracker/controller.py _lock_settings).
# lockOutlineFallback (2026-12-05): with lockLookFor set and nothing selected, RT / Space / Enter take the outline
# at the crosshair (dashed white box, smart_tracker/controller.py _lock_pick); a selected track always wins. false (the default)
# = refused instead. No effect without lockLookFor. Read again within RELOAD_S.
# followDeadZonePan, followDeadZoneTilt (2026-12-06): the follow's framing dead zone per axis, as a fraction of
# the picture (0.03 = 3 % of its width, 0.05 = 5 % of its height, the values until now): no position correction while
# the target is that close to the centre. 0 = none; kept to 0..0.25. Used by both follows. Read at the start and again
# while tracking, like followSmooth.
# followSpeedDeadZonePan, followSpeedDeadZoneTilt (2026-12-06): the follow's soft velocity dead zone per axis, as
# a fraction of the picture per second (the defaults are the values until now: 0.8 / 63.6 of the width and 0.3 / 36.4
# of the height per second): a target moving slower than that is not chased. 0 = none; kept to 0..0.25. Used by both
# follows, also by their estimator's occluder cue (smart_tracker/follow.py VIS_VMIN_K).
# zoomOutOn (2026-12-06, EXPERIMENT, IDEA-zoomout.md; smart_tracker/zoomout.py): while locked, the zoom opens when the follow is
# unsure where the target is; once the lock is steady it comes back in to the target's size in the picture before it
# opened (smart_tracker/stickyzoom.py, the return), with sticky zoom on to sticky zoom's own reference. Read at each lock's start.
# stickyZoomOn, stickyZoomMarginPct (2026-12-06, EXPERIMENT, STICKY-ZOOM-PLAN.md; smart_tracker/stickyzoom.py): while locked the zoom
# holds the target's size in the picture. stickyZoomOn: whether it is on (the page's Settings switch, the Z key and the pad's RB
# toggle it while running and write it here; a change here switches it too). stickyZoomMarginPct: how far the size may drift from the reference before the zoom acts,
# in percent (20 = 20 % bigger or smaller). Both read again within RELOAD_S (smart_tracker/controller.py _sticky_settings).
# lockModel (2026-12-14; smart_tracker/lockmodel.py): the lock's model, "heavy" (DAM4SAM on SAM 2.1 tiny: best with
# obstructions, uses more of the Mac) or "light" (EdgeTAM: easier on the Mac, best in clear conditions). The default
# is "heavy", on an Intel Mac "light"; not in the file = not chosen yet: the page asks at the first start (or
# ./smart-tracker lock-model), which writes it; a change there reloads the lock. Edited here: read at the next start.
# lockPictureSize (the page's Advanced options, "Frame size"): the size the lock's model works at, one that the model has
# on this Mac (lockmodel.py sizes(): light 768 or 512, else 512); 0 = its default, anything else counts as 0 with a log
# line. Written with lockModel; a change on the page reloads the lock. Edited here: read at the next start.
# maxPictureRate (the page's Advanced options, "Pictures per second": lockmodel.py rates(); smart_tracker/controller.py): while a
# lock runs, the picture loop works on at most this many pictures a second (the lock's carry, the follow's input, the
# recording, the page's picture); 0 = every picture the camera delivers (for tests; not offered). Not while nothing is
# locked (the candidates need every picture). Read again within RELOAD_S.
DEFAULT_SETTINGS = {"invertY": False, "showGrid": False, "coastFullS": 2.0, "coastMaxS": 3.0, "refindGiveUpS": 10.0,
                    "safeZoneMarginDeg": 0.0, "stickMaxPanDps": 20.0, "stickMaxTiltDps": 10.0, "followVersion": "classic",
                    "followSmooth": 0.25, "lockCatchScale": 0.0,
                    "lockLookFor": "face, person, toy car, toy train", "lockMinConf": 0.1, "lockOutlineFallback": False,
                    "followDeadZonePan": 0.03, "followDeadZoneTilt": 0.05,
                    "followSpeedDeadZonePan": 0.8 / 63.6, "followSpeedDeadZoneTilt": 0.3 / 36.4,
                    "zoomOutOn": True, "stickyZoomOn": False, "stickyZoomMarginPct": 30.0,
                    "lockModel": "light" if intel() else "heavy", "lockPictureSize": 0, "maxPictureRate": 30.0}
MAX_VALUE = {"lockMinConf": 1.0}  # number settings with a highest value: above it the default
# the follow's picture delay: the camera's, no longer a setting (above); kept in the camera file per head
CAMERA_DELAY_KEYS = ("followDelayS",)
# the stick's one max speed for both axes, before stickMaxPanDps / stickMaxTiltDps (above): ignored where still set
OLD_STICK_MAX_KEY = "stickMaxDps"
STICK_MAX_KEYS = (("pan", "stickMaxPanDps"), ("tilt", "stickMaxTiltDps"))


def _ok(default, v) -> bool:
    if isinstance(default, bool) or isinstance(v, bool):
        return isinstance(default, bool) and isinstance(v, bool)
    if isinstance(default, float):
        return isinstance(v, (int, float)) and v >= 0
    return isinstance(v, type(default))


def load_settings(path: Path | None) -> dict:
    """settings.json merged over DEFAULT_SETTINGS; missing / unreadable file = defaults."""
    out = dict(DEFAULT_SETTINGS)
    if path is None:
        return out
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return out
    if isinstance(data, dict):
        out.update({k: type(out[k])(v) for k, v in data.items()
                    if k in DEFAULT_SETTINGS and _ok(out[k], v) and not (k in MAX_VALUE and v > MAX_VALUE[k])})
        out["followVersion"] = data.get("followVersion", out["followVersion"])  # as it is: the follow names a wrong one
    return out


def save_settings(path: Path, settings: dict) -> None:
    """Atomic rewrite (tmp + rename) so a crash never leaves half a file."""
    path = Path(path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings, indent=2) + "\n")
    os.replace(tmp, path)


def shape(v: float, dz: float = DEADZONE) -> float:
    """Raw axis -> -1..1 with a deadzone: |v| <= dz -> 0, then linear to 1."""
    a = abs(v)
    if a <= dz:
        return 0.0
    return (1.0 if v > 0 else -1.0) * min(1.0, (a - dz) / (1.0 - dz))


def key_speeds(head, pan_dir: float, tilt_dir: float, dps: float | None = None) -> tuple[float, float]:
    """Held arrow keys (directions: pan right +, tilt up +; invert Y does not apply: up is up) -> the speed
    (deg/s) for each asked axis: KEY_SPEED_DPS within the head's slowest and fastest (HeadDriver.limits), so
    an axis asked to move never gets 0. The head's drive() then gives its closest speed to it."""
    dps = KEY_SPEED_DPS if dps is None else dps
    lim = head.limits
    sg = lambda v: (v > 0) - (v < 0)  # noqa: E731
    v = [min(max(dps, lim.min_dps[k]), lim.max_dps[k]) for k in (0, 1)]
    return (sg(pan_dir) * v[0]) if pan_dir else 0.0, (sg(tilt_dir) * v[1]) if tilt_dir else 0.0


def map_stick(x: float, y: float, invert_y: bool = False) -> tuple[float, float]:
    """Gamepad API right stick (y down = +) -> HeadDriver joystick (pan right +, tilt up +).
    invert_y: stick up = camera down (flight-style)."""
    return shape(x), shape(y if invert_y else -y)


class Stick:
    def __init__(self, head, *, on_take: Callable[[], None], on_end: Callable[[], None],
                 refuse: Callable[[], str | None], cable: Callable[[float], float] | None = None,
                 pan_limit: float = 160.0, log: Callable[[str], None] = print,
                 deadman_s: float = DEADMAN_S, settings_path: Path | None = None):
        self.head, self.on_take, self.on_end, self.refuse = head, on_take, on_end, refuse
        self.cable, self.pan_limit, self.log, self.deadman_s = cable, pan_limit, log, deadman_s
        self.settings_path = settings_path
        self.settings = load_settings(settings_path)
        self._old_key = False      # settings.json still has OLD_STICK_MAX_KEY (said once)
        self._note_old_key()
        self._cfg_t, self._cfg_m = time.time(), self._mtime()
        self._lock = threading.RLock()
        self.active = False
        self.want = (0.0, 0.0)     # mapped (pan, tilt) the user asks for (stick values; deg/s for the keys)
        self._speeds = False       # True: want is deg/s (held arrow keys, head.drive), else stick values
        self.raw = (0.0, 0.0)
        self._msg_t = 0.0
        self._sent = (0.0, 0.0)    # what joystick() last got (after the cable veto)
        self._sent_t = 0.0
        self._off: float | None = None  # cable offset (camera-right deg), None = unknown
        self._off_t = 0.0                # the time _off is up to date for
        self._refused: str | None = None
        self._ignored = False      # a lock started with the stick held: ignored until at rest (ignore_until_rest)
        self._cable_note = ""
        self.stops: dict[str, int] = {"released": 0, "deadman": 0}
        self.last_end: str | None = None
        self._closed = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="stick").start()

    # -- input -----------------------------------------------------------------
    def update(self, x: float, y: float) -> dict:
        x, y = max(-1.0, min(1.0, float(x))), max(-1.0, min(1.0, float(y)))
        with self._lock:
            pan, tilt = map_stick(x, y, self.invert_y)
            kp, kt = self._scale()
            pan, tilt = pan * kp, tilt * kt
            self.raw = (x, y)
            self._speeds = False
            return self._take(pan, tilt)

    def drive_at(self, pan_dps: float, tilt_dps: float) -> dict:
        """A speed in deg/s (held arrow keys: key_speeds), sent with the head's drive(): no dead zone, no
        invert Y; otherwise the stick's path (refusals, manual wins, release, deadman, cable window)."""
        with self._lock:
            self.raw = (0.0, 0.0)
            self._speeds = True
            return self._take(float(pan_dps), float(tilt_dps))

    def _take(self, pan: float, tilt: float) -> dict:
        with self._lock:
            self._msg_t = time.time()
            if self._ignored:  # the stick held through a lock-on press: nothing until it is back at rest
                if pan == 0.0 and tilt == 0.0:
                    self._ignored = False
                    self.log("stick: released - it takes over again")
                return self.view()
            if pan == 0.0 and tilt == 0.0:
                if self.active:
                    self._end("released")
                return self.view()
            why = self.refuse()
            if why is not None:
                if self.active:
                    self._end(f"refused: {why}")
                if self._refused != why:
                    self._refused = why
                    self.log(f"stick ignored: {why}")
                return self.view()
            self._refused = None
            if not self.active:
                self.on_take()  # cancels any goal (and calls halt(): we are not active yet)
                self.active = True
                self._anchor()
                self.log("stick: manual control (goal cancelled, release = stop)")
            self.want = (pan, tilt)
            self._drive(time.time(), force=True)
            return self.view()

    # -- the stick's top speed per axis (settings.json stickMaxPanDps, stickMaxTiltDps) --
    def _mtime(self) -> int | None:
        try:
            return os.stat(self.settings_path).st_mtime_ns if self.settings_path is not None else None
        except OSError:
            return None

    def _note_old_key(self) -> None:
        """One log line when settings.json has (again) the old one-for-both stickMaxDps: it is not applied."""
        try:
            raw = json.loads(Path(self.settings_path).read_text()) if self.settings_path is not None else None
        except (OSError, ValueError):
            raw = None
        old = isinstance(raw, dict) and OLD_STICK_MAX_KEY in raw
        if old and not self._old_key:
            self.log(f"stick: settings.json {OLD_STICK_MAX_KEY} ignored: the stick's max speed is per axis now "
                     f"({', '.join(k for _, k in STICK_MAX_KEYS)})")
        self._old_key = old

    def max_dps(self) -> tuple[float, float]:
        """(stickMaxPanDps, stickMaxTiltDps) in force: settings.json read again when its mtime changed (looked at no
        more often than every RELOAD_S); one log line per value that changes."""
        now = time.time()
        if self.settings_path is not None and now - self._cfg_t >= RELOAD_S:
            self._cfg_t = now
            m = self._mtime()
            if m != self._cfg_m:
                self._cfg_m = m
                got = load_settings(self.settings_path)
                for axis, key in STICK_MAX_KEYS:
                    old, new = self.settings[key], got[key]
                    if new != old:
                        self.settings[key] = new
                        said = lambda v: f"{v:g} deg/s" if v > 0 else "off (the head's own top)"  # noqa: E731
                        self.log(f"stick: max {axis} speed {said(new)} (settings.json {key}, was {said(old)})")
                self._note_old_key()
        return tuple(self.settings[key] for _, key in STICK_MAX_KEYS)

    def _scale(self) -> tuple[float, float]:
        """Per axis: the head's stick_scale for that axis's cap (its other axis unused); 1.0 where the cap is off."""
        return tuple(1.0 if cap <= 0 else self.head.stick_scale(cap)[k] for k, cap in enumerate(self.max_dps()))

    @property
    def invert_y(self) -> bool:
        return bool(self.settings["invertY"])

    def toggle_invert_y(self, via: str = "") -> bool:
        """Flip invertY, persist it, log it. Takes effect on the next /stick message."""
        with self._lock:
            self.settings["invertY"] = not self.invert_y
            note = ""
            if self.settings_path is not None:
                try:
                    save_settings(self.settings_path, self.settings)
                except OSError as e:
                    note = f" (NOT saved: {e})"
            self.log(f"stick: invertY {'on' if self.invert_y else 'off'}{f' ({via})' if via else ''}{note}")
            return self.invert_y

    def close(self) -> None:
        """The controller this stick belongs to ends: stop driving, end the thread."""
        self.halt()
        self._closed.set()

    def ignore_until_rest(self, on: bool = True) -> None:
        """A lock-on press while the stick was deflected: the stick is ignored (no drive, no take-over, so no unlock)
        until a message at rest; after that it takes over as ever. off: as ever at once (that lock ended)."""
        with self._lock:
            self._ignored = on

    def halt(self) -> None:
        """Somebody else took the head (STOP button, a new command, bridge):
        end manual control without waiting for the user to let go."""
        with self._lock:
            self._ignored = False
            if self.active:
                self._end("taken over")

    # -- internals -------------------------------------------------------------
    def _end(self, why: str) -> None:
        self.active = False
        self.want = (0.0, 0.0)
        self._sent = (0.0, 0.0)
        key = "deadman" if why.startswith("deadman") else "released" if why == "released" else None
        if key:
            self.stops[key] += 1
        self.last_end = why
        try:
            self.head.stop()
        finally:
            self.log(f"stick: stop ({why})")
            self.on_end()

    def _anchor(self) -> None:
        if self.cable is None:
            return
        p = self.head.wait_rest(0)
        if p is not None:
            self._off, self._off_t = self.cable(p[0]), time.time()

    def _follow_cable(self, now: float) -> None:
        """_off follows the head's pan since _off_t: the head's own answers to "where were you then, and
        now?" (where_now; measured, or worked out by its driver; nothing worked out here)."""
        a, b = self.head.where_now(self._off_t), self.head.where_now(now)
        if a is None or b is None:
            return  # unknown for now: brought up to date once the head can say
        self._off -= ((b[0] - a[0] + 180.0) % 360.0) - 180.0  # camera-right deg (the pose pan grows to the LEFT)
        self._off_t = now

    def _drive(self, now: float, force: bool = False) -> None:
        pan, tilt = self.want
        if self._off is not None:
            self._follow_cable(now)
            if (pan > 0 and self._off >= self.pan_limit) or (pan < 0 and self._off <= -self.pan_limit):
                note = "right" if pan > 0 else "left"
                if self._cable_note != note:
                    self._cable_note = note
                    self.log(f"stick: CABLE WINDOW, pan {note} dropped (est {self._off:+.0f} deg of "
                             f"+-{self.pan_limit:.0f} from the cable reference)")
                pan = 0.0
            elif pan:
                self._cable_note = ""
        if pan == 0.0 and tilt == 0.0:
            if self._sent != (0.0, 0.0):
                self.head.stop()
            self._sent, self._sent_t = (0.0, 0.0), now
            return
        if force or (pan, tilt) != self._sent or now - self._sent_t >= RESEND_S:
            if self._speeds:
                self.head.drive(pan, tilt)
            else:
                self.head.joystick(pan, tilt)
            self._sent, self._sent_t = (pan, tilt), now

    def _loop(self) -> None:
        while not self._closed.is_set():
            time.sleep(TICK_S)
            with self._lock:
                now = time.time()
                if not self.active:
                    continue
                if now - self._msg_t > self.deadman_s:
                    self._end(f"deadman: no stick message for {int((now - self._msg_t) * 1000)} ms")
                    continue
                f = self.head.fault
                if f is not None and f.kind == "refusing":  # the head refuses motion (e.g. its link is down)
                    self._end(f.label)
                    continue
                if self._off is None:
                    self._anchor()
                self._drive(now)

    def view(self) -> dict:
        return {"active": self.active, "raw": [round(v, 2) for v in self.raw],
                "pan": round(self.want[0], 2), "tilt": round(self.want[1], 2),
                "sent": [round(v, 2) for v in self._sent],
                "msg_age_ms": int((time.time() - self._msg_t) * 1000) if self._msg_t else None,
                "cable_off": round(self._off, 1) if self._off is not None else None,
                "stops": dict(self.stops), "last_end": self.last_end, "invert_y": self.invert_y,
                "deadzone": DEADZONE, "deadman_ms": int(self.deadman_s * 1000),
                "max_dps": [self.settings[key] for _, key in STICK_MAX_KEYS]}


# -- self-test: python -m smart_tracker.stick ------------------------------------------
def _selftest() -> None:
    from .head import Where
    from .head_kit import DeadReckoning

    class FakeHead:
        fault = None

        def __init__(self):
            self.calls: list = []
            self.rest = (100.0, 25.0)
            self.rate = 0.0
            self.est = DeadReckoning()  # where_now() worked out from the rest pose, as a head silent while moving does it

        def joystick(self, pan, tilt):
            self.calls.append(("j", round(pan, 3), round(tilt, 3)))
            self.rate = 20.0 * pan
            self.est.rate(time.time(), self.rate, 0.0)

        def stop(self):
            self.calls.append(("stop",))
            self.rate = 0.0
            self.est.rate(time.time(), 0.0, 0.0)

        def air_rate(self):
            return self.rate, 0.0

        def stick_scale(self, max_dps):  # no top speed of its own: the stick's max speed leaves it as it is
            return 1.0, 1.0

        def wait_rest(self, timeout, cancel=None):
            return None if self.rate else self.rest

        def where_now(self, at=None):
            if self.wait_rest(0) is not None:
                self.est.rest(time.time(), *self.rest)
            t = time.time() if at is None else min(at, time.time())
            w = self.est.at(t)
            return Where(*w, t, False) if w else None

    # mapping + deadzone
    assert shape(0.0) == 0 and shape(0.19) == 0 and shape(-0.2) == 0
    assert abs(shape(0.6) - 0.5) < 1e-9 and shape(1.0) == 1.0 and shape(-1.0) == -1.0
    assert map_stick(1.0, 0.0) == (1.0, 0.0)           # right -> camera right
    assert map_stick(0.0, -1.0) == (0.0, 1.0)          # stick up (y = -1) -> camera up
    assert map_stick(0.0, 1.0) == (0.0, -1.0)
    assert map_stick(0.1, -0.15) == (0.0, 0.0)         # drift stays put
    assert map_stick(0.0, -1.0, invert_y=True) == (0.0, -1.0)  # inverted: stick up -> camera down
    assert map_stick(1.0, 1.0, invert_y=True) == (1.0, 1.0)    # pan unaffected
    print("mapping/deadzone/invertY ok")

    h = FakeHead()
    ev: list[str] = []
    st = {"refuse": None}
    s = Stick(h, on_take=lambda: ev.append("take"), on_end=lambda: ev.append("end"),
              refuse=lambda: st["refuse"], cable=lambda p: 0.0, pan_limit=10.0, log=lambda m: ev.append(m))
    s.update(0.1, 0.1)
    assert not s.active and not h.calls, "deadzone input must not move or take over"
    s.update(0.6, 0.0)
    assert s.active and ev[0] == "take" and h.calls[-1] == ("j", 0.5, 0.0), (ev, h.calls)
    print("goal cancel on take-over ok")
    s.update(0.0, 0.05)
    assert not s.active and h.calls[-1] == ("stop",) and s.stops["released"] == 1
    print("release -> stop ok")
    # held: re-sent ~every RESEND_S, then deadman
    s.update(0.0, -1.0)
    n0 = len(h.calls)
    t0 = time.time()
    while s.active and time.time() - t0 < 1.0:
        time.sleep(0.005)
    dt = time.time() - t0
    assert not s.active and h.calls[-1] == ("stop",) and s.stops["deadman"] == 1, h.calls
    assert DEADMAN_S <= dt <= DEADMAN_S + 0.06, dt
    resends = [c for c in h.calls[n0:] if c[0] == "j"]
    assert 2 <= len(resends) <= 3 and all(c == ("j", 0.0, 1.0) for c in resends), resends
    print(f"deadman stop after {dt * 1000:.0f} ms, {len(resends)} re-sends while held ok")
    # cable window: 20 deg/s right, limit 10 deg -> pan dropped after ~0.5 s
    t0 = time.time()
    while time.time() - t0 < 0.8:
        s.update(1.0, 0.0)
        time.sleep(0.05)
    assert any("CABLE WINDOW" in e for e in ev), ev
    assert h.calls[-1] == ("stop",) or h.calls[-1][1] == 0.0, h.calls[-3:]
    s.update(-1.0, 0.0)  # back the other way is allowed
    assert h.calls[-1] == ("j", -1.0, 0.0)
    s.update(0, 0)
    print("cable window ok")
    # refused (e.g. the head refuses motion) -> no motion, logged once
    st["refuse"] = "BRIDGED"
    n0 = len(h.calls)
    for _ in range(5):
        s.update(1.0, 0.0)
    assert not s.active and len(h.calls) == n0 and sum("stick ignored" in e for e in ev) == 1
    st["refuse"] = None
    # bridge while driving -> stop
    s.update(1.0, 0.0)
    from .head_kit import link_down_fault
    h.fault = link_down_fault("test")
    time.sleep(0.06)
    assert not s.active and h.calls[-1] == ("stop",) and ev[-1] == "end" and "stick: stop (LINK DOWN)" in ev, ev[-3:]
    print("refusal + fault-while-driving ok")
    h.fault = None
    s.update(0, 0)
    # invertY: persisted, re-read at startup, applied on the next message
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "settings.json"
        assert load_settings(sp) == DEFAULT_SETTINGS                  # no file = today's behaviour
        sp.write_text("{broken")
        assert load_settings(sp) == DEFAULT_SETTINGS                  # unreadable = defaults
        sp.write_text('{"invertY": "yes", "other": 1, "coastMaxS": -1, "refindGiveUpS": true}')
        assert load_settings(sp) == DEFAULT_SETTINGS                  # wrong type / unknown key / negative ignored
        sp.write_text('{"coastMaxS": 2, "coastFullS": 0.5}')
        got = load_settings(sp)
        assert got["coastMaxS"] == 2.0 and isinstance(got["coastMaxS"], float) and got["coastFullS"] == 0.5
        sp.unlink()
        s2 = Stick(h, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None,
                   log=lambda m: ev.append(m), settings_path=sp)
        assert not s2.invert_y and s2.view()["invert_y"] is False
        s2.update(0.0, -1.0)
        assert h.calls[-1] == ("j", 0.0, 1.0), h.calls[-1]           # up = camera up
        assert s2.toggle_invert_y("View") is True and ev[-1] == "stick: invertY on (View)"
        assert json.loads(sp.read_text()) == {**DEFAULT_SETTINGS, "invertY": True}
        s2.update(0.0, -1.0)                                          # same stick, held: flips at once
        assert h.calls[-1] == ("j", 0.0, -1.0), h.calls[-1]
        s2.update(0, 0)
        s3 = Stick(h, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None,
                   log=lambda m: None, settings_path=sp)
        assert s3.invert_y and s3.view()["invert_y"] is True          # survives a restart
        assert s3.toggle_invert_y() is False and json.loads(sp.read_text()) == DEFAULT_SETTINGS
    print("invertY toggle + persistence ok")
    # held arrow keys: the set speed on each axis within the head's limits, through drive(), the stick's path
    from .head import Limits
    steps = ((0.35, 1.28, 3.33, 5.1, 8.81, 19.33, 24.16), (0.33, 0.52, 1.95, 2.6, 3.91))

    def closest(v, k):  # what a head with these speed steps puts on air for v deg/s (drive(): the closest)
        return 0.0 if not v else (1 if v > 0 else -1) * min(steps[k], key=lambda s: abs(s - abs(v)))

    class Stepped(FakeHead):  # a head with speed steps
        limits = Limits((steps[0][-1], steps[1][-1]), (steps[0][0], steps[1][0]), None, None, 0.3)

        def drive(self, p, t, ceiling=False):
            self.calls.append(("d", p, t))
            self.joystick(closest(p, 0) / 24.16, closest(t, 1) / 3.91)
    lh = Stepped()
    kp, kt = key_speeds(lh, 1, 1, 19.3)
    assert (closest(kp, 0), closest(kt, 1)) == (19.33, 3.91), (kp, kt)
    kp, kt = key_speeds(lh, -1, 0, 0.1)
    assert (closest(kp, 0), closest(kt, 1)) == (-0.35, 0.0), (kp, kt)   # never 0 when asked
    s4 = Stick(lh, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None, log=lambda m: None)
    s4.settings["invertY"] = True
    up = key_speeds(lh, 0, 1, 19.3)
    s4.drive_at(*up)
    assert up[1] > 0 and s4.active and lh.calls[-2] == ("d", 0.0, up[1]), lh.calls[-2:]  # up = up
    s4.update(0, 0)
    assert not s4.active and lh.calls[-1] == ("stop",)
    print("held arrow keys: set speed per axis, invert Y not applied, release stops ok")
    _selftest_max_dps(FakeHead, Stepped, closest)
    print("ALL OK")


def _selftest_max_dps(FakeHead, Stepped, closest) -> None:
    """stickMaxPanDps / stickMaxTiltDps: per axis full stick = that axis's max speed, the curve rescaled, the head's
    own top where lower or 0, the slowest speed kept, the arrow keys not capped, settings.json read again within
    RELOAD_S of a change (one log line per value), and the old stickMaxDps ignored with one log line."""
    import tempfile

    from .head import HeadDriver, Limits

    class Cont(FakeHead):  # continuous: 32 deg/s per unit of stick, slowest 0.001 of it (as measured)
        limits = Limits((32.0, 32.0), (0.032, 0.032), None, None, 0.3)
        stick_scale = HeadDriver.stick_scale  # the interface's default (continuous)

        def joystick(self, pan, tilt):
            self.calls.append(("j", pan, tilt))
            self.rate = 32.0 * pan

    def speeds_of(c):  # deg/s that a continuous head's joystick call puts on air
        return 32.0 * c[1], 32.0 * c[2]

    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "settings.json"
        ev: list[str] = []
        h = Cont()
        s = Stick(h, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None, log=ev.append, settings_path=sp)
        assert (DEFAULT_SETTINGS["stickMaxPanDps"], DEFAULT_SETTINGS["stickMaxTiltDps"]) == (20.0, 10.0)
        assert "stickMaxDps" not in DEFAULT_SETTINGS
        assert s.max_dps() == (20.0, 10.0) and s.view()["max_dps"] == [20.0, 10.0]
        s.update(1.0, -1.0)                                            # full diagonal, right + up
        p, t = speeds_of(h.calls[-1])
        assert abs(p - 20.0) < 1e-9 and abs(t - 10.0) < 1e-9, (p, t)  # each axis its own max speed
        s.update(1.0, 0.0)                                             # full stick, pan only
        assert abs(speeds_of(h.calls[-1])[0] - 20.0) < 1e-9 and speeds_of(h.calls[-1])[1] == 0.0
        s.update(0.0, 1.0)                                             # full stick, tilt only (down)
        assert speeds_of(h.calls[-1])[0] == 0.0 and abs(speeds_of(h.calls[-1])[1] + 10.0) < 1e-9, h.calls[-1]
        s.update(0.6, 0.0)                                             # half the stick's travel
        assert abs(speeds_of(h.calls[-1])[0] - 10.0) < 1e-9            # half the max speed: the curve rescaled
        s.update(0.0, -0.6)
        assert abs(speeds_of(h.calls[-1])[1] - 5.0) < 1e-9             # the same on tilt, its own max
        s.update(0.2016, 0.0)                                          # just past the dead zone: the slow creep
        assert 0.032 <= speeds_of(h.calls[-1])[0] < 0.1, h.calls[-1]
        s.update(0, 0)
        s.settings["stickMaxPanDps"] = 50.0                            # above the head's top: the head's top
        s.update(-1.0, 1.0)
        assert speeds_of(h.calls[-1]) == (-32.0, -10.0), h.calls[-1]  # tilt keeps its own
        s.settings["stickMaxTiltDps"] = 50.0
        s.update(-1.0, 1.0)
        assert speeds_of(h.calls[-1]) == (-32.0, -32.0), h.calls[-1]
        s.settings["stickMaxPanDps"], s.settings["stickMaxTiltDps"] = 0.0, 10.0  # 0 = off on pan: the head's top
        s.update(1.0, -1.0)
        assert speeds_of(h.calls[-1]) == (32.0, 10.0), h.calls[-1]
        s.settings["stickMaxPanDps"], s.settings["stickMaxTiltDps"] = 20.0, 0.0  # 0 = off on tilt
        s.update(1.0, -1.0)
        assert speeds_of(h.calls[-1]) == (20.0, 32.0), h.calls[-1]
        s.settings["stickMaxPanDps"] = s.settings["stickMaxTiltDps"] = 0.01  # under the slowest: the slowest moves
        s.update(1.0, -1.0)
        assert all(abs(v - 0.032) < 1e-9 for v in speeds_of(h.calls[-1])), h.calls[-1]
        s.update(0, 0)
        print("max speed per axis: defaults 20 / 10, full stick = the axis's max, rescaled curve, head top when "
              "lower or 0, slowest kept ok")

        # a head with speed steps: smart_tracker/headtest.py check_stick_scale (on the simulated head) and the driver's own test
        lh = Stepped()
        s2 = Stick(lh, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None, log=lambda m: None)
        # the arrow keys are not capped
        s2.settings["stickMaxPanDps"] = 5.0
        kp, _ = key_speeds(lh, 1, 0, 19.3)
        s2.drive_at(kp, 0.0)
        assert lh.calls[-2] == ("d", kp, 0.0) and closest(kp, 0) == 19.33, lh.calls[-2:]
        s2.update(0, 0)
        print("max speed: the arrow keys not capped ok")

        # live: settings.json read again within RELOAD_S of a change, one log line per change
        s.settings["stickMaxPanDps"], s.settings["stickMaxTiltDps"] = 20.0, 10.0
        sp.write_text(json.dumps({"stickMaxPanDps": 12}))
        st = os.stat(sp)
        os.utime(sp, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))  # a new mtime even on a coarse clock
        s._cfg_t = time.time()                                         # just looked
        s.update(1.0, 0.0)
        assert abs(speeds_of(h.calls[-1])[0] - 20.0) < 1e-9            # not looked again yet
        n = len(ev)
        t0 = time.time()
        while time.time() - t0 < RELOAD_S + 0.3 and s.max_dps() != (12.0, 10.0):
            s.update(1.0, 0.0)
            time.sleep(0.05)
        took = time.time() - t0
        assert s.max_dps() == (12.0, 10.0) and took <= RELOAD_S + 0.1, took
        s.update(1.0, -1.0)                                            # the next stick message
        assert speeds_of(h.calls[-1]) == (12.0, 10.0), h.calls[-1]
        assert ev[n:] == ["stick: max pan speed 12 deg/s (settings.json stickMaxPanDps, was 20 deg/s)"], ev[n:]
        for _ in range(3):                                             # unchanged file: no more lines
            s._cfg_t = 0.0
            s.update(1.0, 0.0)
        assert len(ev) == n + 1, ev[n:]
        sp.write_text(json.dumps({"stickMaxPanDps": 12, "stickMaxTiltDps": 0}))  # tilt only: one line
        os.utime(sp, ns=(st.st_atime_ns, st.st_mtime_ns + 20_000_000))
        s._cfg_t = 0.0
        s.update(1.0, -1.0)
        assert speeds_of(h.calls[-1]) == (12.0, 32.0) and ev[n + 1:] == \
            ["stick: max tilt speed off (the head's own top) (settings.json stickMaxTiltDps, was 10 deg/s)"], ev[n + 1:]
        sp.write_text(json.dumps({"stickMaxPanDps": 0, "stickMaxTiltDps": 6}))  # both: one line each
        os.utime(sp, ns=(st.st_atime_ns, st.st_mtime_ns + 30_000_000))
        s._cfg_t = 0.0
        s.update(1.0, -1.0)
        assert speeds_of(h.calls[-1]) == (32.0, 6.0) and ev[n + 2:] == [
            "stick: max pan speed off (the head's own top) (settings.json stickMaxPanDps, was 12 deg/s)",
            "stick: max tilt speed 6 deg/s (settings.json stickMaxTiltDps, was off (the head's own top))"], ev[n + 2:]
        # the old one-for-both key: not applied, one log line naming the two new keys (also once at start)
        old_line = "stick: settings.json stickMaxDps ignored: the stick's max speed is per axis now " \
                   "(stickMaxPanDps, stickMaxTiltDps)"
        sp.write_text(json.dumps({"stickMaxDps": 3, "stickMaxTiltDps": 6}))
        os.utime(sp, ns=(st.st_atime_ns, st.st_mtime_ns + 40_000_000))
        n = len(ev)
        s._cfg_t = 0.0
        s.update(1.0, -1.0)
        assert speeds_of(h.calls[-1]) == (20.0, 6.0), h.calls[-1]     # pan back to its default, not 3
        assert ev[n:] == ["stick: max pan speed 20 deg/s (settings.json stickMaxPanDps, was off (the head's own top))",
                          old_line], ev[n:]
        for i in range(2):                                             # still there: not said again
            os.utime(sp, ns=(st.st_atime_ns, st.st_mtime_ns + 50_000_000 + i * 10_000_000))
            s._cfg_t = 0.0
            s.update(1.0, 0.0)
        assert len(ev) == n + 2, ev[n:]
        ev2: list[str] = []
        s5 = Stick(h, on_take=lambda: None, on_end=lambda: None, refuse=lambda: None, log=ev2.append, settings_path=sp)
        assert ev2 == [old_line] and s5.max_dps() == (20.0, 6.0), ev2
        s5.close()
        assert load_settings(sp).get("stickMaxDps") is None
        sp.unlink()                                                    # file gone: the defaults again
        s._cfg_t = 0.0
        s.update(1.0, -1.0)
        assert s.max_dps() == (20.0, 10.0) and speeds_of(h.calls[-1]) == (20.0, 10.0)
        s.update(0, 0)
        s.close()
        s2.close()
        print(f"max speed per axis read again from settings.json after {took:.2f} s, one line per value, "
              "the old stickMaxDps ignored ok")


if __name__ == "__main__":
    _selftest()
