"""Vision loop + "centre the X" closed loop.

Head-agnostic: talks to a HeadDriver (smart_tracker/head.py) only in degrees and degrees per second: drive() for the
follow and the centring, move_by() for the jogs, glances and search stops, where_now() / wait_rest() for where it
is, its fault for why it refuses motion. How a head makes that happen is its driver's.
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import FrameSource
from .detector import Detector, RedBlobDetector
from .follow import DEAD_FRAC_MAX, Follow, axis_cfgs_f, dead_frac, scaled, set_dead_frac, set_vdead_frac, vdead_frac
from .follow3 import Follow3Plain
from .followswitch import hand_over
from . import optics as optics_mod
from .head import HeadDriver
from . import lock_dam_live
from .lock_dam_live import Lock
from .faces import Faces, split_words
from .lockon import COCO80, Picker, Tracks, candidates as lock_candidates, look_for_words
from .marks import Marks, Recent
from .stallcatch import StallCatcher
from . import stickyzoom as sticky_mod
from . import zoomout as zoomout_mod
from .stick import CAMERA_DELAY_KEYS, RELOAD_S, SETTINGS_PATH, Stick, load_settings

# --- tuning (spike) -----------------------------------------------------------
# pixels -> degrees: the pinhole camera (smart_tracker/optics.py, SMART-TRACKER-PLAN.md section 6) with
# the focal length from calibration (smart-tracker) or, for the plain server and the benches, from
# the frame source (FrameSource.hfov_deg / vfov_deg: 70/40, the phone's browser ~9 % less, SPIKE_HFOV/SPIKE_VFOV;
# the simulator knows its own). With a zoom, f scales with the zoom read for each frame.
LOOKAHEAD_S = 0.6        # _centre only: rate so the error is gone in this long
# The two zones below are fractions of a 640 x 360 picture: in pixels they follow the picture's long
# side (`zone_px`), so a picture turned upright (360 x 640) gets the same zone in the scene.
TOL_X, TOL_Y = 0.04, 0.06  # done when |err| < this (the yellow box drawn around the target)
DEAD_X, DEAD_Y = 0.03, 0.05  # inside this, that axis stops


def zone_px(fx: float, fy: float, w: int, h: int) -> tuple[float, float]:
    """Half-width and half-height in px of a zone given as fractions (fx, fy) of a 640 x 360
    picture, for a w x h picture: scaled with the long side, so the same in either orientation."""
    k = max(w, h) / 640
    return fx * 640 * k, fy * 360 * k


MIN_CONF = 0.12
DONE_FRAMES = 4
TIMEOUT_S = 20.0
LOST_S = 2.0
COAST_S = 0.6
# the follow loop's state in the lock recording (COAST-PLAN.md round 3): the frame time of the step it
# belongs to (a step runs after its frame is recorded, so join on fol_ft == frame_t), the mode
# (ok / miss / coast / hold), the filter's subject estimate in image px, the yellow
# box size (while coasting), the filter's rates and the commanded rates (deg/s); the edge filter
# (smart_tracker/follow.py): each box edge's visibility v (0 held by an occluder .. 1 seen; blank on frames
# without a measurement) and the filter's half-widths (deg)
# maxPictureRate does not limit an input up to this many times as fast (a measured rate wobbles by a few percent)
SAME_RATE = 1.1
# the bench recorder ends a recording after this long (a delay sweep runs ~20 min; ~4 MB of video a minute)
REC_MAX_S = 3600

FOLLOW_REC_COLS = ("fol_ft", "fol_mode", "est_cx", "est_cy", "yel_w", "yel_h",
                   "fil_pan_dps", "fil_tilt_dps", "cmd_pan_dps", "cmd_tilt_dps",
                   "vis_left", "vis_right", "vis_bottom", "vis_top", "fil_hw_pan_deg", "fil_hw_tilt_deg")
# the trackers' confidence (logged only, nothing decides on them; smart_tracker/lock_dam_live.py): the last
# keyframe's SAM2 object score and predicted mask IoU, this frame's TrackerVit score; blank if none
SCORE_REC_COLS = ("dam_obj_score", "dam_iou", "vit_score")
# the follow running on this frame ("classic" / "v3plain"; blank when not following): followVersion is read live, so
# one recording can hold several (the last column, after the scores, so readers by name see nothing else move)
VER_REC_COLS = ("follow",)
# the rewind on "hidden" (after the follow column, same reason): the frame time of the lock's last keyframe applied
# (this frame's lock), and, on the follow step that started a coast (join on fol_ft as above), the rewind point asked
# for (the last keyframe that confirmed the subject) and the frame time of the filter state it restored
REWIND_REC_COLS = ("key_ft", "rewind_to_ft", "rewind_at_ft")
# zoom out when unsure (smart_tracker/zoomout.py; after the rewind columns, same reason): the zoom at this frame's time (any
# recording with a zoom), the operator's zoom (the ceiling), the zoom allowed by the follow's uncertainty, and the state
ZOOMOUT_REC_COLS = ("zoom_x", "zoomout_op", "zoomout_allowed", "zoomout_state")
# sticky zoom and the return after a zoom-out (smart_tracker/stickyzoom.py; after the zoom-out columns, same reason): its state,
# its reference (the return's target) and the size now (sqrt(box width x height) as % of the picture height; the size is
# the 2 s median, taken back to this zoom) and the rate it asks for
STICKY_REC_COLS = ("sticky", "sticky_ref_pct", "sticky_size_pct", "sticky_rate")
SEARCH_STEP_DEG = 30.0
# CABLE WINDOW: the phone's cable allows +-180 deg of pan in total from a
# reference pose (default: the first rest pose after start-up; SPIKE_PAN_REF
# = telemetry deg overrides). Every open-loop move (glance, nearby check,
# sweep stop) is planned as an unwrapped offset from that reference and
# clipped to +-PAN_STOP_LIMIT, which leaves room for the centring that follows.
# Without it the sweep went +-180 from wherever the search STARTED and a glance
# took the shortest way round, so two searches in a row could wind the cable
# 1 1/2 turns (2026-11-19 21:02: the lamp search alone ended 177 deg from the
# start pose).
PAN_WINDOW_DEG = 180.0
PAN_STOP_LIMIT = PAN_WINDOW_DEG - 20.0
SEARCH_TILT_ROWS = (0.0, 20.0, -15.0)  # tilt offsets (deg) of the sweep rows
# Sweep rows / glances stay inside the head's tilt_range (pose deg; None = no limit known).
MEMORY_FILE = "logs/memory.json"
# W / S held on the page: the zoom rate (-1..1) they drive at, the wheel's burst rate (smart_tracker/web/app.js zoomBy)
KEY_ZOOM_RATE = 0.6


class HeadLinkLog:
    """logs/head-<stamp>.csv: the head link's events during one tracking run (HeadDriver.link_log), and once a
    second while the head sends any, one "[head] link: ..." line. The driver's threads only append to a queue; the
    track loop writes and flushes it once a second (tick), so a crash loses at most ~1 s and the pump never waits
    on the disk. A head that keeps no link log leaves the file with its header only and prints no line. When the
    driver logs each request it writes (esp_W rows), the line's reads and requests are counted; otherwise they are
    approximate, marked "~" (readings beyond one per joystick call).
    Rows are in the order the events were handed over (a joy row comes after the rows of its own exchange, when the
    call has returned): sort by t. Columns (empty where an event has none):
      t           wall clock (time.time()) of the event: joy = the call started; read = the reading reached the
                  driver; esp_W = a write about to go out; esp_A / esp_N = its answer / a notification as it arrived
      event       joy (one move.joystick() call), read (a reading with a pose), esp_W / esp_A / esp_N (only through a
                  transport that reports its writes: edelkrone EDELKRONE_TRANSPORT, head_plugins/edelkrone.py)
      src         joy: change / refresh / stop / watchdog; esp_W, and read through such a transport: the request (joy =
                  our joystick call, poll = our poll_position, drive_read = the SDK's read while driving, status_poll);
                  read otherwise: in_call (our joystick call was waiting: its answer, or a read queued ahead of it) or
                  other
      want_ms     joy: from the speed handed to the driver to the call's start (perf_counter)
      call_ms     joy: the call's length, start -> returned (perf_counter)
      result      joy: ok or the error's reason; esp_A: the GATT status (0 = ok)
      pan_dps, tilt_dps, pan_stick, tilt_stick   joy: the speed sent (deg/s) and the stick handed to the SDK
      replaced    joy: wants overwritten by a newer one before being sent, counted since the driver opened
      pan_deg, tilt_deg, new   read: the driver's pose; new 1, or 0 = a repeat of the last pose while moving
      req_ms      read, through such a transport only: from the write of the request it answers to its arrival
      id          esp_W / esp_A: the write's id (joins a W to its A)
      esp_t1_us, esp_t2_us   esp_A: the transport's clock (us) when it issued the write / got its response;
                  esp_N: esp_t1_us = the transport's clock when the notification arrived
      handle, bytes   esp_W / esp_N: the GATT handle and the payload's length"""

    COLUMNS = ("t", "event", "src", "want_ms", "call_ms", "result", "pan_dps", "tilt_dps", "pan_stick",
               "tilt_stick", "replaced", "pan_deg", "tilt_deg", "new", "req_ms", "id", "esp_t1_us", "esp_t2_us",
               "handle", "bytes")
    FMT = {"t": "{:.6f}", "want_ms": "{:.2f}", "call_ms": "{:.2f}", "req_ms": "{:.2f}", "pan_dps": "{:.3f}",
           "tilt_dps": "{:.3f}", "pan_stick": "{:.5f}", "tilt_stick": "{:.5f}", "pan_deg": "{:.3f}",
           "tilt_deg": "{:.3f}"}
    KEEP = 20000  # rows queued at most (a run that ended without close() cannot grow without bound)

    def __init__(self, path: str, head):
        self.path, self.head = path, head
        self.q: deque[dict] = deque(maxlen=self.KEEP)
        self.f = open(path, "w")
        self.f.write(",".join(self.COLUMNS) + "\n")
        self.f.flush()
        self.t_last = time.time()
        self.replaced = None  # the replaced count at the last line
        self.esp = False      # the transport's writes were seen (esp_W rows): requests = those
        try:
            head.link_log = self.q.append
        except Exception as e:  # noqa: BLE001 - no head-link log rather than no follow
            print(f"[head] link log not attached: {e!r}", flush=True)

    def _cell(self, k: str, v) -> str:
        if v is None:
            return ""
        f = self.FMT.get(k)
        return f.format(v) if f and isinstance(v, float) else str(v).replace(",", ";")

    def _drain(self) -> list[dict]:
        rows = []
        while self.q:
            rows.append(self.q.popleft())
        if rows:
            self.f.write("".join(",".join(self._cell(k, r.get(k)) for k in self.COLUMNS) + "\n" for r in rows))
            self.f.flush()
        return rows

    def tick(self) -> None:
        """From the track loop: at most once a second, write the queue and say the second's numbers."""
        now = time.time()
        dt = now - self.t_last
        if dt < 1.0:
            return
        self.t_last = now
        try:
            rows = self._drain()
        except Exception as e:  # noqa: BLE001
            print(f"[head] link log not written: {e!r}", flush=True)
            return
        if rows:
            try:
                self._say(rows, dt)
            except Exception:  # noqa: BLE001 - the line never ends a follow
                pass

    def _say(self, rows: list[dict], dt: float) -> None:
        calls = sorted(r["call_ms"] for r in rows if r["event"] == "joy")
        writes = sum(1 for r in rows if r["event"] == "esp_W")
        self.esp = self.esp or writes > 0
        if self.esp:  # counted: readings answering a request that was not a joystick call; the requests written
            reads = sum(1 for r in rows if r["event"] == "read" and r.get("src") != "joy")
            req, mark = writes, ""
        else:  # approximate ("~"): every answered exchange brings one reading
            reads = max(0, sum(1 for r in rows if r["event"] == "read") - len(calls))
            req, mark = len(calls) + reads, "~"
        reps = [r["replaced"] for r in rows if r["event"] == "joy"]
        base = self.replaced if self.replaced is not None else min(reps, default=None)  # first line: from its first call
        rep = max(reps, default=self.replaced)
        new_rep = 0 if rep is None or base is None else rep - base
        self.replaced = rep
        med = f"{calls[len(calls) // 2]:.0f}" if calls else "-"
        top = f"{calls[-1]:.0f}" if calls else "-"
        print(f"[head] link: joystick {len(calls) / dt:.1f}/s (call median {med} ms, longest {top} ms), "
              f"position reads {mark}{reads / dt:.1f}/s, requests {mark}{req / dt:.1f}/s, replaced {new_rep}",
              flush=True)

    def close(self) -> None:
        try:
            if self.head.link_log == self.q.append:
                self.head.link_log = None
        except Exception:  # noqa: BLE001
            pass
        try:
            self._drain()
            self.f.close()
        except Exception as e:  # noqa: BLE001
            print(f"[head] link log not written: {e!r}", flush=True)


@dataclass(frozen=True)
class Goal:
    obj: str
    tx: float = 0.5  # where the OBJECT should end up, as a fraction of the frame
    ty: float = 0.5
    where: str = "centre"
    track: bool = False


RED_DOT_RE = re.compile(r"\bred (?:dot|circle|disc|disk|ball|target|spot)\b")


@dataclass
class Vision:
    frame: np.ndarray | None = None
    frame_t: float = 0.0
    dets: list = field(default_factory=list)
    seq: int = 0
    word: str | None = None  # the command's object the dets were looked for with (None: no detection ran)


class Spike:
    def __init__(self, camera: FrameSource, detector: Detector | None, head: HeadDriver, candidates: bool = True,
                 optics: optics_mod.Optics | None = None, zoom=None, picker: Picker | None = None):
        """detector: the one YOLO-World (ONE-MODEL-PLAN.md), holding COCO-80 for the candidate boxes; None while
        it still loads (Smart Tracker builds the controller without waiting for it: `attach` hands it over).
        picker: the pick rule with its MobileSAM already warm (Smart Tracker's one), else one of its own
        that the candidate thread warms."""
        self.cam, self.det, self.head = camera, detector, head
        # zoom: a smart_tracker.zoom.ZoomControl (plugin / phone / sim) or None (fixed); optics: f at
        # calibration + where the zoom is, per frame
        self.zoom = zoom
        self.optics = optics or optics_mod.from_source(camera, zoom.x_at if zoom is not None else None)
        self._zoom_fault_said = False
        self._zoom_v = 0.0
        self._zoom_hand_t = 0.0  # the hand's last zoom command (stick, keys, wheel burst): zoom-out / sticky zoom wait
        self.zoomout: zoomout_mod.ZoomOut | None = None  # zoom out when unsure (smart_tracker/zoomout.py), one per lock
        self.zoomout_rec: tuple = ("", "", "")             # its last step, for the recording (ZOOMOUT_REC_COLS)
        self._sticky_t = -1e9  # when sticky zoom (its hold or the return) last drove the zoom
        # the camera's measured picture delay: how late the picture shows the head's angle (s; the calibration's
        # shift, engine.picture_delay_of); None = the head's limits.picture_delay_s
        self.picture_delay_s: float | None = None
        # the camera's command -> picture delay per axis (pan, tilt; s, None = an axis not measured): v3plain's
        # (smart_tracker/follow3.py; engine.command_delay_of); None = not measured
        self.command_delay_s: tuple | None = None
        # what each tracking start records next to its files (_record_run): the calibration's own delay
        # values {dead_s, lag_s, shift_s} and the camera's saved name; Smart Tracker sets them (smart_tracker/engine.py)
        self.cal_delays: dict | None = None
        self.camera_name: str | None = None
        # the follow's picture delays set for the camera in use on this head (CAMERA-DELAY-PLAN.md): a callable ->
        # {followDelayS: s, or None = not set (the default)}, read at every tracking start
        # and again while tracking; Smart Tracker sets it (smart_tracker/engine.py camera_delays_on). None = none set
        self.camera_delays = None
        self.cal_note: dict | None = None  # {"text", "warn"}: which calibration is in use (page + terminal)
        self.v = Vision()
        self._vcond = threading.Condition()
        self.jpeg: bytes = b""
        self.jpeg_debug: bytes = b""  # the same with the debug readout (state, fps, detector ms): debug_jpeg()
        self._drawn = None            # the last drawn picture, without the readout
        self._debug_key = None
        self.target: str | None = None
        self.goal: Goal | None = None
        self.locked: dict | None = None
        self.state = "idle"
        self.log: deque[str] = deque(maxlen=60)
        self._job: threading.Thread | None = None
        self._cancel = threading.Event()
        self.det_fps = 0.0
        self.red = RedBlobDetector()
        # SPIKE_REDDOT=0 (or POST /reddot {"on": false}): the HSV red-dot TEST
        # detector is switched off; "track the red dot" then goes to YOLO-World
        # like any other word. Lock-on never uses it either way.
        self.red_enabled = __import__("os").environ.get("SPIKE_REDDOT", "1") != "0"
        self.active = detector  # YOLO-World by default; the HSV test detector only for "red dot"
        self._ticket = 0  # this controller's last command's ticket on the detector (Detector.borrow / give_back)
        self.track_stats: dict = {}
        self.memory: dict[str, dict] = self._load_memory()
        self.glance_errors: list[tuple[float, float]] = []
        # follow ended by itself (not stick / unlock): the page rumbles the pad when n goes up
        self.follow_end: dict = {"n": 0, "why": None, "t": None}
        ref = __import__("os").environ.get("SPIKE_PAN_REF")
        self.pan_ref: float | None = float(ref) if ref else None
        self._pan_last: tuple[float, float] | None = None  # (telemetry pan, unwrapped offset)
        self._goto_end: float | None = None  # when the last _goto's motion ended (its trace's last entry), None: no move
        # lock-on (LOCK-ON-PLAN.md): pick (smart_tracker/lockon.py) at a click / the pad crosshair + RT, then
        # the DAM4SAM lock (smart_tracker/lock_dam_live.py); the benches swap lock_cls for a stand-in
        self.lock: Lock | None = None
        self.lock_cls = Lock
        self.lock_msg = "click the video, or line it up in the crosshair and press Space (or the controller's lock button)"
        self._own_picker = picker is None  # its own: warmed here (the candidate thread), not by the owner
        self.picker = picker or Picker()
        self.cands: list[dict] = []       # automatic candidate boxes (hidden COCO-80 list, or lockLookFor's words)
        self._cands_t = 0.0
        self._cand_on = candidates
        # lockLookFor: the candidates are tracks with identities (smart_tracker/lockon.py Tracks), made on every picture
        self._tracks: Tracks | None = None
        self._tracks_key: tuple | None = None  # (words, w, h) the tracks were made for; None = start new identities
        self._cands_pic: tuple | None = None   # (frame, frame_t) the tracks were made on
        self.cand_hz = 0.0                     # candidate passes per second
        self.preview: dict | None = None  # what RT / Space / Enter / a click would grab now (the pick rule at self.aim)
        self.white_drawn = False          # the last drawn picture has the white box (the page's hint and pulse follow it)
        self.crosshair_t = 0.0            # page heartbeat: picking is allowed -> crosshair + preview
        # where the page's white box is (normalised 0..1) and how it would be taken: "rt" (a controller,
        # the centre), "enter" (no controller, the centre: Space or Enter), "click" (under the pointer); POST
        # /crosshair. The page lays a small picture of that button on the box (LOCK-HINT-PLAN.md); nothing is
        # written into the frame
        self.aim: tuple[float, float, str] = (0.5, 0.5, "rt")
        self._rec = None                  # per-frame recorder (video + CSV) for the bench
        # the vision thread's write vs. a stop / start from another thread (re-entrant: the write's own REC_MAX_S stop)
        self._rec_lock = threading.RLock()
        self._lock_frame_t = 0.0
        # debug marks (smart_tracker/marks.py, pad Y / POST /mark): last ~10 s of per-frame
        # vision + track-loop records, and the track loop's live variables
        self.recent = Recent()
        self.marks = Marks()
        self.track_live: dict = {}
        self._closed = threading.Event()  # close(): the camera is switched, this controller ends
        # Smart Tracker's hold (smart_tracker/engine.py): a reason while something else moves the head (the
        # calibration), None when the stick, the commands, the lock and the jogs may drive it
        self.hold = lambda: None
        # Smart Tracker's picking (smart_tracker/engine.py): False while the safe zone or the calibration is set up, when
        # nothing about picking a target is drawn, looked for or taken (2026-11-27)
        self.picking = lambda: True
        self.last_job: tuple[Goal, str] | None = None  # the last command's goal and how it ended
        # the head refuses motion (HeadDriver.fault, e.g. its radio link down): here we end the running job and
        # refuse new commands so nothing keeps trying; its state word is the tracking state meanwhile
        self.fault_states: set[str] = set()
        head.on_fault = self._on_fault
        # gamepad right stick (smart_tracker/stick.py, POST /stick): manual wins over any goal;
        # invertY (pad View button, POST /invert_y) lives in settings.json
        self.stick = Stick(head, on_take=self._stick_take, on_end=self._stick_end, refuse=self._stick_refuse,
                           cable=self.pan_offset, pan_limit=PAN_STOP_LIMIT, log=self.say,
                           settings_path=SETTINGS_PATH)
        # coast while the lock re-finds (COAST-PLAN.md): knobs in settings.json, read once here
        st = self.stick.settings
        self.coast_full_s, self.coast_max_s = st["coastFullS"], st["coastMaxS"]
        self._catch_k = st["lockCatchScale"]  # the crosshair's catch area (_catch)
        self.look_for: list[str] = []         # settings.json lockLookFor's words, [] = COCO-80 (_lock_settings)
        self.faces = Faces(log=self.say)      # lockLookFor's face words (_find)
        self._min_conf = st["lockMinConf"]    # how sure the detector must be of a candidate (_lock_settings)
        self._fallback = st["lockOutlineFallback"]  # lockLookFor's outline fallback (_lock_pick)
        self._lock_set_t = 0.0                # when _lock_settings last read settings.json
        self.yellow: tuple | None = None  # (cx, cy, w, h) px: where the follow predicts the hidden subject
        self.follow_rec: tuple | None = None  # the follow loop's last step, for the recording (_rec_frame)
        self.rewind_rec: tuple[str, str] = ("", "")  # that step's rewind on "hidden" (REWIND_REC_COLS)
        self.follow_ver: str | None = None  # the follow running ("classic" / "v3plain"), recorded
        lock_dam_live.DAM_REFIND_S = st["refindGiveUpS"]  # the lock's give-up
        # sticky zoom (smart_tracker/stickyzoom.py): on / off (settings.json stickyZoomOn at start and when it changes; the pad's
        # RB toggles it), its margin (stickyZoomMarginPct, live); one StickyZoom per lock, made in _track
        self.sticky_on = bool(st["stickyZoomOn"])
        self._sticky_cfg = (self.sticky_on, float(st["stickyZoomMarginPct"]))
        self._sticky_set_t = 0.0
        self.sticky: sticky_mod.StickyZoom | None = None
        self.sticky_rec: tuple | None = None  # the track loop's last sticky zoom step, for the recording
        o = self.optics
        print(f"[spike] camera {camera.source}: f {o.f_px[0]:.0f} x {o.f_px[1]:.0f} px at {o.frame[0]} wide"
              f"{f' at zoom {o.at_x:.1f}x' if zoom is not None else ''} ({o.source}; "
              f"{optics_mod.hfov_from_f(o.frame[0], o.f_px[0]):.1f} deg across)", flush=True)
        # the threads start last: the vision loop draws with the stick's settings, the coast knobs and the yellow box
        threading.Thread(target=self._vision_loop, daemon=True, name="vision").start()
        if candidates:
            threading.Thread(target=self._cand_loop, daemon=True, name="candidates").start()
        elif self._own_picker:  # no candidate thread to warm MobileSAM: do it here (a cold first pick takes ~4 s)
            threading.Thread(target=self.picker.warm, daemon=True, name="sam-warm").start()

    @property
    def loading(self) -> bool:
        """The detector is not here yet: no candidate boxes, no white box, and lock-on presses and
        commands are ignored (Smart Tracker's "Loading the tracker…", ONE-MODEL-PLAN.md decision 6)."""
        return self.det is None

    def attach(self, detector: Detector) -> None:
        """The detector has loaded (and the picker's MobileSAM is warm): candidates and lock-on from now on."""
        if self.active is None:
            self.active = detector
        self.det = detector

    # -- zoom (left stick; SMART-TRACKER-PLAN.md section 4) ---------------------
    def zoom_stick(self, z: float) -> float:
        """Left stick Y (Gamepad y down = +1) -> zoom rate, up = in, the right stick's dead zone.
        The zoom thread re-sends it and stops 400 ms after the last message; release = stop.
        With the zoom fixed this does nothing. Never touches the head or the lock."""
        from .stick import shape
        return self._zoom_rate(shape(-max(-1.0, min(1.0, float(z)))))

    def zoom_key(self, d: float) -> float:
        """W / S held (the page's POST /stick {"zk": +1 / -1}, 0 = released): the left stick's path at
        KEY_ZOOM_RATE, in (+) or out (-)."""
        return self._zoom_rate(((d > 0) - (d < 0)) * KEY_ZOOM_RATE)

    def _zoom_rate(self, v: float) -> float:
        zc = self.zoom
        if zc is None:
            return 0.0
        if v:
            zc.rate(v)
            self._zoom_hand_t = time.time()
        elif self._zoom_v:
            zc.stop()
            self._zoom_hand_t = time.time()
        self._zoom_v = v
        return v

    def zoom_stop(self) -> None:
        if self.zoom is not None:
            self.zoom.stop()
        self._zoom_v = 0.0
        if self.zoomout is not None:
            self.zoomout.hand()
        sz = self.sticky
        if sz is not None:
            sz.forget_motion()

    def zoom_hand(self) -> None:
        """A wheel / + / - burst (POST /zoom, straight to the zoom thread): the hand zooms; zoom-out and sticky zoom
        wait, then take the zoom after it as the operator's (zoom-out) and the size after it as the reference (sticky
        zoom), like a stick release; a pending return is dropped."""
        self._zoom_hand_t = time.time()

    def _hand_zooming(self, now: float) -> bool:
        return self._zoom_v != 0.0 or now - self._zoom_hand_t < 0.5  # 0.5: the zoom thread's watchdog + a poll

    # -- zoom out when unsure + sticky zoom (smart_tracker/zoomout.py, smart_tracker/stickyzoom.py; EXPERIMENTS) ----------------------
    def _zoom_step(self, zo: zoomout_mod.ZoomOut | None, ft: float, fol, box, w: int, h: int, seen_ok: bool,
                   hidden: bool, held: bool) -> None:
        """One picture of a lock (Spike._track), after the follow's step: who drives the zoom. The stick always wins
        (nothing here while it, the keys or the wheel zoom; after release zoom-out takes the zoom as the operator's,
        sticky zoom the size as its reference, and a pending return is dropped). Then the zoom-out while the follow is
        unsure (it only opens the zoom; its first move out arms sticky zoom's return). Then sticky zoom: its hold (on)
        or the return; never while the lock re-finds or after the coast ran out (held)."""
        self._sticky_settings()
        zc, sz = self.zoom, self.sticky
        if zc is None:
            self.zoomout_rec = ("", "", "")
            return
        now = time.time()
        if self._hand_zooming(now):
            if zo is not None:
                zo.hand()
            if sz is not None:
                if sz.state != "held: stick":
                    sz.forget_motion()
                    sz.state = "held: stick"
                sz.rereference()
            self._zoom_record(zo, None, h)
            return
        x = zc.x_now()
        if zo is not None and x is not None:
            if zo.state == "held: stick":
                zo.take_op(x)
            elif sz is not None and (sz.rate != 0.0 or now - self._sticky_t < zoomout_mod.SETTLE_S):
                zo.ours_moved(x, framing=not sz.ret)  # sticky zoom's move (and its run-on): not the operator
        # sizes for sticky zoom (and the return's target): from boxes the follow accepted, not cut by the edge
        if sz is not None and seen_ok and box is not None:
            x1, y1, x2, y2 = box
            inside = x1 > 1 and y1 > 1 and x2 < w - 2 and y2 < h - 2  # a box cut by the edge is not the target's size
            xf = zc.x_at(ft)
            if inside and xf is not None:
                sz.add(ft, math.sqrt(max(0.0, x2 - x1) * max(0.0, y2 - y1)), xf)
        r = None
        zo_drives = False
        if zo is not None:
            f = self.optics.f_at(now, w, h)
            tan_half = (w / 2 / f[0], h / 2 / f[1]) if f is not None else None
            delays = fol.D() if isinstance(fol, Follow3Plain) else (fol.lat, fol.lat)
            n_out = zo.moves["out"]
            r = (zo.step(now, fol, delays, tan_half, x, zc.min_x, zc.max_x, seen_ok, not hidden, h)
                 if tan_half is not None else zo.hold("zoom not known"))
            zo_drives = zo.move != 0 or r is not None
            if sz is not None:
                if zo.moves["out"] != n_out:  # it starts opening: come back in afterwards
                    sz.begin_return(ft, x, self.sticky_on)
                if zo.move != 0 or now - zo.t_stop < zoomout_mod.SETTLE_S:
                    sz.no_sample_until = ft + sticky_mod.SETTLE_S  # the zoom reading catches up after its moves
        if sz is not None:
            if not seen_ok:
                sz.unsure()
            if zo_drives or (zo is not None and now - zo.t_stop < zoomout_mod.SETTLE_S):
                # zoom-out wins while the follow is unsure (and no move the other way within its settle time)
                if sz.move is not None or sz.rate != 0.0:
                    sz.hold("zoom out")
                    sz.rate = 0.0
                elif sz.state not in ("off",):
                    sz.state = "held: zoom out"
            elif hidden or held:
                rs = sz.hold("re-finding" if hidden else "lost")
                if hidden:
                    sz.clear_samples()  # the box after a re-find may be another part of the target
                r = rs if r is None else r
            elif self.sticky_on or sz.ret:
                rs = sz.step(now, x, zc.min_x, zc.max_x, self.sticky_on)
                if sz.new_ref:
                    v = sz.view(x, h)
                    self.say(f"sticky zoom: holds the target at this size: {v['ref_pct']:.0f} % of the picture height "
                             f"(the square root of its box's width x height), margin {sz.margin_pct:g} %")
                if rs is not None:
                    r = rs
                if sz.rate != 0.0 or rs is not None:
                    self._sticky_t = now
            elif sz.state != "off":
                sz.state = "off"
        if r is not None:
            if r == 0.0:
                zc.stop()
            else:
                zc.rate(r)
        self._zoom_record(zo, x, h)

    def _zoom_hold(self, zo: zoomout_mod.ZoomOut | None, why: str, h: int) -> None:
        """Zoom fault / tracking stopped: stop the zoom if zoom-out or sticky zoom was moving it; it stays where it is."""
        if self.zoom is None:
            return
        sz = self.sticky
        if not self._hand_zooming(time.time()):
            r1 = zo.hold(why) if zo is not None else None
            r2 = sz.hold(why) if sz is not None else None
            if r1 is not None or r2 is not None:
                self.zoom.stop()
        self._zoom_record(zo, None, h)

    def _zoom_record(self, zo, x, h: int) -> None:
        fmt = lambda a, n=3: f"{a:.{n}f}" if a is not None else ""  # noqa: E731
        self.zoomout_rec = (fmt(zo.op), fmt(zo.allowed), zo.state) if zo is not None else ("", "", "off")
        sz = self.sticky
        if sz is None:
            self.sticky_rec = None
            return
        v = sz.view(x if x is not None else self.zoom.x_now(), h)
        self.sticky_rec = (v["state"] if (self.sticky_on or sz.ret) else "off", fmt(v["ref_pct"], 2),
                           fmt(v["size_pct"], 2), fmt(v["rate"], 2))

    def sticky_toggle(self, on: bool | None = None, via: str = "") -> bool:
        """The pad's RB (POST /sticky_zoom): sticky zoom on / off; during a lock, on takes the size from the next 2 s as
        the reference. Saved: written to settings.json stickyZoomOn, so the next start is the same (the page's Settings
        switch, the Z key and the pad's RB / R1 all come through here)."""
        new = (not self.sticky_on) if on is None else bool(on)
        if new != self.sticky_on:
            self._sticky_switch(new, f"({via})" if via else "")
            try:
                from .setsetting import set_key
                set_key(SETTINGS_PATH, "stickyZoomOn", new)
                self._sticky_cfg = (new, self._sticky_cfg[1])  # the file agrees now: its reload has nothing to switch
            except (ValueError, OSError) as e:
                self.say(f"sticky zoom: settings.json stickyZoomOn not saved ({e})")
        return self.sticky_on

    def _sticky_switch(self, on: bool, why: str) -> None:
        self.sticky_on = on
        sz = self.sticky
        if on:
            self.say(f"sticky zoom on {why}: holds the target's size in the picture while locked".replace("  ", " "))
            if sz is not None and not sz.ret:  # a pending return keeps its target: never a reference from the wide picture
                sz.rereference()
        else:
            self.say(f"sticky zoom off {why}".replace("  ", " ").rstrip())
            if sz is not None and sz.rate != 0.0 and not self._hand_zooming(time.time()) and self.zoom is not None:
                self.zoom.stop()
            if sz is not None:
                sz.forget_motion()
                sz.state = "off"

    def _sticky_settings(self) -> None:
        """stickyZoomOn / stickyZoomMarginPct read again at most every RELOAD_S; a change of stickyZoomOn switches it
        (as RB does), a change of the margin applies at once. One log line each."""
        now = time.time()
        if now - self._sticky_set_t < RELOAD_S:
            return
        self._sticky_set_t = now
        st = load_settings(SETTINGS_PATH)
        on, margin = bool(st["stickyZoomOn"]), float(st["stickyZoomMarginPct"])
        old_on, old_m = self._sticky_cfg
        self._sticky_cfg = (on, margin)
        if margin != old_m:
            self.say(f"sticky zoom: margin {margin:g} % (settings.json stickyZoomMarginPct, was {old_m:g} %)")
            if self.sticky is not None:
                self.sticky.set_margin(margin)
        if on != old_on and on != self.sticky_on:
            self._sticky_switch(on, "(settings.json stickyZoomOn)")

    def _sticky_new(self) -> None:
        """A lock starts following: a fresh StickyZoom for the camera's zoom (none with the zoom fixed)."""
        self.sticky = None
        self.sticky_rec = None
        zc = self.zoom
        if zc is None:
            return
        caps = sticky_mod.caps_of(getattr(zc, "impl", zc))
        self.sticky = sticky_mod.StickyZoom(caps, self._sticky_cfg[1])
        if not self.sticky_on:
            self.sticky.state = "off"
        print(f"[track] sticky zoom {'on' if self.sticky_on else 'off'}, margin {self._sticky_cfg[1]:g} %; "
              f"{zc.name}: {caps.text()}", flush=True)

    def sticky_view(self) -> dict:
        sz = self.sticky
        v = sz.view(self.zoom.x_now() if self.zoom is not None else None, self.optics.frame[1]) if sz else {}
        return {"on": self.sticky_on, "margin_pct": self._sticky_cfg[1], "state": (v.get("state") if sz else None),
                "ref_pct": v.get("ref_pct"), "size_pct": v.get("size_pct"), "rate": v.get("rate")}

    # -- pixels -> degrees (smart_tracker/optics.py) -----------------------------------
    def phi(self, cam_tilt: float = 0.0, pose_tilt: float | None = None) -> float:
        """The camera's tilt above level (deg), 0 when the head does not know where level is."""
        lvl = self.head.limits.level_tilt
        if lvl is None:
            return 0.0
        if pose_tilt is None:
            p = self.head.wait_rest(0)
            pose_tilt = p[1] if p is not None else lvl
        return pose_tilt - lvl + cam_tilt

    def img_deg(self, u: float, v: float, w: int, h: int, t: float, phi: float = 0.0) -> tuple[float, float] | None:
        """Image point -> (pan right +, tilt up +) deg from the optical axis, at the zoom of time t.
        None when the zoom is not known (zoom fault): never a guessed zoom."""
        f = self.optics.f_at(t, w, h)
        if f is None:
            return None
        return optics_mod.to_deg(u, v, w, h, f[0], f[1], phi)

    def _refusing(self):
        """The head's fault while it refuses motion (HeadDriver.fault, kind "refusing"), else None. A lost
        connection is the engine's (it closes the driver and looks for the head again)."""
        f = self.head.fault
        if f is None or f.kind != "refusing":
            return None
        self.fault_states.add(f.label)
        return f

    def _on_fault(self, fault, msg: str) -> None:
        """The head's fault changed: refusing -> end the running job, refuse new ones until it clears (its word
        is the state meanwhile); cleared -> the driver's line, then idle again."""
        if fault is not None and fault.kind == "refusing":
            self.fault_states.add(fault.label)
            self.say(f"{fault.label} \u2014 {fault.said} ({fault.reason})")
            self.cancel(fault.label)
            self.state = fault.label
        elif fault is None:
            self.say(msg)
            if self.state in self.fault_states:
                self.state = self._rest_state()

    def resting(self) -> bool:
        """Nothing of this controller drives the head: idle, or the head's refusing state."""
        return self.state == "idle" or self.state in self.fault_states
    def _stick_take(self) -> None:
        if self.lock is not None:
            self.cancel("stick: unlocked")  # touching the stick unlocks at once (manual wins)
        if not self.resting() or (self._job and self._job.is_alive()) \
                or self.target is not None:  # a goal centred and kept (its box drawn): the hand ends it too
            self.cancel("stick took over")
        self.state = "stick"

    def _stick_end(self) -> None:
        if self.state == "stick":
            self.state = self._rest_state()

    def _stick_refuse(self) -> str | None:
        if (h := self.hold()) is not None:
            return h
        f = self._refusing()
        return f"{f.label} ({f.reason})" if f is not None else None

    def _rest_state(self) -> str:
        f = self._refusing()
        return f.label if f is not None else "idle"

    def _refuse_fault(self, what: str) -> str | None:
        f = self._refusing()
        if f is None:
            return None
        msg = f"refused {what}: {f.label} ({f.reason}) -- {f.advice}"
        self.say(msg)
        return msg

    # -- logging -------------------------------------------------------------
    def say(self, msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        self.log.append(line)
        print(line, flush=True)

    # -- vision --------------------------------------------------------------
    def close(self) -> None:
        """End this controller (Smart Tracker switches camera): stop everything it drives, end
        its threads. The head and the camera are the caller's; they stay open."""
        try:
            self.zoom_stop()
            self.cancel("camera switched")
        finally:
            self._closed.set()
            self.stick.close()

    def _max_picture_rate(self) -> float:
        """settings.json maxPictureRate (SMART_TRACKER_MAX_FPS wins, for tests), read again at most every RELOAD_S; one
        log line when it changes. 0 = off."""
        now = time.time()
        if now - self._rate_set_t >= RELOAD_S:
            self._rate_set_t = now
            env = os.environ.get("SMART_TRACKER_MAX_FPS")
            try:
                rate = float(env) if env else float(load_settings(SETTINGS_PATH)["maxPictureRate"])
            except ValueError:
                rate = 0.0
            if rate != self._rate:
                self.say(f"pictures while locked: at most {rate:g} a second (settings.json maxPictureRate)" if rate > 0
                         else "pictures while locked: every picture (settings.json maxPictureRate 0)")
                self._rate = rate
        return self._rate

    def _vision_loop(self) -> None:
        seq, n, t0 = 0, 0, time.time()
        # maxPictureRate (settings.json; 0 = no limit): while a lock runs, this loop works on no more than that many pictures
        # a second. When its time comes it takes the newest picture there is and never sees the ones in between, so
        # everything done per picture (the lock's carry, the follow's input, the recording, the page's picture) runs at
        # that rate at most; the input still receives every picture. Only while a lock runs: with no lock (or a lost
        # one) the loop is at the input's rate, because the candidate tracks (_cand_loop) work on this loop's pictures
        # and confirm too late at a low rate (at 10 a second the pick was refused on a slow Mac). An input that is no
        # faster than the limit (measured, SAME_RATE) is not limited: timed against a 30 a second camera's own pictures,
        # a limit of 30 would now and then skip one that came a little early, and hold others back.
        self._rate, self._rate_set_t, rate_next = 0.0, 0.0, 0.0
        while not self._closed.is_set():
            rate = self._max_picture_rate()
            if self.cam.fps_measured <= rate * SAME_RATE:
                rate = 0.0
            if rate > 0:
                lk0 = self.lock
                if lk0 is None or lk0.state == "lost":
                    rate_next = 0.0  # not following: the input's rate (and the first locked picture is not delayed)
                else:
                    left = rate_next - time.monotonic()
                    if left > 0 and self._closed.wait(left):
                        break
            frame, ft, seq = self.cam.wait_next(seq, 1.0)
            if frame is None:
                continue
            if rate > 0:  # even spacing; after a stall, no burst to catch up
                rate_next = max(rate_next + 1.0 / rate, time.monotonic())
            dets, word = [], self.target
            if word and self.picking():
                try:
                    dets = [d for d in self._detect_goal(frame, word) if d["conf"] >= MIN_CONF * 0.5]
                except Exception as e:  # noqa: BLE001
                    self.say(f"detector error {e!r}")
            stats = getattr(self.cam, "stats", None)
            if stats is not None:
                stats.on_used(seq, time.time())  # frame age at detection (smart_tracker/camstats.py)
            rate = self.head.air_rate()  # deg/s on air at this frame (the logs and the recording)
            lk = self.lock
            if lk is not None:
                try:
                    lk.update(frame, ft)
                except Exception as e:  # noqa: BLE001
                    self.say(f"lock update error {e!r}")
            self._lock_frame_t = ft
            rep = self.head.last_reported()  # the newest angle the head reported (the recording)
            self.recent.add("frame", ft=round(ft, 3), seq=seq, state=self.state,
                            lock=({"state": lk.state, "box": [round(b) for b in lk.box] if lk.box else None,
                                   "score": round(lk.score, 2), "ms": round(lk.ms, 1)} if lk is not None else None),
                            air_rate=[round(a, 2) for a in rate],
                            tel=[round(rep.pan, 2), round(rep.tilt, 2)] if rep else None,
                            tel_age=round(time.time() - rep.t, 2) if rep else None,
                            stick=(list(st._sent) if (st := getattr(self, "stick", None)) and st.active else None),
                            dets=len(dets))
            if self._rec is not None:
                self._rec_frame(frame, ft, lk, rate)
            with self._vcond:
                self.v = Vision(frame, ft, dets, self.v.seq + 1, word)
                self._vcond.notify_all()
            self.jpeg = self._annotate(frame, dets)
            n += 1
            if time.time() - t0 >= 2:
                self.det_fps, n, t0 = n / (time.time() - t0), 0, time.time()

    def _detect_goal(self, frame: np.ndarray, target: str) -> list:
        """The command's object in this frame: the HSV test detector, or YOLO-World only while it holds the
        command's own word (never a result made with COCO-80: the job ended and gave the list back, or a
        swap is on its way)."""
        act = self.active
        if act is None:
            return []
        if act is not self.det:
            return act.detect(frame)
        want = [target]
        if act.classes != want:  # an unlocked look first: during a swap away from it, no wait on the lock
            return []
        return act.detect(frame, expect=want) or []

    def _goal_dets(self, v: Vision) -> list:
        """A frame's detections for the command now running: none when they were looked for with another
        word (a frame from before this command's word was in force) or the command has ended."""
        return v.dets if v.word is not None and v.word == self.target else []

    def _annotate(self, frame: np.ndarray, dets: list) -> bytes:
        if not self.picking():  # setting up the zone / the calibration: the camera's own picture, nothing drawn
            self.white_drawn = False
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            self._drawn = frame
            return buf.tobytes() if ok else self.jpeg
        img = frame.copy()
        h, w = img.shape[:2]
        g = self.goal
        tx, ty = (g.tx, g.ty) if g else (0.5, 0.5)
        for f in ((1 / 3, 2 / 3) if self.stick.settings.get("showGrid") else ()):  # thirds grid: off unless "Show grid" is on
            cv2.line(img, (int(w * f), 0), (int(w * f), h), (90, 90, 90), 1)
            cv2.line(img, (0, int(h * f)), (w, int(h * f)), (90, 90, 90), 1)
        cv2.drawMarker(img, (int(w * tx), int(h * ty)), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        bx, by = zone_px(TOL_X, TOL_Y, w, h)
        cv2.rectangle(img, (int(w * tx - bx), int(h * ty - by)),
                      (int(w * tx + bx), int(h * ty + by)), (0, 255, 255), 1)
        lk = self.locked
        for d in dets:
            x1, y1, x2, y2 = map(int, d["box"])
            is_lock = lk is not None and d is lk
            col = (0, 0, 255) if is_lock else ((0, 220, 0) if d["conf"] >= MIN_CONF else (0, 140, 140))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if is_lock else 1)
            cv2.putText(img, f'{d["label"]} {d["conf"]:.2f}', (x1 + 3, max(14, y1 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        self._draw_lock(img)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        self._drawn = img  # the picture as drawn, without the debug readout (debug_jpeg draws it on request)
        return buf.tobytes() if ok else self.jpeg

    def debug_jpeg(self) -> bytes:
        """The picture with the debug readout (state, camera fps, detector ms) for ?debug=1: drawn on the
        last drawn picture when asked, so it is always there (not only after the next redraw)."""
        img = self._drawn
        if img is None:
            return self.jpeg
        det_ms = getattr(self.active, "last_ms", 0.0)
        key = (id(img), self.state, round(self.cam.fps_measured), round(det_ms))
        if key != self._debug_key:
            img = img.copy()
            h = img.shape[0]
            cv2.putText(img, f"{self.state}  cam {self.cam.fps_measured:.0f}fps  det {det_ms:.0f}ms",
                        (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                self._debug_key, self.jpeg_debug = key, buf.tobytes()
        return self.jpeg_debug or self.jpeg

    def wait_vision(self, after: int, timeout: float = 1.0) -> Vision:
        with self._vcond:
            self._vcond.wait_for(lambda: self.v.seq > after, timeout)
            return self.v

    # -- lock-on (LOCK-ON-PLAN.md) --------------------------------------------
    def _travel(self, t0: float, t1: float) -> tuple[float, float]:
        """Head travel between t0 and t1 (deg; pan right +, tilt up +): the head's own answers to "where were
        you then?" (HeadDriver.where_now, measured or worked out by its driver; nothing worked out here).
        (0, 0) when the head can't say."""
        a, b = self.head.where_now(t0), self.head.where_now(t1)
        if a is None or b is None:
            return 0.0, 0.0
        return -self._wrap(b[0] - a[0]), b[1] - a[1]  # the pose pan grows to the camera's LEFT

    def _cand_wanted(self) -> bool:
        # a class-based goal (centre / track / search) owns the GPU and the page
        return not (self.lock is None and self._job is not None and self._job.is_alive()) \
            and self.picking() and self.det is not None

    def _cand_loop(self) -> None:
        """~5 Hz: automatic candidate boxes (the one YOLO-World with its COCO-80
        list, no names on screen); with a pad connected, ~3 Hz: what RT
        would grab at the crosshair (the pick rule, MobileSAM included).
        With lockLookFor: on every new picture (one skipped, never queued, while a pass runs), the tracks
        (Tracks) and, with the crosshair, the selected one; nothing while a lock runs (its own tracker's time).
        Nothing while the detector loads or a command holds the list."""
        prev_t, seen, n, t0 = 0.0, -1, 0, time.time()
        warm = not self._own_picker  # the owner's picker is warm already
        while not self._closed.is_set():
            tracking = bool(self.look_for)
            if tracking:
                with self._vcond:
                    self._vcond.wait_for(lambda: self.v.seq != seen, 0.1)
            else:
                time.sleep(0.03)
            lk = self.lock
            if not self._cand_wanted() or self.v.frame is None or (tracking and lk is not None and lk.state != "lost"):
                self.cands, self.preview, self._tracks_key = [], None, None  # searching again: new identities
                seen = self.v.seq  # this picture is dealt with: wait for the next one (else this loop spins while a lock runs)
                continue
            now = time.time()
            if not tracking and now - self._cands_t < 0.2:
                continue
            try:
                if not warm:
                    self.picker.warm()
                    warm = True
                ticket = self.det.last_ticket  # no command running here (_cand_wanted)
                self._lock_settings()
                words = self.look_for
                tracking = bool(words)
                want = split_words(words)[1] if tracking else COCO80  # [] = only face words: not run at all
                if self.det.idle != want:  # lockLookFor changed: the idle list swaps now, or at the command's give_back
                    self.cands, self.preview = [], None
                    self.det.set_idle(want, ticket)
                v = self.v
                if tracking and v.seq == seen:
                    continue
                seen, frame = v.seq, v.frame
                h, w = frame.shape[:2]
                dets = self._find(frame, words) if tracking else self.det.detect(frame, expect=want)
                if dets is None:  # made with a command's word (it is being given back): never used
                    self.cands, self.preview = [], None
                    continue
                if tracking:
                    if self._tracks is None:
                        self._tracks = Tracks()
                    if self._tracks_key != (tuple(words), w, h):
                        self._tracks.reset()
                        self._tracks_key = (tuple(words), w, h)
                    self.cands, self._cands_pic = self._tracks.update(dets, frame, words, self._min_conf), (frame, v.frame_t)
                else:
                    self.cands = lock_candidates(dets, w, h, self._min_conf)
                self._cands_t = time.time()
                n += 1
                if self._cands_t - t0 >= 2:
                    self.cand_hz, n, t0 = n / (self._cands_t - t0), 0, self._cands_t
                lk = self.lock
                if now - self.crosshair_t < 2.5 and (lk is None or lk.state == "lost"):
                    if tracking or now - prev_t >= 0.3:
                        prev_t = now
                        ax, ay, how = self.aim
                        self.preview = {**self._lock_pick(frame, ax * w, ay * h, self.cands, how), "t": now,
                                        "at": (ax, ay), "how": how}
                else:
                    self.preview = None
            except Exception as e:  # noqa: BLE001
                self.say(f"candidates error {e!r}")
                time.sleep(1.0)

    def _find(self, frame: np.ndarray, words: list[str]) -> list[dict] | None:
        """lockLookFor's words in this picture: the face words with YuNet (one pass, smart_tracker/faces.py), the others
        with YOLO-World, each only if there are such words. None = a command holds YOLO-World's list."""
        face, others = split_words(words)
        dets = self.det.detect(frame, expect=others)
        if dets is None or face is None:
            return dets
        return dets + self.faces.detect(frame, face)

    def lock_at(self, nx: float, ny: float, via: str = "click") -> str:
        """Point (normalised 0..1 on the video) -> pick rule -> lock -> follow."""
        if (h := self.hold()) is not None:
            return f"refused: {h}"
        if not self.picking():
            return "refused: the safe zone or the calibration is being set up"
        if self.loading:
            return "refused: the tracker is still loading"
        v = self.v
        if v.frame is None:
            return "no camera frame yet"
        h, w = v.frame.shape[:2]
        x, y = max(0.0, min(1.0, nx)) * w, max(0.0, min(1.0, ny)) * h
        cands = self.cands if time.time() - self._cands_t < 1.0 else []
        if self.look_for and self._tracks is not None and not cands and self.lock is not None:
            # a new press while a lock runs (no tracks are made meanwhile): one detection, new identities
            self._tracks.reset()
            self._tracks_key = None
            dets = self._find(v.frame, self.look_for) or []
            cands, self._cands_pic = self._tracks.update(dets, v.frame, self.look_for, self._min_conf), (v.frame, v.frame_t)
        r = self._lock_pick(v.frame, x, y, cands, via)
        if not r["ok"]:
            self.lock_msg = f"{via}: {r['msg']}"
            self.say(f"lock refused ({via} at {x:.0f},{y:.0f}): {r['msg']}")
            return r["msg"]
        frame, ft = self._cands_pic if r.get("id") is not None else (v.frame, v.frame_t)  # a track: its own picture
        held = self.stick.active  # the stick still deflected at the press: it must not unlock this lock at once
        self.cancel(f"{via}: new lock")  # (its halt() ends manual control)
        if held:
            self.stick.ignore_until_rest()
        self._cancel.clear()
        self.target = None  # the class-based detector stops (the page shows the lock instead)
        self.lock = self.lock_cls(frame, r["box"], ft, r["source"], r.get("label"), log=self.say)
        rec = self._rec_start(f"lock-{via}")
        what = f"{r['label']} box" if r["source"] == "det" else ("outline fallback" if r.get("fallback") else "outline")
        if r.get("id") is not None:
            what = f"{r['label']} track {r['id']}, box {(time.time() - ft) * 1000:.0f} ms old, {len(cands)} in view"
        self.lock_msg = f"locked ({via}, {what}, {r['ms']:.0f} ms)"
        self.say(f"lock: {self.lock_msg} at {x:.0f},{y:.0f} box {[round(b) for b in r['box']]}")
        why = self._follow_refused()
        if why:
            self.lock_msg += f" - head not following: {why}"
            self.say(f"lock: head not following ({why})")
            return self.lock_msg
        self._job = threading.Thread(target=self._run_lock_job, args=(rec,), daemon=True, name="lockjob")
        self._job.start()
        if held:
            self.say("lock: the stick was held at the press - ignored until it is released")
        return self.lock_msg

    def _catch(self, via: str, w: int, h: int) -> dict:
        """The crosshair's catch area (LOCK-ASSIST-PLAN.md) for a pick taken by `via`, as Picker.pick's keyword:
        {"zone": (half-width, half-height) px} = settings.json lockCatchScale times the yellow box (TOL_X x TOL_Y,
        zone_px) around the crosshair; {} = the point alone (the setting 0, or a click: already aimed). The
        preview (the white box) and the grab ask the same, so RT grabs what the white box shows."""
        self._lock_settings()
        if self._catch_k <= 0 or via not in ("rt", "space", "enter"):
            return {}
        bx, by = zone_px(TOL_X, TOL_Y, w, h)
        return {"zone": (self._catch_k * bx, self._catch_k * by)}

    def _lock_pick(self, frame: np.ndarray, x: float, y: float, cands: list[dict], via: str) -> dict:
        """The pick rule for a pick taken by `via` (the white box and the grab alike). Without lockLookFor, or for a
        click: Picker.pick as ever. With it, RT / Space / Enter: the selected track (Tracks.select: of nested
        boxes the inner one the aim point is in, else the nearest outer one, anywhere; "id"); only where there is none, the
        outline rule at the crosshair (MobileSAM, worked out only then; "fallback": True) if settings.json
        lockOutlineFallback is true, else refused."""
        h, w = frame.shape[:2]
        zone = self._catch(via, w, h)
        if not self.look_for or via not in ("rt", "space", "enter"):
            return self.picker.pick(frame, x, y, cands, **zone)
        s = self._tracks.select(cands, x, y, w) if self._tracks is not None else None  # the selected track, anywhere
        if s is not None:
            return {"ok": True, "box": s["box"], "source": "det", "label": s["label"], "id": s["id"],
                    "msg": f"{s['label']} track {s['id']}", "ms": 0.0}
        r = {"ok": False, "box": None, "source": None, "label": None, "msg": "no box here", "ms": 0.0}
        words = " / ".join(self.look_for)
        if not self._fallback:
            return {**r, "msg": f"no {words} here (lockLookFor) - a click locks on to anything"}
        r = self.picker.pick(frame, x, y, [], **zone)
        return {**r, "fallback": True} if r["ok"] else {**r, "msg": f"no {words} here (lockLookFor) and {r['msg']}"}

    def _lock_settings(self) -> None:
        """settings.json's lockCatchScale (_catch), lockLookFor (_cand_loop, _lock_pick), lockMinConf (the candidates:
        _cand_loop, lock_at) and lockOutlineFallback (_lock_pick), read again at most every RELOAD_S; one log line for each change."""
        now = time.time()
        if now - self._lock_set_t < RELOAD_S:
            return
        self._lock_set_t = now
        st = load_settings(SETTINGS_PATH)
        new = st["lockCatchScale"]
        if new != self._catch_k:
            said = f"{new:g} x the yellow box" if new > 0 else "off, the crosshair's point only"
            self.say(f"lock-on: catch area {new:g} = {said} (settings.json lockCatchScale, was {self._catch_k:g})")
            self._catch_k = new
        words = look_for_words(st["lockLookFor"])
        if words != self.look_for:
            said = lambda ws: ", ".join(ws) if ws else "off, the COCO-80 list and outlines"  # noqa: E731
            self.say(f"lock-on: looks for {said(words)} (settings.json lockLookFor, was {said(self.look_for)})")
            self.look_for = words
        new = st["lockMinConf"]
        if new != self._min_conf:
            self.say(f"lock-on: a box counts from a score of {new:g} (settings.json lockMinConf, was {self._min_conf:g})")
            self._min_conf = new
        fb = st["lockOutlineFallback"]
        if fb != self._fallback:
            said = "RT takes an outline where there is no box of lockLookFor's words" if fb else \
                "RT refuses where there is no box of lockLookFor's words"
            self.say(f"lock-on: outline fallback {'on' if fb else 'off'} = {said} (settings.json lockOutlineFallback, "
                     f"was {'on' if self._fallback else 'off'})")
            self._fallback = fb

    def _follow_refused(self) -> str | None:
        f = self._refusing()
        return f"{f.label} ({f.reason})" if f is not None else None

    def unlock(self, why: str = "unlock") -> str:
        self.cancel(why)
        return "unlocked"

    def _run_lock_job(self, rec: dict | None = None) -> None:
        lk = self.lock
        try:
            self.state = "locked"
            result = self._track(Goal("locked target", where="track", track=True), observe=self._lock_observe)
            self.say(result)
            if self.lock is lk and lk is not None and lk.state == "lost":
                self.lock_msg = "lost - pick again (click, Space or the controller's lock button)"
        except Exception as e:  # noqa: BLE001
            self.say(f"lock job error: {e!r}")
        finally:
            self.head.stop()
            self.locked = None
            if self.lock is lk:  # this lock ended by itself (not replaced): a held stick drives again
                self.stick.ignore_until_rest(False)
            if rec is not None:  # only its own recording, not one a newer lock has started
                self._rec_stop(rec)
            if self.state != "idle":
                self.state = self._rest_state()

    def _lock_observe(self, v: Vision):
        lk = self.lock
        if lk is None:
            return "stop", None  # unlocked (STOP, stick, B, a new pick)
        if lk.state == "lost":
            return "lost", None
        if lk.state == "refinding":  # hidden: the follow predicts on its own filter (_track)
            return "coast", None
        x1, y1, x2, y2 = lk.box  # locked = a box (smart_tracker/lock_dam_live.py)
        return "ok", {"label": "lock", "conf": 1.0, "box": lk.box, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2}

    def _draw_lock(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        lk = self.lock
        grey, white, green, yellow, red = (150, 150, 150), (255, 255, 255), (0, 220, 0), (0, 215, 255), (0, 0, 255)
        if lk is None or lk.state == "lost":
            for c in self.cands:
                x1, y1, x2, y2 = map(int, c["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), grey, 1)
        crosshair = time.time() - self.crosshair_t < 2.5
        drew = False
        if crosshair and (lk is None or lk.state == "lost"):
            cx, cy = w // 2, h // 2
            for a, b in (((cx - 22, cy), (cx - 6, cy)), ((cx + 6, cy), (cx + 22, cy)),
                         ((cx, cy - 22), (cx, cy - 6)), ((cx, cy + 6), (cx, cy + 22))):
                cv2.line(img, a, b, white, 2, cv2.LINE_AA)
            p = self.preview
            if p and p.get("how") != self.aim[2]:
                p = None  # the box was for another way of taking it (the pointer left, a stick used): not shown
            if p and p.get("ok") and p.get("box") and p.get("fallback") and time.time() - p["t"] < 1.0:
                # lockLookFor's outline fallback (_lock_pick): dashed white on a dark edge; not "drawn" (no hint, no pulse)
                x1, y1, x2, y2 = map(int, p["box"])
                for col, th in (((0, 0, 0), 4), (white, 2)):
                    for i in range(x1, x2, 10):
                        cv2.line(img, (i, y1), (min(i + 6, x2), y1), col, th)
                        cv2.line(img, (i, y2), (min(i + 6, x2), y2), col, th)
                    for i in range(y1, y2, 10):
                        cv2.line(img, (x1, i), (x1, min(i + 6, y2)), col, th)
                        cv2.line(img, (x2, i), (x2, min(i + 6, y2)), col, th)
            elif p and p.get("ok") and p.get("box") and time.time() - p["t"] < 1.0:
                x1, y1, x2, y2 = map(int, p["box"])
                cv2.rectangle(img, (x1, y1), (x2, y2), white, 2)  # no label: the page shows the button's picture
                drew = True
        self.white_drawn = drew
        if lk is None:
            return
        yel = self.yellow
        if yel is not None and lk.state != "lost":  # the follow's prediction while the lock re-finds
            px, py, sw, sh = yel
            x1, y1, x2, y2 = int(px - sw / 2), int(py - sh / 2), int(px + sw / 2), int(py + sh / 2)
            for i in range(x1, x2, 8):  # dashed
                cv2.line(img, (i, y1), (min(i + 4, x2), y1), yellow, 2)
                cv2.line(img, (i, y2), (min(i + 4, x2), y2), yellow, 2)
            for i in range(y1, y2, 8):
                cv2.line(img, (x1, i), (x1, min(i + 4, y2)), yellow, 2)
                cv2.line(img, (x2, i), (x2, min(i + 4, y2)), yellow, 2)
            text = f"re-finding {lk.refind_left():.1f} s" if lk.state == "refinding" else "hidden"
            cv2.putText(img, text, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, yellow, 1, cv2.LINE_AA)
            return
        if lk.state == "locked":
            if lk.box is not None:
                x1, y1, x2, y2 = map(int, lk.box)
                k = max(5, min(x2 - x1, y2 - y1) // 3)
                for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                    cv2.line(img, (px, py), (px + dx * k, py), green, 2)
                    cv2.line(img, (px, py), (px, py + dy * k), green, 2)
                cv2.putText(img, "LOCKED", (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, green, 1, cv2.LINE_AA)
            return
        sw, sh = lk.size
        px, py = lk.pred  # where it was last seen (the follow's prediction is the yellow box, above)
        x1, y1, x2, y2 = int(px - sw / 2), int(py - sh / 2), int(px + sw / 2), int(py + sh / 2)
        col = yellow if lk.state == "refinding" else red
        for i in range(x1, x2, 8):  # dashed
            cv2.line(img, (i, y1), (min(i + 4, x2), y1), col, 2)
            cv2.line(img, (i, y2), (min(i + 4, x2), y2), col, 2)
        for i in range(y1, y2, 8):
            cv2.line(img, (x1, i), (x1, min(i + 4, y2)), col, 2)
            cv2.line(img, (x2, i), (x2, min(i + 4, y2)), col, 2)
        text = (f"re-finding {lk.refind_left():.1f} s" if lk.state == "refinding" else "lost - pick again")
        cv2.putText(img, text, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    def debug_view(self) -> dict:
        """Internals /state does not show: why did the follow do that? (marks)"""
        lk = self.lock
        li = None
        if lk is not None:
            li = {**lk.view(), "size": [round(v, 1) for v in lk.size], "size0": [round(v, 1) for v in lk.size0],
                  "t_seen_ago": round(time.time() - lk.t_seen, 2), "misses": lk.misses, "steady": lk.steady,
                  "n": lk.n,
                  "events_all": [{"t": round(e.t - lk.t0, 2), "kind": e.kind, **e.info} for e in lk.events]}
        job = self._job
        return {"lock": li, "track_live": self.track_live, "track_stats": self.track_stats,
                "locked_det": self.locked, "goal": vars(self.goal) if self.goal is not None else None,
                "job_alive": bool(job and job.is_alive()), "cancel_set": self._cancel.is_set(),
                "pan_ref": self.pan_ref, "head_pose": (list(w[:2]) if (w := self.head.wait_rest(0)) else None),
                "head_status": self.head.status(), "air_rate": self.head.air_rate(),
                "where_now": self.head.where_now(),
                "candidates": self.cands, "preview": self.preview,
                "vision": {"seq": self.v.seq, "frame_t": self.v.frame_t, "dets": self.v.dets,
                           "size": list(self.v.frame.shape[:2][::-1]) if self.v.frame is not None else None}}

    def mark(self, state: dict, via: str = "") -> tuple[int, str]:
        """Save a debug mark (smart_tracker/marks.py): state + internals, annotated and raw
        frames at full resolution, the last RECENT_S of per-frame records."""
        f = self.v.frame
        raw = None
        if f is not None:
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            raw = buf.tobytes() if ok else None
        try:
            internal = self.debug_view()
        except Exception as e:  # noqa: BLE001 - a mark must never fail on a racy internal
            internal = {"error": repr(e)}
        n, d = self.marks.write({**state, "internal": internal}, self.recent.last(), self.jpeg, raw, via=via)
        self.say(f"MARK #{n} ({via or 'page'}) -> {d}")
        return n, str(d)

    def lock_view(self) -> dict:
        p = self.preview
        return {"lock": self.lock.view() if self.lock else None, "msg": self.lock_msg,
                "candidates": len(self.cands), "candidates_hz": round(self.cand_hz, 1), "crosshair": time.time() - self.crosshair_t < 2.5,
                "preview": ({"ok": p["ok"], "msg": p["msg"], "box": [round(b) for b in p["box"]] if p.get("box") else None,
                             "source": p.get("source"), "drawn": self.white_drawn,
                             "at": [round(v, 3) for v in p.get("at", (0.5, 0.5))], "how": p.get("how", "rt")} if p else None),
                "red_dot_detector": "on" if self.red_enabled else "off",
                "recording": self._rec["name"] if self._rec else None}

    # -- per-frame recorder (bench evidence: raw video + per-frame lock/track CSV)
    def _rec_start(self, tag: str) -> dict | None:
        import os
        if os.environ.get("SPIKE_REC", "0") != "1":  # off unless asked for: it saves the picture
            return None
        self._rec_stop()
        os.makedirs("logs", exist_ok=True)
        name = time.strftime(f"logs/rec-%Y%m%d-%H%M%S-{tag}")
        rec = {"name": name, "vw": None, "csv": open(name + ".csv", "w"), "n": 0, "t0": time.time()}
        rec["csv"].write("i,frame_t,mode,state,x1,y1,x2,y2,pred_x,pred_y,score,crowded,pan_dps,tilt_dps,"
                         + ",".join(FOLLOW_REC_COLS + SCORE_REC_COLS + VER_REC_COLS + REWIND_REC_COLS + ZOOMOUT_REC_COLS
                                    + STICKY_REC_COLS) + "\n")
        with self._rec_lock:
            self._rec = rec
        return rec

    def _rec_frame(self, frame: np.ndarray, ft: float, lk, rate: tuple[float, float]) -> None:
        with self._rec_lock:  # a stop / start on another thread waits for this frame
            r = self._rec
            if r is None:
                return
            if time.time() - r["t0"] > REC_MAX_S:
                self._rec_stop()
                return
            if r["vw"] is None:
                h, w = frame.shape[:2]
                r["vw"] = cv2.VideoWriter(r["name"] + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            r["vw"].write(frame)
            if lk is not None:
                b = lk.box or (None,) * 4
                row = (r["n"], f"{ft:.3f}", "lock", lk.state, *[f"{x:.1f}" if x is not None else "" for x in b],
                       f"{lk.pred[0]:.1f}", f"{lk.pred[1]:.1f}", f"{lk.score:.2f}", 0)  # crowded: v4b only, kept as 0
            else:
                d = self.locked
                b = d["box"] if d else (None,) * 4
                row = (r["n"], f"{ft:.3f}", "class", self.state.split(" ")[0],
                       *[f"{x:.1f}" if x is not None else "" for x in b], "", "", f"{d['conf']:.2f}" if d else "", 0)
            fr = self.follow_rec or ("",) * len(FOLLOW_REC_COLS)
            sc = [getattr(lk, k, None) for k in ("obj_score", "mask_iou", "vit_score")] if lk is not None else [None] * 3
            sc = [f"{x:.3f}" if x is not None else "" for x in sc]
            sk = self.sticky_rec or ("",) * len(STICKY_REC_COLS)
            r["csv"].write(",".join(map(str, row)) + f",{rate[0]:.2f},{rate[1]:.2f},"
                           + ",".join(map(str, (*fr, *sc, self.follow_ver or ""))) + ","
                           + ",".join((f"{kf:.3f}" if (kf := getattr(lk, "t_keyframe", None)) is not None else "",
                                       *self.rewind_rec)) + ","
                           + ",".join((f"{zx:.3f}" if (zx := self.zoom.x_at(ft) if self.zoom is not None else None)
                                       else "", *self.zoomout_rec, *sk)) + "\n")
            r["n"] += 1

    def _rec_stop(self, rec: dict | None = None) -> None:
        """Ends the recording `rec` if it is still the current one; with None, the current one."""
        with self._rec_lock:
            if rec is not None and rec is not self._rec:
                return
            r, self._rec = self._rec, None
        if r is None:
            return
        try:
            if r["vw"] is not None:
                r["vw"].release()
            r["csv"].close()
        except Exception:  # noqa: BLE001
            pass
        if r["n"]:
            print(f"[rec] {r['name']}.mp4/.csv ({r['n']} frames)", flush=True)

    # -- commands ------------------------------------------------------------
    def go(self, goal: Goal, said: str | None = None) -> str:
        """Place the goal's object in the picture (centre / a third), or follow it (goal.track); the
        commands come here from smart_tracker/commands.py. `said`: what was typed or heard (the log)."""
        text = said or (f"follow the {goal.obj}" if goal.track else f"{goal.obj} to {goal.where}")
        if (h := self.hold()) is not None:
            return f"refused: {h}"
        if (r := self._refuse_fault(f'"{text.strip()}"')):
            return r
        red = bool(RED_DOT_RE.search(goal.obj) and self.red_enabled)
        if self.det is None and not red:
            return "refused: the tracker is still loading"
        # the new command's ticket before the old one ends: its give_back then does nothing (no swap to
        # COCO-80 and straight back)
        ticket = self.det.ticket() if self.det is not None else 0
        self.cancel("new command", give_back=False)
        self._cancel.clear()
        self._ticket = ticket
        if red:
            self.active = self.red
            self.say("using the HSV red-blob TEST detector (track-target rig), not YOLO-World")
            self._give_back(ticket)  # the HSV detector: the YOLO-World list stays (or goes back to) COCO-80
        else:
            self.active = self.det
            t0 = time.time()
            if not self.det.borrow(ticket, [goal.obj]):
                return "cancelled"  # a newer command came meanwhile
            print(f"[vocab] \"{goal.obj}\" in force ({time.time() - t0:.2f} s)", flush=True)
            if self._cancel.is_set():  # Stop (the stick, a lock…) while the word went in: it gives it back
                return "cancelled"
        if RED_DOT_RE.search(goal.obj) and not self.red_enabled:
            self.say("red-dot test detector is OFF: YOLO-World it is")
        self.target, self.goal = goal.obj, goal
        rec = self._rec_start("track") if goal.track else None
        self.say(f'"{text.strip()}" -> "{goal.obj}" to {goal.where}')
        self._job = threading.Thread(target=self._run_job, args=(goal, ticket, rec), daemon=True, name="job")
        self._job.start()
        return f'"{goal.obj}" -> {goal.where}'

    def _give_back(self, ticket: int) -> None:
        """The detector's list back to its idle list (COCO-80, or lockLookFor's words) after the command with this
        ticket (on its own thread: Stop answers at once; the swap takes ~0.3-0.6 s, the candidate boxes are back after
        it). A newer command's ticket makes it do nothing."""
        det = self.det
        if det is None or det.idle is None or det.classes == det.idle:
            return

        def run():
            t0 = time.time()
            try:
                if det.give_back(ticket):
                    print(f"[vocab] {idle} again ({time.time() - t0:.2f} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                self.say(f"detector: back to {idle} failed {e!r}")
        idle = "COCO-80" if det.idle == COCO80 else ", ".join(det.idle) or "no words (only faces are looked for)"
        threading.Thread(target=run, daemon=True, name="vocab").start()

    def cancel(self, why: str = "stop", give_back: bool = True) -> None:
        self._cancel.set()
        # the goal ends: its object's box is no longer drawn (it stays after centring until here; zooming
        # doesn't come here). A new command sets its own right after.
        self.target, self.goal = None, None
        if self.lock is not None:
            self.lock = None
            self.lock_msg = f"unlocked ({why})"
            self.say(f"lock: unlocked ({why})")
        self.stick.halt()  # STOP / a new command / bridge end manual control too
        try:
            self.head.stop()
        finally:
            if self._job and self._job.is_alive() and threading.current_thread() is not self._job:
                self._job.join(timeout=1.0)
            if not self.resting() and why:
                self.say(f"stopped ({why})")
            self.state = self._rest_state()
            self._rec_stop()
            if give_back:  # Stop, the stick, a lock, a jog, a camera switch: the command's word goes
                self._give_back(self._ticket)

    def _run_job(self, goal: Goal, ticket: int = 0, rec: dict | None = None) -> None:
        try:
            self.state = "tracking" if goal.track else "centring"
            result = self._track(goal) if goal.track else self._centre(goal)
            self.say(result)
        except Exception as e:  # noqa: BLE001
            result = f"error: {e!r}"
            self.say(result)
        finally:
            self.last_job = (goal, str(result))
            if goal.track and not self._cancel.is_set():  # ended by itself (lost, error), not by stick / unlock
                self.follow_end = {"n": self.follow_end["n"] + 1, "why": str(result)[:200], "t": time.time()}
            self.head.stop()
            self.locked = None
            if rec is not None:  # only its own recording, not one a newer command or lock has started
                self._rec_stop(rec)
            if self.state != "idle":
                self.state = self._rest_state()
            self._give_back(ticket)  # ended by itself (found / centred / lost / timeout / an error), or cancelled

    # -- the closed loop -------------------------------------------------------
    def _pick(self, dets: list, prev: tuple[float, float] | None, w: int, h: int) -> dict | None:
        good = [d for d in dets if d["conf"] >= MIN_CONF]
        if not good:
            return None
        if prev is None:
            return good[0]  # highest confidence
        best = good[0]["conf"]
        near = [d for d in good if d["conf"] >= 0.5 * best]
        return min(near, key=lambda d: (d["cx"] - prev[0]) ** 2 / w**2 + (d["cy"] - prev[1]) ** 2 / h**2)

    def _first_sighting(self, obj: str, deadline: float) -> dict | None:  # noqa: C901
        """Like a person: (a) look where we are; (b) glance at where we last saw
        it, then nearby; (c) sweep, nearest-first in pan and tilt rows."""
        d = self._look(3)
        if d:
            return d
        self.state = "searching"
        mem = self.memory.get(obj)
        if mem and self.head.wait_rest(0) is not None:
            self.say(f'remembered "{obj}" at pan {mem["pan"]:.0f} deg tilt {mem["tilt"]:.0f} deg '
                     f'({self._ago(mem["t"])}) -> glancing there')
            t_g = time.time()
            self._goto(mem["pan"], mem["tilt"])
            d = self._look_here(obj, 5, settle=0.5, since=self._goto_end)
            if d:
                h, w = self.v.frame.shape[:2]
                ex, ey = d["cx"] / w - 0.5, d["cy"] / h - 0.5
                self.glance_errors.append((ex, ey))
                self.say(f'glance landed: "{obj}" at {ex*100:+.1f}% x, {ey*100:+.1f}% y from centre '
                         f'({(ex*ex+ey*ey) ** 0.5 * 100:.1f}% landing error, {time.time() - t_g:.1f}s)')
                self.state = "centring"
                return d
            self.say(f'"{obj}" is not where I last saw it - checking nearby')
            for dp, dt in ((-25, 0), (25, 0), (0, 15), (0, -15)):
                if self._cancel.is_set():
                    return None
                self._goto(mem["pan"] + dp, mem["tilt"] + dt)
                d = self._look_here(obj, 4, since=self._goto_end)
                if d:
                    self.say(f'found "{obj}" near its old spot ({dp:+d} deg pan, {dt:+d} deg tilt)')
                    self.state = "centring"
                    return d
        self.say(f'"{obj}" not in view - sweeping (nearest first, {len(SEARCH_TILT_ROWS)} tilt rows)')
        start = self._rest_pose()
        if start is None:
            return None
        # stops every SEARCH_STEP_DEG from the start pose, anywhere inside the
        # cable window (so a start near one end of it sweeps the other way)
        n = int(2 * PAN_WINDOW_DEG / SEARCH_STEP_DEG)
        s_off = self.pan_offset(start[0])
        pts = [(k * SEARCH_STEP_DEG, r) for r in SEARCH_TILT_ROWS for k in range(-n, n + 1)
               if not (k == 0 and r == 0.0) and self._tilt_inside(start[1] + r)
               and abs(s_off + k * SEARCH_STEP_DEG) <= PAN_STOP_LIMIT]
        # greedy nearest-neighbour tour from the start pose (pan offsets in
        # camera-right degrees; a person turns to the nearest unchecked spot)
        here = (0.0, 0.0)
        tour = []
        while pts:
            nxt = min(pts, key=lambda q: abs(q[0] - here[0]) + 1.5 * abs(q[1] - here[1]) + 0.01 * abs(q[0]))
            pts.remove(nxt)
            tour.append(nxt)
            here = nxt
        for off_pan, off_tilt in tour:
            if self._cancel.is_set() or time.time() > deadline:
                return None
            self._goto(start[0] - off_pan, start[1] + off_tilt)
            p = self.head.wait_rest(0)
            print(f"[search] stop {off_pan:+.0f}/{off_tilt:+.0f} deg from start -> pose "
                  f"{p[0]:.1f}/{p[1]:.1f}" if p else f"[search] stop {off_pan:+.0f}/{off_tilt:+.0f}: no pose", flush=True)
            d = self._look_here(obj, 4, since=self._goto_end)
            if d:
                self.say(f'found "{obj}" at sweep offset {off_pan:+.0f} deg pan, {off_tilt:+.0f} deg tilt')
                self.state = "centring"
                return d
        self._goto(*start)
        return None

    # -- object memory -------------------------------------------------------
    def _load_memory(self) -> dict:
        import json, os
        try:
            with open(MEMORY_FILE) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save_memory(self) -> None:
        import json, os
        os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
        with open(MEMORY_FILE, "w") as f:
            json.dump(self.memory, f, indent=1)

    def remember(self, label: str, d: dict, w: int, h: int, how: str) -> None:
        """Store where the object IS (its own pan/tilt, from the head's rest
        pose + where it sits in the frame), not just where the head was."""
        pose = self.head.wait_rest(0)
        if pose is None or label is None or RED_DOT_RE.search(label):
            return
        ex, ey = d["cx"] / w - 0.5, d["cy"] / h - 0.5
        a = self.img_deg(d["cx"], d["cy"], w, h, time.time(), self.phi(pose_tilt=pose[1]))
        if a is None:
            return
        pan = (pose[0] - a[0]) % 360   # telemetry pan grows to the camera's left
        tilt = pose[1] + a[1]
        self.memory[label] = {"pan": round(pan, 1), "tilt": round(tilt, 1), "fx": round(ex + 0.5, 3),
                              "fy": round(ey + 0.5, 3), "head_pan": pose[0], "head_tilt": pose[1],
                              "conf": d["conf"], "t": time.time(), "how": how}
        self._save_memory()

    @staticmethod
    def _ago(t: float) -> str:
        s = time.time() - t
        return f"{s:.0f} s ago" if s < 90 else (f"{s / 60:.0f} min ago" if s < 5400 else f"{s / 3600:.1f} h ago")

    def memory_view(self) -> list[dict]:
        return [{"label": k, "pan": v["pan"], "tilt": v["tilt"], "ago": self._ago(v["t"]), "how": v.get("how")}
                for k, v in sorted(self.memory.items(), key=lambda kv: -kv[1]["t"])]

    @staticmethod
    def _wrap(d: float) -> float:
        return ((d + 180) % 360) - 180

    def pan_offset(self, pan: float) -> float:
        """Unwrapped camera-right degrees from the cable reference (PAN_WINDOW_DEG).
        Tracks across calls so +-180 stays unambiguous (moves between two
        calls are far below 180 deg)."""
        if self.pan_ref is None:
            self.pan_ref = pan
            self.say(f"cable reference pan {pan:.1f} deg (moves stay within +-{PAN_WINDOW_DEG:.0f} deg of it)")
        if self._pan_last is None:
            off = self._wrap(self.pan_ref - pan)
        else:
            off = self._pan_last[1] + self._wrap(self._pan_last[0] - pan)
        self._pan_last = (pan, off)
        return off

    def _goto(self, pan: float, tilt: float) -> tuple[float, float] | None:
        """Turn so the camera points at (pan, tilt) (telemetry frame). Open-loop
        timed moves from the current rest pose; the pan goes the way round that
        keeps the cable inside its window (never the short way across it) and
        the target is clipped to +-PAN_STOP_LIMIT. Returns the move made; _goto_end: when its motion ended."""
        self._goto_end = None
        pose = self._rest_pose()
        if pose is None:
            return None
        cur = self.pan_offset(pose[0])
        tgt = cur + self._wrap(pose[0] - pan)   # camera-right degrees, short way...
        if abs(tgt) > PAN_WINDOW_DEG:            # ...unless that crosses the cable limit
            tgt -= 360 if tgt > 0 else -360
        tgt = max(-PAN_STOP_LIMIT, min(PAN_STOP_LIMIT, tgt))
        dpan = tgt - cur
        dtilt = self._tilt_clamp(tilt) - pose[1]
        if abs(dpan) > 0.5:
            # a move may exceed 180 deg: re-anchor the unwrap on where it is meant to land
            self._pan_last = ((pose[0] - dpan) % 360, tgt)
        mp, mt = (dpan if abs(dpan) > 0.5 else 0.0), (dtilt if abs(dtilt) > 0.5 else 0.0)
        if mp or mt:
            m = self.head.move_by(mp, mt, cancel=self._cancel.is_set)  # pan, then tilt, then at rest
            self._goto_end = m.trace[-1][0] if m.trace else None
        return dpan, dtilt

    def _tilt_inside(self, tilt: float) -> bool:
        """Is this pose tilt inside the head's room (always, when it has no tilt limit)?"""
        tr = self.head.room().tilt
        return tr is None or tr[0] <= tilt <= tr[1]

    def _tilt_clamp(self, tilt: float) -> float:
        tr = self.head.room().tilt
        return tilt if tr is None else max(tr[0], min(tr[1], tilt))

    def _rest_pose(self, timeout: float = 1.5) -> tuple[float, float] | None:
        """The head at rest and where (its own wait_rest), within timeout or until cancelled."""
        w = self.head.wait_rest(timeout, cancel=self._cancel.is_set)
        return None if w is None else (w.pan, w.tilt)

    def _look_here(self, obj: str, frames: int = 4, settle: float = 0.6, since: float | None = None) -> dict | None:
        """Look after a stop; the settle pause counts from `since` (when the motion ended), else from now."""
        if since is not None:
            settle = max(0.0, settle - (time.time() - since))
        d = self._look(frames, settle=settle)
        if d and self.v.frame is not None:
            h, w = self.v.frame.shape[:2]
            self.remember(obj, d, w, h, "search")
        return d

    def jog(self, pan_deg: float, tilt_deg: float) -> str:
        """Turn the head by this much (the arrow keys' taps, the bench): the head's own move_by()."""
        if (h := self.hold()) is not None:
            return f"refused: {h}"
        if (r := self._refuse_fault("jog")):
            return r
        self.cancel("jog")
        self._cancel.clear()
        self.state = "jogging"

        def run():
            try:
                self.head.move_by(pan_deg, tilt_deg, cancel=self._cancel.is_set)
            finally:
                self.head.stop()
                self.state = self._rest_state()
        self._job = threading.Thread(target=run, daemon=True, name="jog")
        self._job.start()
        return f"jog pan {pan_deg:+.0f} tilt {tilt_deg:+.0f} deg"

    def _look(self, frames: int, settle: float = 0.0) -> dict | None:
        if settle:
            time.sleep(settle)
        v = self.v
        for _ in range(frames):
            v = self.wait_vision(v.seq)
            if v.frame is None:
                continue
            h, w = v.frame.shape[:2]
            d = self._pick(self._goal_dets(v), None, w, h)
            if d:
                self.locked = d
                return d
        return None

    def _centre(self, goal: Goal) -> str:
        obj = goal.obj
        t_start = time.time()
        deadline = t_start + TIMEOUT_S
        d = self._first_sighting(obj, time.time() + 150)  # search has its own budget
        if not d:
            return f'"{obj}" not found'
        deadline = time.time() + TIMEOUT_S
        prev = (d["cx"], d["cy"])
        last_seen = time.time()
        inside = 0
        last_cmd: tuple[float, float] | None = None
        v = self.v
        while True:
            if self._cancel.is_set():
                return "cancelled"
            if time.time() > deadline:
                return f"timeout after {TIMEOUT_S:.0f}s (not centred)"
            v = self.wait_vision(v.seq)
            if v.frame is None:
                continue
            h, w = v.frame.shape[:2]
            d = self._pick(self._goal_dets(v), prev, w, h)
            self.locked = d
            if d is None:
                # brief miss (motion blur / object half out of frame): keep the
                # last command for COAST_S, it is usually bringing it into view
                if last_cmd is not None and time.time() - last_seen < COAST_S:
                    self.head.drive(*last_cmd, ceiling=True)
                else:
                    self.head.stop()
                if time.time() - last_seen > LOST_S:
                    return f'lost "{obj}"'
                continue
            last_seen = time.time()
            prev = (d["cx"], d["cy"])
            # object must land on the goal point; camera turns toward the error
            ex = d["cx"] / w - goal.tx
            ey = d["cy"] / h - goal.ty
            tol, dead = zone_px(TOL_X, TOL_Y, w, h), zone_px(DEAD_X, DEAD_Y, w, h)
            if abs(ex * w) < tol[0] and abs(ey * h) < tol[1]:
                self.head.stop()
                last_cmd = None
                inside += 1
                if inside >= DONE_FRAMES:
                    took = time.time() - t_start
                    if self._rest_pose(1.0) is not None:  # head settled: pose is real
                        self.remember(obj, d, w, h, "centred")
                    return f'"{obj}" in {goal.where} (err {ex*100:+.1f}% x, {ey*100:+.1f}% y, conf {d["conf"]:.2f}, {took:.1f}s)'
                continue
            inside = 0
            # desired angular rate so we'd arrive in LOOKAHEAD_S; the head turns at its fastest speed not
            # above it (ceiling: never overshoot)
            a, g = (self.img_deg(d["cx"], d["cy"], w, h, v.frame_t), self.img_deg(goal.tx * w, goal.ty * h, w, h, v.frame_t))
            if a is None or g is None:  # zoom fault: no guessed conversion
                self.head.stop()
                last_cmd = None
                continue
            pan_rate = 0.0 if abs(ex * w) < dead[0] else (a[0] - g[0]) / LOOKAHEAD_S
            tilt_rate = 0.0 if abs(ey * h) < dead[1] else (a[1] - g[1]) / LOOKAHEAD_S
            self.head.drive(pan_rate, tilt_rate, ceiling=True)
            last_cmd = (pan_rate, tilt_rate)
            self.state = f"centring {ex*100:+.0f}%,{ey*100:+.0f}%"

    # -- continuous tracking ---------------------------------------------------
    def _track(self, goal: Goal, observe=None) -> str:
        """Follow until stop / new command (FOLLOW-PLAN.md). Per frame: the
        target's box (the lock, or the detection nearest the last sighting)
        -> its edges as angles = head angle the image shows (the head's where_now(), the picture
        delay late: the calibration's measured shift, else the head's limits.picture_delay_s)
        + image offset -> smart_tracker.follow (edge
        Kalman filter: the whole subject's centre also while an occluder holds
        one edge; outlier gate; dead zone + damped, acceleration-limited control with
        the reversal rule) -> joystick. Class-based tracking (observe None):
        a miss predicts; after COAST_S the head stops; lost after
        TRACK_LOST_S. Lock-on: the lock re-finding (hidden) ->
        predict only on the filter's own head-angle track (Follow.track:
        constant rate for coastFullS, down to 0 at coastMaxS), the yellow box
        on that prediction; then hold still and keep looking until the lock
        gives up (refindGiveUpS)."""
        TRACK_LOST_S, MAX_S = 1.5, 0.0  # MAX_S 0 = no time limit: follow until unlock / stick / a driver safety
        obj = goal.obj
        if observe is None:
            d = self._first_sighting(obj, time.time() + 40)
        else:  # lock-on: the target is whatever the lock holds (smart_tracker/lock_dam_live.py)
            d = observe(self.v)[1]
            if d is None:
                v0 = self.wait_vision(self.v.seq)
                d = observe(v0)[1]
        if not d:
            return f'"{obj}" not found'
        mode = "tracking" if observe is None else "locked"
        self.state = mode
        if observe is not None:
            self._sticky_new()
        t_start = time.time()
        import os
        os.makedirs("logs", exist_ok=True)  # per-frame trace for offline analysis; logs/ is gitignored
        trace_path = time.strftime("logs/track-%Y%m%d-%H%M%S.csv")
        trace = open(trace_path, "w")
        trace.write("t,ex,ey,step,est_pan,est_tilt,rate_pan,rate_tilt,e_pan,e_tilt,want_pan,want_tilt,follow\n")
        head_path = trace_path.replace("logs/track-", "logs/head-", 1)  # the head link's events (HeadLinkLog)
        hlog = HeadLinkLog(head_path, self.head)
        lat = self.picture_delay_s if self.picture_delay_s is not None else self.head.limits.picture_delay_s
        # where lat came from, recorded per run (_record_run); an override of lat sets this next to it
        lat_source = "calibration" if self.picture_delay_s is not None else "head default"
        lat_base, base_source = lat, lat_source  # what an unset followDelayS is, also mid-run
        who = f'"{self.camera_name}"' if self.camera_name else "the camera"

        def cam_delays() -> dict:  # the camera's own (Spike.camera_delays), {key: s or None}; never raises
            try:
                got = self.camera_delays() if self.camera_delays is not None else None
            except Exception as e:  # noqa: BLE001 - the defaults rather than no follow
                print(f"[track] {who}'s delays not read: {e!r}", flush=True)
                got = None
            return {k: (got or {}).get(k) for k in CAMERA_DELAY_KEYS}
        cd0 = cam_delays()
        try:  # global delay keys left in settings.json: ignored (CAMERA-DELAY-PLAN.md point 2), said once here
            import json as _json
            with open(SETTINGS_PATH) as f_:
                raw = _json.load(f_)
            stale = [k for k in CAMERA_DELAY_KEYS if isinstance(raw, dict) and k in raw]
        except (OSError, ValueError):
            stale = []
        if stale:
            print(f"[track] settings.json {', '.join(stale)} ignored: the delays belong to the camera now "
                  f"(./smart-tracker camera set NAME KEY VALUE)", flush=True)
        dft = {"followDelayS": (lat, lat_source)}
        print(f"[track] {who}'s delays: " + ", ".join(
            f"{k} {v:.3f} s (set)" if v is not None else f"{k} {dft[k][0]:.3f} s (default: {dft[k][1]})"
            for k, v in cd0.items()), flush=True)
        over = cd0["followDelayS"] or 0.0
        print(f"[track] picture delay {over if over > 0 else lat:.3f} s "
              f"({'camera followDelayS' if over > 0 else lat_source}; calibration {lat:.3f} s)", flush=True)
        if over > 0:
            lat, lat_source = over, "camera followDelayS"
        fr0 = self.v.frame
        h0, w0 = fr0.shape[:2] if fr0 is not None else (self.optics.frame[1], self.optics.frame[0])
        f0 = self.optics.f_at(time.time(), w0, h0) or self.optics.for_size(w0, h0).f_px
        ppd = lambda f: (f[0] * math.pi / 180, f[1] * math.pi / 180)  # noqa: E731 - px per deg at the centre
        # followVersion: "classic" (smart_tracker/follow.py, the default) or "v3plain" (smart_tracker/follow3.py, experimental).
        # Read at the start and again while tracking: a change switches the follow at the next frame the target is seen,
        # without dropping the lock (switch_to). Both follows exist for the whole run, each with its own axis settings
        # (rescale changes them in place) and its own picture delay: classic the camera's followDelayS, v3plain the
        # calibration's command -> picture delay per axis. Both follows' head angle for the picture is kept current
        # every frame (cams), so a switch starts the new follow from this frame's estimate.
        st0 = load_settings(SETTINGS_PATH)
        # zoom out when unsure (smart_tracker/zoomout.py): locks only, with a zoom; settings.json zoomOutOn, read at the start
        zo = zoomout_mod.ZoomOut() if observe is not None and self.zoom is not None and st0["zoomOutOn"] else None
        self.zoomout = zo
        if observe is not None and self.zoom is not None:
            print(f"[track] zoom out when unsure {'on' if zo else 'off'} (zoomOutOn): p {zoomout_mod.P_OUT:g} "
                  f"(k {zoomout_mod.K_P:.2f}) or the operator's own margin, whole moves >= x{zoomout_mod.R_MIN:g}, "
                  f"back in to the size before once the lock is steady (sticky zoom's return)", flush=True)

        def kept(key: str, v, lo: float, hi: float) -> float:  # a follow setting, kept to its range
            c = min(hi, max(lo, float(v)))
            if c != float(v):
                print(f"[track] {key} {float(v):g} is outside {lo:g}..{hi:g}: using {c:g}", flush=True)
            return c
        DEAD_KEYS = ("followDeadZonePan", "followDeadZoneTilt")  # the framing dead zone (smart_tracker/follow.py dead_frac)
        set_dead_frac(*(kept(k, st0[k], 0.0, DEAD_FRAC_MAX) for k in DEAD_KEYS))
        VDEAD_KEYS = ("followSpeedDeadZonePan", "followSpeedDeadZoneTilt")  # the velocity dead zone (vdead_frac)
        set_vdead_frac(*(kept(k, st0[k], 0.0, DEAD_FRAC_MAX) for k in VDEAD_KEYS))
        cfgs = lambda: axis_cfgs_f(ppd(f0), (w0, h0), *self.head.limits.max_dps)  # noqa: E731 - a fresh pair each
        # v3plain runs on every head: the calibration's command -> picture delay per axis (an axis not measured: the
        # calibration's picture delay, else the head's, lat_base); a head that keeps no sent commands: classic's head
        # angle and classic's delay (followDelayS included)
        cd3 = tuple(self.command_delay_s or (None, None))
        fol_3p = Follow3Plain(*cfgs(), lat, self.coast_full_s, self.coast_max_s,
                              delays=tuple(float(x) if x is not None else lat_base for x in cd3), shift_s=lat_base,
                              smooth=min(1.0, float(st0.get("followSmooth", 0.25))))
        v3_sent = fol_3p.use_head(self.head)
        fols = {"classic": Follow(*cfgs(), lat, self.coast_full_s, self.coast_max_s), "v3plain": fol_3p}
        # each follow's picture delay and its source; unset = the calibration's, else the head's (lat_base)
        dl = {"classic": [lat, lat_source],
              "v3plain": [fol_3p.delays[0], "calibration" if cd3[0] is not None else base_source] if v3_sent else
              [lat, lat_source]}
        by_camera = ("classic",) if v3_sent else ("classic", "v3plain")  # the follows whose delay followDelayS sets
        refused = "classic"  # the last followVersion that is neither, said once

        def follow_of(fv) -> str:  # the setting followVersion -> the follow that runs
            nonlocal refused
            if fv in tuple(fols):
                refused = "classic"
                return fv
            if fv != refused:
                print(f"[track] followVersion {fv!r} is not one of {', '.join(fols)}: classic runs", flush=True)
                refused = fv
            return "classic"

        unmeasured = "the calibration's picture delay" if base_source == "calibration" else base_source

        def v3_text() -> str:  # what v3plain runs with (start, switch lines)
            if not v3_sent:
                return (f"followSmooth {fol_3p.smooth:.2f}, picture delay {dl['v3plain'][0]:.3f} s "
                        f"({dl['v3plain'][1]}); the head keeps no sent commands: classic's head angle")
            return f"followSmooth {fol_3p.smooth:.2f}, command -> picture delay " + ", ".join(
                f"{a} {d:.3f} s ({'calibration' if c is not None else 'not measured: ' + unmeasured})"
                for a, d, c in zip(("pan", "tilt"), fol_3p.delays, cd3))
        ver = follow_of(st0.get("followVersion"))
        fol = fols[ver]
        lat, lat_source = dl[ver]
        self.follow_ver = ver
        print("[track] follow " + (f"{ver}, {v3_text()}" if ver == "v3plain" else ver), flush=True)
        run_rec = self._record_run(trace_path, mode, obj, lat, lat_source, ver, cd0, head_csv=head_path)
        pose0 = self.head.wait_rest(0)
        tilt0 = pose0[1] if pose0 is not None else None
        o = optics_mod
        cam = [0.0, 0.0]     # head angle the image shows (deg, from the start of the follow), the running follow's
        cams = {"classic": [0.0, 0.0], "v3plain": [0.0, 0.0]}  # per follow
        last_ft = t_ctl = None
        last_ct = None       # head time cams["classic"] stands at (last frame time - the classic delay then in force)
        # the camera's delays read again while tracking (2026-12-03: step the delay during one long run; since
        # CAMERA-DELAY-PLAN.md the camera's own, ./smart-tracker camera set) and the other live settings (settings.json's
        # mtime), looked at no more often than DELAY_RELOAD_S; a changed delay applies at once
        DELAY_RELOAD_S = 1.0
        import os as _os

        def _mt() -> int | None:
            try:
                return _os.stat(SETTINGS_PATH).st_mtime_ns
            except OSError:
                return None
        dly = {"t": time.time(), "m": _mt(), "cd": cd0, "changes": [], "follow": [], "want": None}

        def delay_check() -> None:
            nonlocal lat, lat_source
            now = time.time()
            if now - dly["t"] < DELAY_RELOAD_S:
                return
            dly["t"] = now
            cdv = cam_delays()
            if cdv != dly["cd"]:
                dly["cd"] = cdv
                ov = cdv["followDelayS"] or 0.0
                new, src = (ov, "camera followDelayS") if ov > 0 else (lat_base, base_source)
                for v_ in by_camera:
                    if abs(new - dl[v_][0]) < 1e-9:
                        continue
                    dl[v_] = [new, src]
                    fols[v_].lat = new  # the follow's copy (cam / pending / ahead below read lat itself)
                    if v_ != ver:  # the other follow's delay: in force from a switch to it (its switch line says it)
                        continue
                    old = lat
                    lat, lat_source = new, src
                    print(f"[track] picture delay {new:.3f} s ({src}; was {old:.3f} s) at {now:.3f}", flush=True)
                    dly["changes"].append({"t": round(now, 3), "picture_delay_s": round(float(new), 4), "source": src})
                    self._rewrite_run(run_rec, dly["changes"], dly["follow"])
            m = _mt()
            if m == dly["m"]:
                return
            dly["m"] = m
            try:
                cur = load_settings(SETTINGS_PATH)
            except Exception as e:  # noqa: BLE001 - a half-written file: look again next change
                print(f"[track] settings.json not read: {e!r}", flush=True)
                return
            sm = min(1.0, float(cur.get("followSmooth", fol_3p.smooth)))  # v3plain's: said while it runs
            if abs(sm - fol_3p.smooth) > 1e-9:
                if ver == "v3plain":
                    print(f"[track] followSmooth {sm:.2f} (was {fol_3p.smooth:.2f}) at {now:.3f}", flush=True)
                fol_3p.smooth = sm
            dz = tuple(kept(k, cur[k], 0.0, DEAD_FRAC_MAX) for k in DEAD_KEYS)  # live: the next rescale takes it
            if dz != tuple(dead_frac):
                print(f"[track] followDeadZonePan {dz[0]:g}, followDeadZoneTilt {dz[1]:g} (was {dead_frac[0]:g}, "
                      f"{dead_frac[1]:g}) at {now:.3f}", flush=True)
                set_dead_frac(*dz)
            vz = tuple(kept(k, cur[k], 0.0, DEAD_FRAC_MAX) for k in VDEAD_KEYS)
            if vz != tuple(vdead_frac):
                print(f"[track] followSpeedDeadZonePan {vz[0]:g}, followSpeedDeadZoneTilt {vz[1]:g} (was "
                      f"{vdead_frac[0]:g}, {vdead_frac[1]:g}) at {now:.3f}", flush=True)
                set_vdead_frac(*vz)
            # followVersion: the switch itself waits for a frame with the target seen (switch_to, in the loop)
            dly["want"] = follow_of(cur.get("followVersion"))

        def switch_to(new_ver: str, scale) -> None:
            """followVersion changed: the other follow takes over from this frame (smart_tracker/followswitch.py), from the
            running one's estimate and the command being sent (cmd); one log line, a follow_changes entry, and a
            delay_changes entry when the picture delay in force changes with it."""
            nonlocal fol, ver, lat, lat_source
            now = time.time()
            src, dst = fol, fols[new_ver]
            shift = (cams[new_ver][0] - cam[0], cams[new_ver][1] - cam[1])
            hand_over(src, dst, shift, cmd, now, scale)
            old_ver, old_lat = ver, lat
            ver, fol = new_ver, dst
            lat, lat_source = dl[ver]
            cam[0], cam[1] = cams[ver]
            self.follow_ver = ver
            tune = v3_text() if ver == "v3plain" else f"picture delay {lat:.3f} s ({lat_source})"
            print(f"[track] follow switched to {ver} (was {old_ver}) at {now:.3f}: {tune}; command carried over "
                  f"{cmd[0]:+.2f} / {cmd[1]:+.2f} deg/s", flush=True)
            dly["follow"].append({"t": round(now, 3), "follow_version": ver, "picture_delay_s": round(float(lat), 4),
                                  "source": lat_source})
            if abs(lat - old_lat) > 1e-9:
                dly["changes"].append({"t": round(now, 3), "picture_delay_s": round(float(lat), 4),
                                       "source": lat_source})
            self._rewrite_run(run_rec, dly["changes"], dly["follow"])
        last_seen = time.time()
        last_px = (d["cx"], d["cy"])
        errs: list[tuple[float, float]] = []
        cmd = (0.0, 0.0)
        v = self.v
        held = False  # the coast ran out: holding still until the lock re-finds (or gives up)

        # a step (frame in -> drive sent) longer than STALL_S writes every thread's stack to logs/stalls.log
        # (smart_tracker/stallcatch.py; the 06:10:02 1.28 s stall, ANALYSIS-2.md 5b); free when steps are on time
        stall = StallCatcher("track")

        def end(msg: str) -> str:
            stall.done()
            self._zoom_hold(zo, "tracking stopped", self.optics.frame[1])  # the zoom stays where it is (also after "lost")
            if zo is not None:
                print(f"[track] zoom out: {zo.moves['out']} out", flush=True)
            self.zoomout = None
            self.sticky = self.sticky_rec = None
            self.yellow = self.follow_rec = self.follow_ver = None
            self.head.stop()
            trace.close()
            hlog.close()
            self.track_stats = self._stats(errs, t_start)
            return f"{msg} ({self.track_stats})"

        while True:
            stall.done()  # the step before is over (also after a `continue`)
            hlog.tick()  # the head link's events to disk + the "[head] link:" line, once a second
            if self._cancel.is_set() or (MAX_S and time.time() - t_start > MAX_S):
                return end(f'stopped tracking "{obj}"')
            v = self.wait_vision(v.seq)
            stall.arm()
            if v.frame is None:
                continue
            h, w = v.frame.shape[:2]
            ft = v.frame_t
            f = self.optics.f_at(ft, w, h)  # (fx, fy) px at this frame's zoom and shape; None = zoom fault
            if f is None:
                if not self._zoom_fault_said:
                    self._zoom_fault_said = True
                    self.say("follow paused: the zoom is not known (zoom fault), not converting with a guessed zoom")
                if cmd != (0.0, 0.0):
                    self.head.stop()
                    cmd = (0.0, 0.0)
                fol.halt()
                self._zoom_hold(zo, "zoom fault", h)
                last_ft = ft
                last_ct = ft - dl["classic"][0]
                last_seen = time.time()
                continue
            if self._zoom_fault_said:
                self._zoom_fault_said = False
                self.say("follow resumed: zoom known again")
            for a, (sz, vd, dz) in zip(fol.ax, scaled(ppd(f), (w, h))):
                a.rescale(sz, vd, dz)
            delay_check()
            # the head angle the picture shows, for each follow (the one not running too, so a switch starts from
            # this frame): classic from where its cam stands (a delay change moves it by the gap's travel)
            if last_ct is not None:
                dp, dq = self._travel(last_ct, ft - dl["classic"][0])
                cams["classic"][0] += dp
                cams["classic"][1] += dq
            # v3plain: from the commands sent, per axis (smart_tracker/follow3.py); a head without sent(): classic's
            cams["v3plain"][0], cams["v3plain"][1] = fol_3p.frame_angle(ft, time.time()) if v3_sent else cams["classic"]
            cam[0], cam[1] = cams[ver]
            last_ft = ft
            last_ct = ft - dl["classic"][0]
            if observe is not None:
                kind, d = observe(v)
                if kind == "stop":
                    return end(f'stopped tracking "{obj}"')
                if kind == "lost":
                    return end(f"lost the locked target after {time.time() - t_start:.1f}s")
                if kind == "coast":  # the lock decides "lost" (refindGiveUpS), not TRACK_LOST_S
                    lk = self.lock
                    left = lk.refind_left() if lk else None
                    self.state = f"re-finding ({left:.1f} s left)" if left is not None else "re-finding"
                else:
                    held = False
            else:  # identity: best of confidence and closeness to the last sighting
                good = [c for c in self._goal_dets(v) if c["conf"] >= MIN_CONF]
                d = max(good, key=lambda c: c["conf"] - 2.0 * math.hypot((c["cx"] - last_px[0]) / w,
                                                                         (c["cy"] - last_px[1]) / h), default=None)
            self.locked = d
            if dly["want"] not in (None, ver) and d is not None and not (observe is not None and kind == "coast"):
                switch_to(dly["want"], scaled(ppd(f), (w, h)))  # a frame with the target seen: not mid-coast
            z = None
            if d is not None:
                last_seen, last_px = time.time(), (d["cx"], d["cy"])
                ex, ey = d["cx"] / w - goal.tx, d["cy"] / h - goal.ty
                errs.append((ex, ey))
                x1, y1, x2, y2 = d["box"]  # the edges as angles (smart_tracker/follow.py: edge filter), pan right +, tilt up +
                phi = self.phi(cam[1], tilt0)
                gx, gy = o.to_deg(goal.tx * w, goal.ty * h, w, h, f[0], f[1], phi)
                bx, by = (x1 + x2) / 2, (y1 + y2) / 2
                z = ((cam[0] + o.to_deg(x1, by, w, h, f[0], f[1], phi)[0] - gx,
                      cam[0] + o.to_deg(x2, by, w, h, f[0], f[1], phi)[0] - gx),
                     (cam[1] + o.to_deg(bx, y2, w, h, f[0], f[1], phi)[1] - gy,
                      cam[1] + o.to_deg(bx, y1, w, h, f[0], f[1], phi)[1] - gy))
            hidden = observe is not None and kind == "coast"
            t_back = self._rewind_point(self.lock, ft) if hidden else None
            first = hidden and not fol.coasting
            step = "hold" if held and hidden else fol.track(ft, z, hidden, t_back)
            self.rewind_rec = (f"{t_back:.3f}", f"{fol.coast_t0:.3f}") if (
                first and step == "coast" and t_back is not None and fol.coast_t0 is not None) else ("", "")
            coast = step == "coast"
            if observe is not None:  # zoom-out / sticky zoom: after the follow's step, before a hold's `continue`
                self._zoom_step(zo, ft, fol, d["box"] if d is not None else None, w, h, step == "ok", hidden,
                                step == "hold")
            if hidden or coast:
                last_seen = time.time()  # the lock decides "lost" (refindGiveUpS), not TRACK_LOST_S
            if step == "hold":  # coast over: hold still, keep looking
                self.yellow = None
                self.follow_rec = (f"{ft:.3f}", "hold", *("",) * (len(FOLLOW_REC_COLS) - 2))
                self.recent.add("track", ft=round(ft, 3), kind="hold", cmd=[0.0, 0.0])
                if cmd != (0.0, 0.0):
                    self.head.stop()
                    cmd = (0.0, 0.0)
                fol.reset()
                held = hidden
                continue
            lk = self.lock
            def in_img(pan: float, tilt: float) -> tuple[float, float]:  # head-angle space -> this frame's px
                phi = self.phi(cam[1], tilt0)
                gx, gy = o.to_deg(goal.tx * w, goal.ty * h, w, h, f[0], f[1], phi)
                return o.to_px(pan - cam[0] + gx, tilt - cam[1] + gy, w, h, f[0], f[1], phi)
            if coast and lk is not None:  # the yellow box: the prediction, in this frame's image, the lock's last size
                self.yellow = (*in_img(float(fol.ax[0].x[0]), float(fol.ax[1].x[0])), *lk.size)
            else:
                self.yellow = None
            now = time.time()
            dt = 0.0 if t_ctl is None else min(0.2, now - t_ctl)
            t_ctl = now
            since = now - last_seen
            if since > TRACK_LOST_S:
                return end(f'lost "{obj}" after {now - t_start:.1f}s')
            if fol.ax[0].x is None or since > COAST_S:
                fol.halt()
                want, e = (0.0, 0.0), (0.0, 0.0)
            else:
                want, e = fol.control(cam, self._travel(ft - lat, now), now - ft + lat, dt, now)
            if ver == "v3plain" and want == (0.0, 0.0):
                # v3plain asks for an exact zero on a still subject; the safe zone's wrapper does not pass an exact zero
                # on, so the head would run on at its last (tiny) speed until its watchdog (review R2-M3): stop it.
                # Not classic (it never asks for an exact zero while tracking: its path is unchanged)
                if cmd != (0.0, 0.0):
                    self.head.stop()
            else:
                self.head.drive(*want)  # the head's closest speed
            cmd = want  # what the loop last asked for: a later hold / zoom fault stops the head at once (review M2)
            est = [round(float(a.x[0]), 2) if a.x is not None else None for a in fol.ax]
            rate = [round(float(a.x[1]), 2) if a.x is not None else None for a in fol.ax]
            self.follow_rec = (
                f"{ft:.3f}", "coast" if coast else "ok" if d is not None else "miss",
                *([f"{c:.1f}" for c in in_img(est[0], est[1])] if est[0] is not None else ["", ""]),
                *([f"{x:.1f}" for x in self.yellow[2:]] if self.yellow else ["", ""]),
                *[f"{x:.2f}" if x is not None else "" for x in rate], *[f"{x:.2f}" for x in want],
                *([f"{v:.2f}" for a in fol.ax for v in a.vis] if d is not None and not coast else [""] * 4),
                *[f"{float(a.x[2]):.2f}" if a.x is not None else "" for a in fol.ax])
            exy = [round(ex, 4), round(ey, 4)] if d is not None else None
            trace.write(",".join(map(str, [f"{ft:.3f}", *(exy or ["", ""]), step, *est, *rate,
                                           *[f"{x:.2f}" for x in (*e, *want)], ver])) + "\n")
            self.track_live = {
                "goal": {"obj": goal.obj, "tx": goal.tx, "ty": goal.ty}, "t": round(now - t_start, 2),
                "err": exy, "step": step, "est_deg": est, "rate_dps": rate,
                "e_pred_deg": [round(x, 2) for x in e], "want_dps": [round(x, 2) for x in want],
                "air_rate": [round(a, 2) for a in self.head.air_rate()],
                "cam_deg": [round(c, 2) for c in cam], "gated": fol.gated, "follow": ver,
                "vis": [[round(v, 2) for v in a.vis] for a in fol.ax]}
            self.recent.add("track", ft=round(ft, 3), kind="coast" if coast else "ok" if d is not None else "miss",
                            **{k: x for k, x in self.track_live.items() if k not in ("goal", "t")})
            if d is not None:
                self.state = f"{mode} err {ex*100:+.0f}%,{ey*100:+.0f}% v {rate[0]:+.1f},{rate[1]:+.1f} deg/s"
                if len(errs) % 30 == 0:
                    self.track_stats = self._stats(errs[-90:], t_start)
                    print(f"[track] {self.track_stats}", flush=True)

    def _record_run(self, trace_path: str, mode: str, obj: str, lat: float, lat_source: str,
                    follow_version: str | None = None, camera_delays: dict | None = None,
                    head_csv: str | None = None) -> dict | None:
        """What this tracking start runs with, for whoever analyses the run later: the picture delay used
        and its source, the calibration's own delay values, the camera's own delays (camera_delays: {key: s, None =
        not set}), every current setting (load_settings), the
        head and the camera. One "[run] {json}" line on stdout (Smart Tracker: the log file), the same
        JSON as logs/track-<stamp>.json next to the track CSV and as <rec>.json next to the recording
        that is running (logs/rec-<stamp>-lock-rt.csv/.mp4). Never stops the follow.
        -> {"info", "sides"} for _rewrite_run (a mid-run delay change), None when not recorded."""
        import json
        import os
        try:
            with self._rec_lock:
                rec = self._rec["name"] if self._rec else None
            lim = self.head.limits
            info = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mode": mode, "target": obj,
                "track_csv": trace_path, "head_csv": head_csv, "recording": rec + ".csv" if rec else None,
                "picture_delay_s": round(float(lat), 4), "picture_delay_source": lat_source,
                "follow_version": follow_version,
                "command_delay_s": self.command_delay_s,
                "head_default_delay_s": lim.picture_delay_s,
                "calibration_delay": self.cal_delays,
                "camera_delays": camera_delays,
                "follow": {"coastFullS": self.coast_full_s, "coastMaxS": self.coast_max_s,
                           "max_dps": list(lim.max_dps)},
                "head": {"name": getattr(self.head, "name", None), "label": getattr(self.head, "label", None)},
                "camera": self.camera_name,
                "settings": load_settings(SETTINGS_PATH),
            }
            print("[run] " + json.dumps(info, separators=(",", ":"), default=str), flush=True)
            sides = [os.path.splitext(trace_path)[0]] + ([rec] if rec else [])
            for side in sides:
                with open(side + ".json", "w") as f:
                    json.dump(info, f, indent=2, default=str)
                    f.write("\n")
            return {"info": info, "sides": sides}
        except Exception as e:  # noqa: BLE001 - the record is evidence; the follow goes on without it
            print(f"[run] not recorded: {e!r}", flush=True)
            return None

    @staticmethod
    def _rewrite_run(run_rec: dict | None, changes: list, follow_changes: list | None = None) -> None:
        """The run's sidecar JSONs (_record_run) written again with delay_changes: every mid-run picture
        delay change, [{t (wall clock), picture_delay_s, source}], and follow_changes: every mid-run switch of
        the follow, [{t, follow_version, picture_delay_s, source}] (a switch that changes the delay in force is
        in both), so one long recording can be cut into steps. The first record's fields stay as they were.
        Never stops the follow."""
        import json
        if run_rec is None:
            return
        try:
            info = {**run_rec["info"], "delay_changes": list(changes)}
            if follow_changes:
                info["follow_changes"] = list(follow_changes)
            for side in run_rec["sides"]:
                with open(side + ".json", "w") as f:
                    json.dump(info, f, indent=2, default=str)
                    f.write("\n")
        except Exception as e:  # noqa: BLE001
            print(f"[run] delay change not recorded: {e!r}", flush=True)

    @classmethod
    def _rewind_point(cls, lk, ft: float) -> float:
        """Where the follow rewinds to on "hidden": the frame time of the lock's last keyframe that
        confirmed the subject (out-of-sequence measurement: reprocess from the stored state there,
        Bar-Shalom 2002); the older estimate for a lock that does not keep it. Just before that frame:
        the follow's step on it took the carried box, which the keyframe did not confirm (its own box
        is not handed to the follow), so the state restored is the one before that frame."""
        t = getattr(lk, "t_confirmed", None)
        return t - 1e-3 if t is not None and t <= ft else ft - cls._unverified_s(lk, ft)

    @staticmethod
    def _unverified_s(lk, ft: float) -> float:
        """How much of the lock's track before "hidden" nobody confirmed. The
        DAM lock confirms only on keyframes (every 1/DAM_HZ, lat_ms late);
        the ViT carries in between can stall on the occluder's edge (box run
        2026-11-22)."""
        if lk is None:
            return 0.0
        return 1.0 / lock_dam_live.DAM_HZ + getattr(lk, "lat_ms", 0.0) / 1000.0

    @staticmethod
    def _stats(errs: list, t_start: float) -> dict:  # noqa: D102
        if not errs:
            return {}
        a = np.abs(np.array(errs)) * 100
        r = np.hypot(a[:, 0], a[:, 1])
        return {"secs": round(time.time() - t_start, 1), "n": len(errs),
                "err_med_pct": round(float(np.median(r)), 1), "err_p90_pct": round(float(np.percentile(r, 90)), 1),
                "x_med": round(float(np.median(a[:, 0])), 1), "y_med": round(float(np.median(a[:, 1])), 1)}
