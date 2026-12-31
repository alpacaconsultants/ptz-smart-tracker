"""YOLO-World open-vocabulary detector (ultralytics)."""

from __future__ import annotations

import os
import threading
import time

import numpy as np


def tidy() -> bool:
    """Memory tidy-ups that change no result (on unless SMART_TRACKER_TIDY=0, for comparisons): CLIP's picture half
    (never used: only its text half makes the words' features) is dropped after a word change, the MPS cache is emptied
    after loads and word changes, and MobileSAM loads at its first use instead of at start (smart_tracker/engine.py)."""
    return os.environ.get("SMART_TRACKER_TIDY", "1").strip() != "0"


def drop_clip_picture_half(clip) -> None:
    """CLIP's picture half (`visual`) out of an OpenAI CLIP model, leaving a stub: CLIP reads its dtype from
    visual.conv1.weight (clip/model.py), and nothing else of it is used for the words."""
    import torch
    v = getattr(clip, "visual", None)
    if v is None or getattr(v, "_stub", False):
        return
    stub = torch.nn.Module()
    stub.conv1 = torch.nn.Conv2d(1, 1, 1).to(dtype=v.conv1.weight.dtype, device=v.conv1.weight.device)
    stub._stub = True
    clip.visual = stub


def _tidy_after_words(model) -> None:
    import gc
    inner = getattr(model, "model", None)
    cm = getattr(inner, "clip_model", None)
    if cm is not None and getattr(cm, "model", None) is not None:
        drop_clip_picture_half(cm.model)
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - a tidy-up only
        pass


class Detector:
    """One YOLO-World model with one list of words (its vocabulary) at a time.

    Smart Tracker has exactly one (smart_tracker/engine.py Engine.load_tracker): it normally holds the idle list
    (COCO-80, the candidate boxes) and a command borrows it for its own words (ONE-MODEL-PLAN.md):
    `ticket()` / `borrow()` / `give_back()`. `detect(frame, expect=...)` returns None when the model
    holds another list than the caller's, checked under the same lock as the swap, so no caller ever
    uses a result made with somebody else's words."""

    def __init__(self, weights: str = "yolov8s-worldv2.pt", device: str | None = None, conf: float = 0.05,
                 classes: list[str] | None = None, model=None):
        """classes: the idle list it holds (and warms up with); model: a stand-in for YOLO-World (tests)."""
        t = time.time()
        print(f"[detector] YOLO-World loading ({weights if model is None else 'a stand-in model'})", flush=True)
        if model is None:
            import torch
            from ultralytics import YOLOWorld
            from .dam_paths import intel, limit_cpu_threads, torch_device
            self.device = device or torch_device(torch)
            limit_cpu_threads(torch, self.device)
            if self.device == "mps" and intel():
                __import__("smart_tracker.mps_fixes", fromlist=["apply"]).apply()
            model = YOLOWorld(weights)
        else:
            self.device = device or "cpu"
        self.model = model
        self.conf = conf
        self.classes: list[str] = []
        self._lock = threading.Lock()
        self.last_ms = 0.0
        # the list it goes back to when a command gives it back (None: no idle list, give_back does nothing)
        self.idle: list[str] | None = list(classes) if classes else None
        self._turn = threading.Lock()   # one swap of the list at a time (borrow / give_back)
        self._ticket = 0                # the newest command's ticket: older give_backs do nothing
        self._tlock = threading.Lock()
        # warm up: the first set_classes loads CLIP (~2.5 s) and the first predict the MPS kernels - pay
        # them now, not on the first command / the first candidate boxes
        self.set_classes(list(classes) if classes else ["object"])
        self.detect(np.zeros((360, 640, 3), np.uint8))
        if not classes:
            self.set_classes([])
        print(f"[detector] YOLO-World ready ({len(self.classes)} words, {time.time() - t:.1f} s)", flush=True)

    def set_classes(self, classes: list[str]) -> None:
        with self._lock:
            if classes and list(classes) != self.classes:
                # the new list is what callers see at once (an unlocked look, e.g. the vision loop asking
                # whether to call detect at all); detect itself waits for this lock, so it never runs
                # with the list half swapped
                self.classes = list(classes)
                try:
                    # set_classes runs the CLIP text encoder on CPU; after a predict
                    # moved the model to MPS that fails ("Placeholder storage has not
                    # been allocated on MPS device"), so park it on CPU first.
                    self.model.to("cpu")
                    self.model.set_classes(classes)
                    if tidy():
                        _tidy_after_words(self.model)
                    if self.device != "cpu":
                        self.model.to(self.device)
                except Exception:
                    self.classes = []  # not known what the model holds now: no caller's list matches
                    raise
            elif not classes:
                self.classes = []

    # -- a command borrows the list (ONE-MODEL-PLAN.md decision 1) -------------------------------------
    def ticket(self) -> int:
        """A new command: -> its ticket. From now on a give_back with an older ticket does nothing."""
        with self._tlock:
            self._ticket += 1
            return self._ticket

    def borrow(self, ticket: int, classes: list[str]) -> bool:
        """The command's own words in place of the idle list (the normal set_classes, ~0.3-0.6 s), unless
        a newer command has a ticket already. -> True when its words are in force."""
        with self._turn:
            if ticket != self._ticket:
                return False
            self.set_classes(list(classes))
            return True

    def give_back(self, ticket: int) -> bool:
        """The idle list again after the command with this ticket ended, unless a newer command has one.
        -> True when the idle list is in force afterwards."""
        with self._turn:
            if ticket != self._ticket or self.idle is None:
                return False
            self.set_classes(self.idle)
            return True

    @property
    def last_ticket(self) -> int:
        """The newest command's ticket (set_idle's `ticket`)."""
        return self._ticket

    def set_idle(self, classes: list[str], ticket: int) -> bool:
        """Another idle list (settings.json lockLookFor). In force at once (the normal set_classes, ~0.3-0.6 s) when
        the old idle list is and no command has taken a ticket after `ticket`; else a command holds the detector and
        its give_back brings the new list. -> True when the new list is in force."""
        with self._turn:
            old, self.idle = self.idle, list(classes)
            if ticket != self._ticket or self.classes != old:
                return self.classes == self.idle
            self.set_classes(self.idle)
            return True

    def detect(self, frame: np.ndarray, expect: list[str] | None = None) -> list[dict] | None:
        """-> [{label, conf, box:(x1,y1,x2,y2), cx, cy}] sorted by conf desc. `expect`: the list the
        caller's result must be made with; None (the result is dropped) when the model holds another."""
        with self._lock:
            if expect is not None and list(expect) != self.classes:
                return None
            if not self.classes:
                return []
            t = time.time()
            r = self.model.predict(frame, conf=self.conf, imgsz=640, device=self.device, verbose=False)[0]
            self.last_ms = (time.time() - t) * 1000
            out = []
            for xyxy, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                x1, y1, x2, y2 = xyxy
                out.append({"label": self.classes[int(k)], "conf": round(c, 3),
                            "box": (x1, y1, x2, y2), "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2})
            return sorted(out, key=lambda d: -d["conf"])


class RedBlobDetector:
    """TEST-ONLY detector for the track-target page (red disc, white ring, on
    near-black). YOLO-World is weak on "red dot" on a screen, so for that rig
    we threshold red in HSV and take the largest blob. Never used for real
    objects: Spike routes only "red dot/circle/disc/target" prompts here.
    Scored by the white ring and the dark surround so red clutter in a lit
    room is rejected."""

    label = "red dot [HSV test detector]"

    def __init__(self):
        self.last_ms = 0.0

    def detect(self, frame: np.ndarray) -> list[dict]:
        import cv2

        t = time.time()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (0, 110, 90), (10, 255, 255)) | cv2.inRange(hsv, (170, 110, 90), (180, 255, 255))
        # the phone's auto-exposure often clips the disc to a pink/white core
        # with only a red fringe: accept bright, weakly saturated reddish pixels too
        m |= cv2.inRange(hsv, (0, 35, 200), (7, 255, 255)) | cv2.inRange(hsv, (168, 35, 200), (180, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, cents = cv2.connectedComponentsWithStats(m)
        out = []
        v = hsv[:, :, 2].astype(np.float32)
        H, W = m.shape
        yy, xx = np.mgrid[0:H, 0:W]
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 12 or not (0.5 < w / max(h, 1) < 2.0):
                continue
            cx, cy = cents[i]
            r = max(w, h) / 2
            # look in a window around the blob: the page's target is a red disc
            # with a WHITE ring on a near-BLACK screen; room clutter is not
            x0, x1 = int(max(0, cx - 3 * r)), int(min(W, cx + 3 * r + 1))
            y0, y1 = int(max(0, cy - 3 * r)), int(min(H, cy + 3 * r + 1))
            dd = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy)
            vv = v[y0:y1, x0:x1]
            ring = vv[(dd > r * 0.95) & (dd < r * 1.45)]
            outer = vv[(dd > r * 1.8) & (dd < r * 3.0)]
            if ring.size < 4 or outer.size < 8:
                continue
            ring_v, outer_v = float(np.median(ring)), float(np.median(outer))
            if outer_v > 75:
                continue  # not on the black screen (e.g. its reflection on the palm rest)
            circ = area / (np.pi * r * r)
            # mean saturation of the blob: the disc is a saturated red, the orange
            # corner markers / skin / wood are not
            sat = float(np.median(hsv[y:y + h, x:x + w, 1][m[y:y + h, x:x + w] > 0]))
            score = (min(1.0, max(0.0, (ring_v - outer_v) / 120)) * 0.45
                     + min(1.0, max(0.0, (110 - outer_v) / 80)) * 0.25 + min(1.0, circ) * 0.1
                     + min(1.0, sat / 200) * 0.2)
            out.append({"label": self.label, "conf": round(score, 3), "box": (x, y, x + w, y + h),
                        "cx": float(cx), "cy": float(cy), "area": int(area),
                        "ring_v": int(ring_v), "outer_v": int(outer_v)})
        # exposure-clipped disc: a near-white core with a red fringe around it
        hue, satc = hsv[:, :, 0], hsv[:, :, 1]
        redpx = (((hue <= 12) | (hue >= 140)) & (satc > 40))  # >=140: magenta glow when the page draws a blue cue ring
        core = cv2.inRange(hsv, (0, 0, 235), (180, 90, 255))
        n2, _, st2, ce2 = cv2.connectedComponentsWithStats(core)
        for i in range(1, n2):
            x, y, w, h, area = st2[i]
            if area < 20 or not (0.6 < w / max(h, 1) < 1.6) or area / float(w * h) < 0.55:
                continue
            cx, cy = ce2[i]
            r = max(w, h) / 2
            if any(abs(d["cx"] - cx) < r and abs(d["cy"] - cy) < r for d in out):
                continue
            x0, x1 = int(max(0, cx - 3 * r)), int(min(W, cx + 3 * r + 1))
            y0, y1 = int(max(0, cy - 3 * r)), int(min(H, cy + 3 * r + 1))
            dd = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy)
            fringe = (dd > r * 1.1) & (dd < r * 2.5)  # the red glow around a clipped disc
            outer = (dd > r * 2.6) & (dd < r * 3.0)
            if fringe.sum() < 6 or outer.sum() < 8:
                continue
            red_frac = float(redpx[y0:y1, x0:x1][fringe].mean())
            outer_v = float(np.median(v[y0:y1, x0:x1][outer]))
            if red_frac < 0.25:
                continue
            # capped below the saturated-disc path: a clipped core is a fallback only,
            # otherwise a static pink UI strip (browser bar) outranks the real disc
            score = 0.36 + 0.06 * min(1.0, red_frac / 0.8) + 0.03 * min(1.0, max(0.0, (160 - outer_v) / 120))
            out.append({"label": self.label + " (clipped)", "conf": round(score, 3),
                        "box": (x, y, x + w, y + h), "cx": float(cx), "cy": float(cy), "area": int(area),
                        "ring_v": 255, "outer_v": int(outer_v)})
        out = [d for d in out if d["conf"] >= 0.35]
        out.sort(key=lambda d: -d["conf"])
        self.last_ms = (time.time() - t) * 1000
        return out[:5]
