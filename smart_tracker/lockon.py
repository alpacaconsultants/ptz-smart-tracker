"""Lock-on, the pick: point (click / pad crosshair) -> a box to lock on (LOCK-ON-PLAN.md). The lock
itself is smart_tracker/lock_dam_live.py (DAM4SAM-T); this module also holds the helpers it shares
(TrackerVit factory, LockEvent, box helpers) and the synthetic frames its self-test draws.

Picker  point -> a box, by the plan's pick rule:
        (1) the smallest automatic candidate box (YOLO-World's broad hidden
        COCO-80 vocabulary, or the tracks of lockLookFor's words) that contains the point (with the crosshair's catch
        area, LOCK-ASSIST-PLAN.md: else the one overlapping it whose centre is
        nearest the point); else (2) a class-agnostic
        MobileSAM outline at the point: SAM's single-mask answer or else the
        best of its 3 multimask answers, each gated by SAM's own predicted IoU
        + stability score, and refused when background-shaped (> PICK_MAX_FRAC
        of the frame, touching 2+ borders, a thin edge / line) or tiny; else
        refuse ("nothing to lock on here"). `python -m spike.lockbench pick`.
"""

from __future__ import annotations

import itertools
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import faces
from .dam_paths import intel

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
          "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
          "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
          "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
          "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
          "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIT_ONNX = os.path.join(HERE, "models", "vittrack_2023sep.onnx")  # opencv_zoo, Apache-2.0
SAM_WEIGHTS = os.environ.get("SPIKE_SAM", os.path.join(HERE, "mobile_sam.pt"))  # MobileSAM, Apache-2.0

# -- pick rule --------------------------------------------------------------
PICK_MAX_FRAC = 0.15     # SAM outline larger than this fraction of the frame = background
CAND_MAX_FRAC = 0.30     # COCO-80 box larger than this (or > PICK_MAX_FRAC and on 2 borders) = background; not for
#                          lockLookFor's words: those boxes were asked for, whatever their size (candidates())
PICK_MIN_PX = 6          # ... or narrower than this = noise
PICK_MIN_FILL = 0.15     # an outline filling less of its own box than this is an edge / cable / line
SAM_MIN_IOU = 0.7        # SAM predicted-IoU floor for a click outline (loose: drops only unsure outputs)
SAM_MIN_STAB = 0.8       # SAM stability-score floor (IoU of the mask at logit +-SAM_STAB_OFFSET)
SAM_STAB_OFFSET = 1.0    # as SAM's automatic mask generator
BORDER_PX = 3            # an outline within this of an edge "touches" it
CATCH_GRID = (-2 / 3, 0.0, 2 / 3)  # the catch area's outline points: a 3 x 3 grid at these fractions of its half-sizes


def _clip_box(b, w, h):
    x1, y1, x2, y2 = b
    return (max(0.0, min(w - 1.0, x1)), max(0.0, min(h - 1.0, y1)),
            max(1.0, min(float(w), x2)), max(1.0, min(float(h), y2)))


def _centre(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def look_for_words(text: str) -> list[str]:
    """settings.json lockLookFor ("person, wakeboarder") -> its words, in order, once each; [] = not set."""
    return list(dict.fromkeys(w.strip() for w in text.split(",") if w.strip()))


def candidates(dets: list[dict], w: int, h: int, min_conf: float = 0.0) -> list[dict]:
    """Automatic candidates worth offering: scoring min_conf or more (settings.json lockMinConf, for detections; tracks
    and a pick's candidates have passed it) and, from the COCO-80 list, not background-sized (a dining table / bed /
    couch box filling half the frame is a surface, not a thing to follow). A track of one of lockLookFor's words (Tracks:
    it has an "id") counts at any size: somebody close to the camera fills the picture."""
    out = []
    for d in dets:
        if d["conf"] < min_conf:
            continue
        if "id" in d:
            out.append(d)
            continue
        x1, y1, x2, y2 = d["box"]
        frac = (x2 - x1) * (y2 - y1) / float(w * h)
        borders = sum((x1 <= BORDER_PX, y1 <= BORDER_PX, x2 >= w - BORDER_PX, y2 >= h - BORDER_PX))
        if frac > CAND_MAX_FRAC or (borders >= 2 and frac > PICK_MAX_FRAC):
            continue
        out.append(d)
    return out


TRACKER_YAML = os.path.join(HERE, "smart_tracker", "cand_tracker.yaml")  # the tracker and its settings (LOOK-FOR-2.md)
HOLD_K = 0.5         # a confirmed track is kept by boxes scoring this fraction of the limit (Tracks)
SELECT_MARGIN = 0.1  # the selection moves to another track only when it is this fraction of the picture width nearer

NESTED = 0.8         # a box lies in another: this much of its area is in it, and it is at most this much of its size
NESTED_SAME = 0.5    # ... at most this, when both are of one word: larger is mostly the same thing found twice
# The selected inner box keeps the selection this fraction of the picture width (6 px of 640) outside its edge: measured
# on still subjects, 99 of 100 edge positions are within 3 to 4 px of where the edge rests.
INNER_MARGIN = 0.01


def nested(a: dict, b: dict) -> bool:
    """Track a lies in track b: mostly inside it (a face box may stick out of its person's) and clearly smaller."""
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = a["box"], b["box"]
    area = (ax2 - ax1) * (ay2 - ay1)
    both = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    most = NESTED_SAME if a["label"] == b["label"] else NESTED
    return both >= NESTED * area and area <= most * (bx2 - bx1) * (by2 - by1)


class Tracks:
    """lockLookFor's candidates with an identity each (LOOK-FOR-2.md): the multi-object tracker that ships with
    Ultralytics (TRACKER_YAML), fed with the detector's boxes of every picture; only the tracks it reports as
    confirmed come back, of any size. A track starts from a box scoring
    settings.json lockMinConf or more and is confirmed by a second one overlapping it in the next picture; from then
    on boxes down to HOLD_K of the limit keep it, so a score wavering around the limit does not make it blink.
    Faces (smart_tracker/faces.py) have a tracker of their own beside it, with YuNet's own limit: the tracker compares
    boxes whatever their word, so in one tracker a face and the person round it could swap identities. The identities
    are one series: no number is given twice.
    select(): the track the aim point means: the inner one of nested boxes it is in, else the nearest outer one."""

    def __init__(self, yaml: str = TRACKER_YAML):
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        cfg = YAML.load(yaml)
        self.cfg, self.face_cfg = IterableSimpleNamespace(**cfg), IterableSimpleNamespace(**cfg)
        self._make = TRACKER_MAP[self.cfg.tracker_type]
        self.reset()

    def reset(self) -> None:
        """New identities from here on: the word list or the picture size changed, or searching resumes."""
        # (both made here: making one starts Ultralytics' count of identities, which they share, again)
        self.tracker, self.face_tracker = self._make(args=self.cfg), self._make(args=self.face_cfg)
        self.selected = self.outer = None  # select(): the track chosen; the one chosen of those that lie in no other

    def update(self, dets: list[dict], frame: np.ndarray, words: list[str], min_conf: float) -> list[dict]:
        """One picture's detections (Detector.detect, Faces.detect) -> the confirmed tracks [{box, conf, label, id}].
        min_conf: settings.json lockMinConf; another value than last time applies from this picture on, identities kept."""
        face, others = faces.split_words(words)
        out = []
        if others:
            out += self._step(self.tracker, self.cfg, [d for d in dets if d["label"] != face], frame, words, min_conf)
        if face is not None:
            out += self._step(self.face_tracker, self.face_cfg, [d for d in dets if d["label"] == face], frame, words,
                              faces.FACE_MIN_SCORE)
        return out

    @staticmethod
    def _step(tracker, cfg, dets: list[dict], frame: np.ndarray, words: list[str], limit: float) -> list[dict]:
        from ultralytics.engine.results import Boxes
        cfg.track_high_thresh = cfg.new_track_thresh = limit  # (the tracker reads cfg at every update)
        cfg.track_low_thresh = limit * HOLD_K
        rows = [[*d["box"], d["conf"], words.index(d["label"]) if d["label"] in words else 0] for d in dets]
        out = tracker.update(Boxes(np.asarray(rows, np.float32).reshape(-1, 6), frame.shape[:2]), frame)
        return [{"box": tuple(float(v) for v in r[:4]), "id": int(r[4]), "conf": float(r[5]),
                 "label": words[int(r[6])]} for r in out]

    def select(self, tracks: list[dict], x: float, y: float, w: int) -> dict | None:
        """The track the aim point (x, y) means. In a box that lies in another one (nested()): that inner box, at once;
        with several levels (glasses in a face in a person) the innermost. It is let go only INNER_MARGIN outside its
        edge. Everywhere else: of the boxes that lie in no other, the one whose centre is nearest, sticky: the one
        chosen stays while it is there unless another is nearer by more than SELECT_MARGIN of the picture width. So
        an inner box is only ever selected by pointing at it."""
        def dist(t):
            cx, cy = _centre(t["box"])
            return ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5

        def nearest(ts, stay):
            best = min(ts, key=dist, default=None)
            cur = next((t for t in ts if t["id"] == stay), None)
            return cur if cur is not None and dist(best) > dist(cur) - SELECT_MARGIN * w else best

        def pointed(t):
            m = INNER_MARGIN * w if t["id"] == self.selected else 0.0
            x1, y1, x2, y2 = t["box"]
            return x1 - m <= x <= x2 + m and y1 - m <= y <= y2 + m

        around = {t["id"]: {o["id"] for o in tracks if o is not t and nested(t, o)} for t in tracks}
        outer = [t for t in tracks if not around[t["id"]]]
        inner = [t for t in tracks if around[t["id"]] and pointed(t)]
        inner = [t for t in inner if not any(t["id"] in around[i["id"]] for i in inner)]  # the innermost
        if inner:
            best = nearest(inner, self.selected)
            its = nearest([o for o in outer if o["id"] in around[best["id"]]], self.outer)
            self.outer = its["id"] if its is not None else self.outer  # leaving the inner box: its own outer one first
        else:
            best = nearest(outer, self.outer)
            self.outer = best["id"] if best is not None else None
        self.selected = best["id"] if best is not None else None
        return best


# ============================================================================
# pick rule
# ============================================================================
class Picker:
    """point -> box. `pick()` is thread-safe; MobileSAM loads on first use."""

    def __init__(self, sam_weights: str = SAM_WEIGHTS, device: str | None = None):
        self.sam_weights, self.device = sam_weights, device
        self._sam = None
        self._lock = threading.Lock()
        self.last_ms = 0.0

    def _model(self):
        if self._sam is None:
            import torch
            from ultralytics import SAM
            from .dam_paths import intel, limit_cpu_threads, torch_device
            self.device = self.device or torch_device(torch)
            limit_cpu_threads(torch, self.device)
            if self.device == "mps" and intel():
                __import__("smart_tracker.mps_fixes", fromlist=["apply"]).apply()
            self._sam = SAM(self.sam_weights)
        return self._sam

    def warm(self) -> None:
        with self._lock:
            self._model().predict(np.zeros((360, 640, 3), np.uint8), points=[[320, 180]], labels=[1],
                                  device=self.device, verbose=False)

    def _masks(self, frame: np.ndarray, pts: list[tuple[float, float]]):
        """Per point, in order (each its own one-point prompt; the picture encoded once and the prompt
        decoder run once for all of them; a point's masks scaled up and measured only when asked for):
        all four MobileSAM outputs for one positive point: the single-mask
        token (SAM's answer when the prompt is unambiguous) then the 3 multimask tokens (part / object /
        whole, SAM's answer to an ambiguous single point). Each with SAM's own quality signals:
        `iou` = the predicted-IoU head, `stab` = the automatic mask generator's stability score (IoU of
        the mask thresholded at logit +1 vs -1)."""
        import torch
        from ultralytics.utils import ops
        h, w = frame.shape[:2]
        sam = self._model()
        if sam.predictor is None:
            sam.predict(frame, points=[[float(pts[0][0]), float(pts[0][1])]], labels=[1], device=self.device,
                        verbose=False)
        pr = sam.predictor
        n = len(pts)
        with torch.no_grad():
            pr.set_image(frame)
            try:  # one decoder call per mode for all the points (a batch of one-point prompts)
                prompts = pr._prepare_prompts((pr.args.imgsz, pr.args.imgsz), (h, w), None,
                                              [[float(x), float(y)] for x, y in pts], [1] * n, None)
                outs = [pr._inference_features(pr.features, *prompts, multimask_output=mm) for mm in (False, True)]
            finally:
                pr.reset_image()
            # per point: its single-mask answer, then its 3 multimask answers (k 0..3, as for one point)
            order = [j for i in range(n) for j in (i, n + 3 * i, n + 3 * i + 1, n + 3 * i + 2)]
            logits = torch.cat([o[0] for o in outs])[order]
            scores = torch.cat([o[1] for o in outs])[order].float().cpu().numpy()
        for i, (x, y) in enumerate(pts):
            lg = ops.scale_masks(logits[4 * i:4 * i + 4][None].float(), (h, w), padding=False)[0].cpu().numpy()
            yield self._mask_rows(lg, scores[4 * i:4 * i + 4], x, y, w, h)

    @staticmethod
    def _mask_rows(logits: np.ndarray, scores: np.ndarray, x: float, y: float, w: int, h: int) -> list[dict]:
        xi, yi = int(min(w - 1, max(0, x))), int(min(h - 1, max(0, y)))
        out = []
        for k in range(logits.shape[0]):
            m = logits[k] > 0.0
            ys, xs = np.nonzero(m)
            if not len(xs):
                continue
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            area = float(len(xs))
            out.append({"k": k, "box": box, "iou": float(scores[k]),
                        "stab": float((logits[k] > SAM_STAB_OFFSET).sum()) / max(1.0, float((logits[k] > -SAM_STAB_OFFSET).sum())),
                        "frac": area / (w * h), "box_frac": (box[2] - box[0]) * (box[3] - box[1]) / (w * h),
                        "fill": area / max(1.0, (box[2] - box[0]) * (box[3] - box[1])),
                        "borders": int(sum((box[0] <= BORDER_PX, box[1] <= BORDER_PX,
                                            box[2] >= w - BORDER_PX, box[3] >= h - BORDER_PX))),
                        "has_pt": bool(m[yi, xi])})
        return out

    @staticmethod
    def _reject(o: dict) -> str | None:
        """Why this outline is not a subject to lock on (None = it is one). The confidence gate
        applies to the multimask outputs only: the single-mask token's IoU / stability heads are not
        calibrated for a one-point prompt (they score 0.3-1.0 on good outlines)."""
        if not o["has_pt"]:
            return "the outline misses the point"
        if o["k"] > 0 and (o["iou"] < SAM_MIN_IOU or o["stab"] < SAM_MIN_STAB):
            return f"unsure outline (predicted IoU {o['iou']:.2f}, stability {o['stab']:.2f})"
        if o["frac"] > PICK_MAX_FRAC or o["box_frac"] > CAND_MAX_FRAC:
            return f"that looks like background: {max(o['frac'], o['box_frac']) * 100:.0f}% of the frame"
        if o["borders"] >= 2:
            return f"that looks like background: touches {o['borders']} borders"
        if o["fill"] < PICK_MIN_FILL:
            return f"that looks like an edge or a line, not a thing ({o['fill'] * 100:.0f}% of its box)"
        return None

    def outline(self, frame: np.ndarray, x: float, y: float) -> dict:
        """MobileSAM point prompt -> {box, frac, borders, has_pt, why, ms} (outlines(), one point)."""
        return next(self.outlines(frame, [(x, y)]))

    def outlines(self, frame: np.ndarray, pts: list[tuple[float, float]]):
        """outline() for each point, in order, each worked out only when asked for; the picture encoded once.

        Mask choice, the standard way for a single SAM point: keep only outlines that contain the
        point and are not background-shaped (frame-sized, on 2+ borders, or a thin edge / line that
        fills < PICK_MIN_FILL of its box); take SAM's single-mask answer if it qualifies, else the
        multimask answer with the highest predicted IoU among the confident ones (predicted IoU >=
        SAM_MIN_IOU, stability >= SAM_MIN_STAB), else nothing (`why` says why the single-mask answer
        was refused)."""
        t = time.time()
        with self._lock:
            per = self._masks(frame, pts)
            first = next(per)  # the encoding and the decoder run here, under the lock
        ms = (time.time() - t) * 1000
        for ms_ in itertools.chain([first], per):
            if not ms_:
                yield {"box": None, "frac": 0.0, "borders": 0, "has_pt": False, "why": None, "ms": ms}
                continue
            ok = [o for o in ms_ if self._reject(o) is None]
            if ok:
                o = ok[0] if ok[0]["k"] == 0 else max(ok, key=lambda o: o["iou"])
                why = None
            else:
                o = next((o for o in ms_ if o["k"] == 0), ms_[0])
                why = self._reject(o)
            yield {"box": o["box"], "frac": o["frac"], "borders": o["borders"], "has_pt": o["has_pt"],
                   "iou": o["iou"], "stab": o["stab"], "fill": o["fill"], "k": o["k"], "why": why, "ms": ms}

    def pick(self, frame: np.ndarray, x: float, y: float, cands: list[dict], use_sam: bool = True,
             zone: tuple[float, float] | None = None) -> dict:
        """The plan's pick rule. -> {ok, box, source: det|sam, label, msg, ms}.

        zone: the crosshair's catch area (LOCK-ASSIST-PLAN.md), (half-width, half-height) px around the point. First
        the rule at the point as without a zone (the smallest candidate box containing it, else a valid outline at
        it); else the nearest (centre to the point) of the candidate boxes overlapping the zone and the valid
        outlines from a 3 x 3 grid of points across it (CATCH_GRID; one picture encoding for all) whose box overlaps
        it; none: the answer at the point, as without a zone."""
        t = time.time()
        h, w = frame.shape[:2]
        cs = candidates(cands, w, h)
        hits = [c for c in cs if c["box"][0] <= x <= c["box"][2] and c["box"][1] <= y <= c["box"][3]]
        near: list[tuple[tuple, dict | None]] = []  # (box, candidate or None = an outline) in the catch area
        if zone is not None:
            zx, zy = zone
            inside = lambda b: b[0] <= x + zx and b[2] >= x - zx and b[1] <= y + zy and b[3] >= y - zy  # noqa: E731
            near = [(tuple(c["box"]), c) for c in cs if inside(c["box"])]

        def det(c):
            self.last_ms = (time.time() - t) * 1000
            return {"ok": True, "box": tuple(c["box"]), "source": "det", "label": c["label"],
                    "msg": f"box ({c['label']} {c['conf']:.2f})", "ms": self.last_ms}
        if hits:
            return det(min(hits, key=lambda c: (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1])))
        if not use_sam:
            if near:
                return det(min(near, key=lambda n: (_centre(n[0])[0] - x) ** 2 + (_centre(n[0])[1] - y) ** 2)[1])
            return {"ok": False, "box": None, "source": None, "label": None, "msg": "no box here", "ms": 0.0}
        if zone is None:
            o = self.outline(frame, x, y)
        else:
            os_ = self.outlines(frame, [(x, y)] + [(x + gx * zx, y + gy * zy) for gy in CATCH_GRID for gx in CATCH_GRID
                                                   if (gx, gy) != (0.0, 0.0)])
            o = next(os_)
            good = lambda q: q["box"] is not None and not q["why"] and min(q["box"][2] - q["box"][0],  # noqa: E731
                                                                           q["box"][3] - q["box"][1]) >= PICK_MIN_PX
            if not good(o):
                ring = list(os_)
                near += [(q["box"], None) for q in ring if good(q) and inside(q["box"])]
                if near:
                    b, c = min(near, key=lambda n: (_centre(n[0])[0] - x) ** 2 + (_centre(n[0])[1] - y) ** 2)
                    if c is not None:
                        return det(c)
                    o = next(q for q in ring if q["box"] == b)
        self.last_ms = (time.time() - t) * 1000
        base = {"source": "sam", "label": None, "ms": self.last_ms, "frac": round(o["frac"], 3),
                "borders": o["borders"]}
        b = o["box"]
        if b is None:
            return {**base, "ok": False, "box": None, "msg": "nothing to lock on here"}
        if o["why"]:
            return {**base, "ok": False, "box": b, "msg": f"nothing to lock on here ({o['why']})"}
        if min(b[2] - b[0], b[3] - b[1]) < PICK_MIN_PX:
            return {**base, "ok": False, "box": b, "msg": "nothing to lock on here (too small: zoom in)"}
        return {**base, "ok": True, "box": b, "msg": f"outline ({o['frac'] * 100:.1f}% of the frame)"}


def make_vit():
    # OpenCV's thread count for the lock's TrackerVit (SMART_TRACKER_CV_THREADS=N; on an Intel Mac 1 by default: an
    # i7-9750H took 10.5 ms and 32.7 ms of CPU a picture with its 12 threads, 9.2 ms and 9.2 ms with one)
    n = os.environ.get("SMART_TRACKER_CV_THREADS") or ("1" if intel() else "")
    if n:
        cv2.setNumThreads(int(n))
    p = cv2.TrackerVit_Params()
    p.net = VIT_ONNX
    p.tracking_score_threshold = 0.0  # never reports a miss; the DAM lock logs getTrackingScore() (lock_dam_live)
    return cv2.TrackerVit_create(p)


@dataclass
class LockEvent:
    t: float
    kind: str
    info: dict = field(default_factory=dict)


# ============================================================================
# synthetic frames for smart_tracker.lock_dam_live's self-test
# ============================================================================
def _dot(img, c, r=12):
    cv2.circle(img, (int(c[0]), int(c[1])), r + 2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (int(c[0]), int(c[1])), r, (45, 45, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (int(c[0]), int(c[1])), max(2, r // 8), (255, 255, 255), -1, cv2.LINE_AA)


def _bg(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((360, 640, 3), 8, np.uint8)
    img[::25, :] = 20
    img[:, ::25] = 20
    img += rng.integers(0, 6, img.shape, dtype=np.uint8)
    return img


# ============================================================================
# self-test: which scores become a lockable track (made-up boxes, no model; seconds)
# ============================================================================
def _selftest() -> None:
    img, words = _bg(), ["glasses"]
    still = lambda c, x=300.0: {"label": "glasses", "conf": c, "box": (x, 150.0, x + 60.0, 220.0)}  # noqa: E731

    def run(scores, limit, tr=None):
        tr = tr or Tracks()
        tr.update([], img, words, limit)  # the tracker confirms a box in its very first picture at once: not that one
        return [[t["id"] for t in tr.update([still(c)] if c else [], img, words, limit)] for c in scores]

    for limit in (0.1, 0.25, 0.6):
        got = run([limit] * 5, limit)
        assert not got[0] and all(len(g) == 1 for g in got[1:]) and len({g[0] for g in got[1:]}) == 1, (limit, got)
        assert not any(run([limit - 0.01] * 5, limit)), limit
    print("a box at the limit (0.1, 0.25, 0.6) is lockable from its second picture, one just under it never")
    got = run([0.11, 0.12, 0.06, 0.09, 0.06, 0.11, 0.07], 0.1)
    assert all(got[1:]) and len({g[0] for g in got[1:]}) == 1, got
    assert not any(run([0.11, 0.12, 0.04, 0.04], 0.1)[2:])
    print("a confirmed track scoring 0.06-0.12 round a limit of 0.1 stays, one identity; at 0.04 it goes")
    tr = Tracks()
    a = run([0.3] * 3, 0.1, tr)[-1]
    assert run([0.3], 0.5, tr) == [[]] and run([0.3, 0.3], 0.1, tr)[-1] == a
    print("a new limit applies at the next picture, the identity kept")
    two = [still(0.9), still(0.12, 420.0)]
    tr = Tracks()
    ids = [[t["id"] for t in sorted(tr.update(two, img, words, 0.1), key=lambda t: t["box"][0])] for _ in range(5)]
    assert all(i == ids[0] and len(i) == 2 for i in ids), ids
    print("a strong and a weak box side by side: two tracks, each its own identity")
    # sizes, 640 x 360: 69 % of the picture; 21 % on two borders; a small box inside the first
    big, corner = (100.0, 0.0, 540.0, 360.0), (0.0, 0.0, 200.0, 240.0)
    for box in (big, corner):
        tr = Tracks()
        for _ in range(3):
            got = tr.update([{"label": "glasses", "conf": 0.9, "box": box}], img, words, 0.1)
        assert len(got) == 1 and tr.select(got, 0, 0, 640) is got[0], box
        x, y = _centre(box)
        r = Picker().pick(img, x, y, got)  # a click in it (never gets as far as MobileSAM)
        assert r["ok"] and r["source"] == "det" and r["box"] == got[0]["box"], r
        coco = {"label": "couch", "conf": 0.9, "box": box}
        assert candidates([coco], 640, 360) == [] and not Picker().pick(img, x, y, [coco], use_sam=False)["ok"]
    inner = {**got[0], "id": 99, "box": (300.0, 150.0, 340.0, 200.0)}
    assert Picker().pick(img, 320, 170, [{**got[0], "box": big}, inner])["box"] == inner["box"]
    print("a big box of a word looked for can be locked on to and clicked (the smallest at the point); COCO-80's can't")
    assert len(candidates([still(0.1), still(0.09)], 640, 360, 0.1)) == 1
    _selftest_faces(img)


def _selftest_select() -> None:
    """Which of nested boxes the aim point means (Tracks.select), 640 px wide."""
    T = lambda i, label, *box: {"id": i, "label": label, "conf": 0.9, "box": tuple(map(float, box))}  # noqa: E731
    person, face, glasses = T(1, "person", 200, 40, 400, 360), T(2, "face", 260, 60, 340, 160), T(3, "glasses", 270, 90, 330, 110)

    def walk(tracks, *points, tr=None):
        tr = tr or Tracks()
        return [(tr.select(tracks, x, y, 640) or {}).get("id") for x, y in points]

    two = [person, face]
    assert walk(two, (300, 200), (300, 150), (300, 200)) == [1, 2, 1]
    assert walk(two, (300, 20), (20, 100), (300, 170), (620, 350)) == [1] * 4  # the face's centre is the nearer one
    print("nested boxes: in both the inner one at once, else the outer one, however near the inner one is")
    assert walk(two, (300, 163), (300, 159), (300, 163), (300, 166), (300, 167), (300, 163)) == [1, 2, 2, 2, 1, 1]
    print("the inner box is taken at its edge and let go 6 px outside it")
    assert walk([person, face, glasses], (300, 300), (300, 100), (300, 140), (300, 100), (300, 300)) == [1, 3, 2, 3, 1]
    print("glasses in a face in a person: three levels")
    out = T(2, "face", 260, 25, 340, 125)  # 15 % of it above the person's box
    assert nested(out, person) and not nested(T(2, "face", 260, -20, 340, 80), person)
    assert walk([person, out], (300, 30), (300, 20)) == [2, 2] and walk([person, out], (300, 10)) == [1]
    # not nested, as ever: side by side and partly overlapping, the nearest centre with SELECT_MARGIN (64 px)
    a, b = T(1, "person", 100, 50, 300, 350), T(4, "person", 250, 50, 450, 350)
    assert walk([a, b], (200, 200), (300, 200), (306, 200), (308, 200), (260, 200)) == [1, 1, 1, 4, 4]
    fa = T(2, "face", 220, 60, 290, 130)
    assert walk([a, b, fa], (350, 200), (285, 100), (285, 200)) == [4, 2, 1]
    print("several people: the nearest outer box, sticky, as before; an inner box pointed at wins over a nearer person")
    dup = T(5, "person", 205, 45, 345, 360)  # the same person twice, 69 % of the size
    assert walk([person], (300, 200)) == [1]
    tr = Tracks()
    assert walk([person], (270, 200), tr=tr) + walk([person, dup], (270, 200), (272, 200), tr=tr) \
        + walk([dup, person], (268, 200), tr=tr) == [1] * 4
    print("the same thing found twice: the selection stays")
    tr = Tracks()
    assert walk(two, (300, 100), tr=tr) + walk([face], (300, 100), tr=tr) + walk(two, (300, 100), tr=tr) == [2] * 3
    assert walk([], (300, 100), tr=tr) == [None] and walk([face], (300, 300)) == [2]


def _selftest_faces(img) -> None:
    """lockLookFor's face words (smart_tracker/faces.py) through the program's own Spike._find and Tracks."""
    from types import SimpleNamespace

    from .controller import Spike
    from .faces import Faces, split_words
    from .stick import DEFAULT_SETTINGS

    for w in ("face", "Faces", "HEAD", "heads", "human face", "my  face", "My Head", "person\u2019s face"):
        assert split_words([w, "toy car"]) == (w, ["toy car"]), w
    others = ["clock face", "headphones", "head of lettuce", "faceplate", "person", "glasses", "headlight"]
    assert split_words(others) == (None, others)
    assert split_words(["person", "head", "face"]) == ("head", ["person"])
    assert look_for_words(DEFAULT_SETTINGS["lockLookFor"]) == ["face", "person", "toy car", "toy train"]
    print("face words, whole words in any case, go to YuNet; 'clock face' and 'headphones' stay with YOLO-World")

    asked = {"world": [], "faces": []}

    class World:  # YOLO-World's stand-in: one box for each word it is asked for
        busy = False

        def detect(self, frame, expect=None):
            if self.busy:
                return None
            if expect:
                asked["world"].append(list(expect))
            return [{"label": w, "conf": 0.5, "box": (20.0 + 200 * i, 20.0, 80.0 + 200 * i, 90.0)}
                    for i, w in enumerate(expect)]

    class TwoFaces:
        def detect(self, frame, label):
            asked["faces"].append(label)
            return [{"label": label, "conf": c, "box": (x, 200.0, x + 40.0, 250.0)}
                    for x, c in ((100.0, 0.93), (400.0, 0.5))]

    sp = SimpleNamespace(det=World(), faces=TwoFaces())

    def look(words, n=1):
        asked["world"], asked["faces"] = [], []
        tr = Tracks()
        tr.update([], img, words, 0.1)
        for _ in range(n):
            out = tr.update(Spike._find(sp, img, words), img, words, 0.1)
        return sorted((t["label"], round(t["conf"], 2)) for t in out)

    assert look(["face", "toy car"], 2) == [("face", 0.93), ("toy car", 0.5)]
    assert asked == {"world": [["toy car"]] * 2, "faces": ["face"] * 2}, asked
    print("'face, toy car': both looked for, one set of tracks; a face under YuNet's own limit starts none")
    assert look(["head", "face"], 2) == [("head", 0.93)] and asked == {"world": [], "faces": ["head"] * 2}, asked
    side = lambda c: [{"label": "face", "conf": c, "box": (100.0, 200.0, 140.0, 250.0)}]  # noqa: E731
    tr = Tracks()
    got = [bool(tr.update(side(c) if c else [], img, ["face"], 0.1)) for c in (0, 0.69, 0.69, 0.75, 0.75, 0.4, 0.4, 0.3)]
    assert got == [False] * 4 + [True] * 3 + [False], got
    print("a face scoring 0.7 (seen from the side) starts a track, half of that keeps it")
    print("only face words: one YuNet pass, YOLO-World not run")
    words = ["person", "clock face"]
    asked["faces"] = []
    assert Spike._find(sp, img, words) == sp.det.detect(img, words) and not asked["faces"]
    look(words)
    assert asked == {"world": [words], "faces": []}, asked
    print("no face words: YOLO-World's boxes as they are, YuNet not run")
    # a face in a person's box, each missing now and then: neither takes the other's identity
    big, small = {"label": "person", "conf": 0.9, "box": (100.0, 60.0, 300.0, 360.0)}, \
        {"label": "face", "conf": 0.95, "box": (120.0, 70.0, 250.0, 230.0)}
    tr, ids = Tracks(), {}
    for seen in ([], [big, small], [big, small], [big], [small], [big], [small], [big, small], [big, small]):
        for t in tr.update(seen, img, ["face", "person"], 0.1):
            ids.setdefault(t["label"], set()).add(t["id"])
    assert len(ids["face"]) == len(ids["person"]) == 1 and ids["face"] != ids["person"], ids
    print("a face inside a person's box: two identities, never swapped")
    _selftest_select()
    sp.det.busy = True
    assert Spike._find(sp, img, ["face", "person"]) is None and not asked["faces"]
    sp.det.busy = False

    said = []
    sp.faces = Faces(log=said.append, path=os.path.join(HERE, "models", "no-such-file.onnx"))
    assert look(["face", "toy car"], 3) == [("toy car", 0.5)] and len(said) == 1 and "\n" not in said[0], said
    with tempfile.NamedTemporaryFile(suffix=".onnx") as bad:
        bad.write(b"version https://git-lfs.github.com/spec/v1\n")
        bad.flush()
        f = Faces(log=said.append, path=bad.name)
        assert f.detect(img) == f.detect(img) == [] and len(said) == 2 and "\n" not in said[1], said
    print("the face model missing or broken: one log line, the other words go on")
    f = Faces(log=said.append)
    assert f.detect(img) == f.detect(np.zeros((720, 1280, 3), np.uint8)) == [] and len(said) == 2, said
    print("the real face model loads and runs, at two picture sizes")


if __name__ == "__main__":
    _selftest()
