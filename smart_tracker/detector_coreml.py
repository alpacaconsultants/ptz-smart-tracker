"""The same YOLO-World detector (yolov8s-worldv2) run by Core ML: the normal way on a Mac (on the Neural Engine; on an
Intel Mac, which has none, on its GPU). make() falls back to the PyTorch detector (smart_tracker/detector.py), with one
line saying why, whenever the Core ML file cannot be built or loaded.

The model file is the detector built with the words' CLIP features as a second input (8 slots;
smart_tracker/coreml_build.py, at the first start), so the words stay live: a new list is encoded by CLIP's text half
on the processor (tens of ms once loaded) and fed in; nothing is rebuilt. Pre- and post-processing are Ultralytics' own
(LetterBox, non_max_suppression, scale_boxes), with the settings `Detector.detect` uses (conf, iou 0.7, imgsz 640: a
640 x 360 picture is letterboxed to 640 x 384 as predict does), so the boxes are the same model's boxes. More than 8
words (the COCO-80 idle list when lockLookFor is "") run in passes of 8 and their scores are put together: an
approximation (YOLO-World's neck looks at all the words of a pass), slower; the plain detector is the reference there.
On the simulator's recorded venue pictures (1411; rider visible in 1133) both found the rider in the same 1112, box IoU
median 0.993; 4.2 ms a pass against 28.5 ms (PyTorch on the GPU), M3 Pro.

Environment (for tests and comparisons only):
  SMART_TRACKER_DET=torch            the PyTorch detector (default coreml on a Mac)
  SMART_TRACKER_DET_MODEL=PATH       another .mlpackage
  SMART_TRACKER_DET_UNITS=ne|gpu|cpu|all   Core ML compute units (default ne; on an Intel Mac gpu)
  SMART_TRACKER_DET_CLIP=keep|free   keep (default): CLIP's text half stays loaded (~250 MB, word changes in tens of ms);
                                     free: dropped after each new list (a new list then loads it again, ~2-4 s)
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import time

import numpy as np

from .detector import Detector, drop_clip_picture_half

SLOTS = 8
UNITS = {"ne": "CPU_AND_NE", "gpu": "CPU_AND_GPU", "cpu": "CPU_ONLY", "all": "ALL"}


def enabled() -> bool:
    return sys.platform == "darwin" and os.environ.get("SMART_TRACKER_DET", "coreml").strip().lower() == "coreml"


class CoreMLDetector(Detector):
    """Detector's interface (set_classes, borrow / give_back, detect) on a Core ML model."""

    def __init__(self, weights: str | None = None, device: str | None = None, conf: float = 0.05,
                 classes: list[str] | None = None, model=None):
        import logging
        logging.getLogger("coremltools").setLevel(logging.ERROR)  # not its "torch version not tested" on the screen
        import coremltools as ct
        t = time.time()
        path = weights
        from .dam_paths import intel
        default = "gpu" if intel() else "ne"  # an Intel Mac has no Neural Engine (CPU_AND_NE would mean the CPU alone)
        units = UNITS.get(os.environ.get("SMART_TRACKER_DET_UNITS", default).strip().lower(), UNITS[default])
        print(f"[detector] YOLO-World loading (on Core ML: {path}, {units})", flush=True)
        self.ml = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
        if intel():  # PyTorch is used here only for the NMS: its default 12 threads spin (an i7-9750H: 5.4 cores busy
            import torch  # for a 20 ms pass; 1 thread: half a core, the same speed). SMART_TRACKER_DET_THREADS=N
            torch.set_num_threads(int(os.environ.get("SMART_TRACKER_DET_THREADS", "1") or 1))
        shp = self.ml.get_spec().description.input[0].type.multiArrayType.shape
        self.in_hw = (int(shp[2]), int(shp[3]))
        self.device = f"coreml:{units}"
        self.model = None
        self.conf = conf
        self.classes: list[str] = []
        self._lock = threading.Lock()
        self.last_ms = 0.0
        self.idle = list(classes) if classes else None
        self._turn = threading.Lock()
        self._ticket = 0
        self._tlock = threading.Lock()
        self._clip = None
        self._feats: dict[str, np.ndarray] = {}  # word -> its CLIP feature (512,), kept: a list seen before is instant
        self._txt: list[np.ndarray] = []         # the current list's model inputs, one (1, 8, 512) per pass of 8 words
        self._keep_clip = os.environ.get("SMART_TRACKER_DET_CLIP", "keep").strip().lower() != "free"
        from ultralytics.data.augment import LetterBox
        self._letterbox = LetterBox(self.in_hw, auto=False, stride=32)
        self.set_classes(list(classes) if classes else ["object"])
        self.detect(np.zeros((360, 640, 3), np.uint8))
        if not classes:
            self.set_classes([])
        print(f"[detector] YOLO-World on Core ML ready ({len(self.classes)} words, {time.time() - t:.1f} s)", flush=True)

    def _encode(self, words: list[str]) -> None:
        new = [w for w in words if w not in self._feats]
        if new:
            if self._clip is None:
                from ultralytics.nn.text_model import build_text_model
                self._clip = build_text_model("clip:ViT-B/32", device="cpu")
                drop_clip_picture_half(self._clip.model)  # the picture half is never used here
                gc.collect()
            f = self._clip.encode_text(self._clip.tokenize(new)).float().cpu().numpy()
            for w, v in zip(new, f):
                self._feats[w] = v.astype(np.float32)
            if not self._keep_clip:
                self._clip = None
                gc.collect()

    def set_classes(self, classes: list[str]) -> None:
        with self._lock:
            if classes and list(classes) != self.classes:
                self.classes = list(classes)
                try:
                    self._encode(self.classes)
                    txt = []
                    for k in range(0, len(self.classes), SLOTS):
                        part = [self._feats[w] for w in self.classes[k:k + SLOTS]]
                        part += [part[0]] * (SLOTS - len(part))  # unused slots: word 0 again, their scores ignored
                        txt.append(np.stack(part)[None].astype(np.float32))
                    self._txt = txt
                except Exception:
                    self.classes = []
                    raise
            elif not classes:
                self.classes = []

    def detect(self, frame: np.ndarray, expect: list[str] | None = None) -> list[dict] | None:
        import torch
        from ultralytics.utils import ops
        try:
            from ultralytics.utils.nms import non_max_suppression  # Ultralytics 8.4 (predict's own)
        except ImportError:
            non_max_suppression = ops.non_max_suppression
        with self._lock:
            if expect is not None and list(expect) != self.classes:
                return None
            if not self.classes:
                return []
            t = time.time()
            img = self._letterbox(image=frame)
            x = np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0  # BGR -> RGB
            n = len(self.classes)
            outs = []
            for k, txt in enumerate(self._txt):
                o = self.ml.predict({"images": x, "txt": txt})["out"]  # (1, 4 + 8, N)
                m = min(SLOTS, n - k * SLOTS)
                outs.append(o[:, :4] if k == 0 else None)
                outs.append(o[:, 4:4 + m])
            pred = torch.from_numpy(np.concatenate([o for o in outs if o is not None], axis=1).astype(np.float32))
            det = non_max_suppression(pred, self.conf, 0.7, max_det=300)[0]
            if len(det):
                det[:, :4] = ops.scale_boxes(img.shape[:2], det[:, :4], frame.shape[:2])
            self.last_ms = (time.time() - t) * 1000
            out = []
            for x1, y1, x2, y2, c, k in det.tolist():
                out.append({"label": self.classes[int(k)], "conf": round(c, 3),
                            "box": (x1, y1, x2, y2), "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2})
            return sorted(out, key=lambda d: -d["conf"])


def make(classes: list[str], say=None):
    """The detector the tracker uses: on Core ML (its file built at the first start that needs it), else, with one line
    saying why (to `say` too: the screen), the PyTorch one."""
    if not enabled():
        return Detector(classes=classes)
    try:
        from . import coreml_build
        path, why = (os.environ.get("SMART_TRACKER_DET_MODEL"), "") if os.environ.get("SMART_TRACKER_DET_MODEL") \
            else coreml_build.ensure("detector", log=lambda m: print(f"[detector] {m}", flush=True))
        if path:
            return CoreMLDetector(weights=path, classes=classes)
    except Exception as e:  # noqa: BLE001 - any failure: the plain way
        why = f"{type(e).__name__}: {e}"
    msg = f"Core ML not available for the detector ({why}): it runs the plain way (PyTorch)"
    (say or (lambda m: print(f"[detector] {m}", flush=True)))(msg)
    return Detector(classes=classes)
